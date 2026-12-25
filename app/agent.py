"""LangGraph agent orchestrating guardrails, RAG (pgvector), MCP (Postgres), and ticket creation."""

from __future__ import annotations

import json
import re
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI

from app.config import get_settings
from app.guardrails import apply_output_guardrails, check_input_guardrails
from app.mcp_client import call_mcp_tool
from app.rag import load_all_policy_chunks, search_policies

EMPLOYEE_ID_RE = re.compile(r"\b(E\d{3,6})\b", re.IGNORECASE)
TICKET_ID_RE = re.compile(r"\b(TKT-\d{3,8})\b", re.IGNORECASE)


class AgentState(TypedDict, total=False):
    user_input: str
    channel: str  # "text" | "voice"
    history: list[dict[str, str]]
    sanitized_input: str
    guardrail_allowed: bool
    guardrail_reason: str | None
    guardrail_detail: str | None
    input_pii_redacted: list[str]
    output_pii_redacted: list[str]
    used_llm_guardrail: bool
    route: Literal["rag", "mcp", "ticket", "assist", "refuse"]
    route_args: dict[str, Any]
    sources: list[dict[str, Any]]
    mcp_calls: list[dict[str, Any]]
    suggested_questions: list[str]
    ticket_created: dict[str, Any] | None
    draft_answer: str
    final_answer: str
    answerable: bool
    llm_used: bool


ASSIST_INTENT_RE = re.compile(
    r"\b(what can you (help|do)|how can you help|what questions can i ask|suggest (some )?(questions|topics|prompts)|"
    r"give me (some )?(questions|examples)|examples? of questions|what are your capabilities|who are you|help me get started)\b|"
    r"^(hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you)[!.,\s]*$",
    re.IGNORECASE,
)


def _rule_route(text: str) -> tuple[Literal["rag", "mcp", "ticket", "assist", "refuse"], dict[str, Any]]:
    """Deterministic routing fallback (also used before/without an LLM API key)."""
    low = text.lower()

    # 0. Meta capability / dynamic suggestion / greeting intent
    if ASSIST_INTENT_RE.search(text.strip()):
        return "assist", {}

    # 1. Explicit ticket creation intent
    if re.search(r"\b(create|open|file|raise|submit|log)\b.{0,20}\bticket\b", low):
        emp_match = EMPLOYEE_ID_RE.search(text)
        category = "HR" if re.search(r"\b(leave|payroll|hr|expense|reimburse|salary|stipend|holiday)\b", low) else "IT"
        priority = "Medium"
        if re.search(r"\b(urgent|critical|stolen|phishing|breach|hacked|outage)\b", low):
            priority = "Critical"
        elif re.search(r"\b(high|broken|won'?t boot|down|locked out|blocked)\b", low):
            priority = "High"
        elif re.search(r"\b(low|whenever|minor)\b", low):
            priority = "Low"
        # Build concise subject from text
        cleaned = re.sub(r"^(please\s+)?(create|open|file|raise|submit|log)\s+(a|an|me a)?\s*(hr|it)?\s*ticket\s*(for|about|saying|:|-)?\s*", "", text.strip(), flags=re.IGNORECASE)
        subject = (cleaned or text.strip())[:100]
        return "ticket", {
            "category": category,
            "priority": priority,
            "subject": subject,
            "description": text.strip(),
            "employee_id": emp_match.group(1).upper() if emp_match else None,
        }

    # 2. Employee / Postgres MCP lookups
    emp_match = EMPLOYEE_ID_RE.search(text)
    tkt_match = TICKET_ID_RE.search(text)

    if tkt_match or re.search(r"\b(ticket status|my tickets?|list tickets?|open tickets?)\b", low):
        return "mcp", {
            "tool": "list_tickets",
            "employee_id": emp_match.group(1).upper() if emp_match else None,
            "ticket_id": tkt_match.group(1).upper() if tkt_match else None,
        }

    if emp_match:
        emp_id = emp_match.group(1).upper()
        if re.search(r"\b(leave|pto|vacation|sick|casual|days? left|remaining|balance)\b", low):
            return "mcp", {"tool": "get_leave_balance", "employee_id": emp_id}
        if re.search(r"\b(laptop|asset|device|monitor|yubikey|hardware|serial|assigned)\b", low):
            return "mcp", {"tool": "get_it_assets", "employee_id": emp_id}
        return "mcp", {"tool": "get_employee_profile", "employee_id": emp_id}

    # 2b. Natural-language employee lookup by capitalized name (e.g. "Priya's leave balance", "leaves for Priya")
    name_match = re.search(
        r"\b(?:for|does|is|of|about|has)\s+([A-Z][a-z]{2,15}(?:\s+[A-Z][a-z]{2,15})?)\b",
        text,
    )
    if not name_match:
        name_match = re.search(r"\b([A-Z][a-z]{2,15})'s\b", text)
    if name_match and name_match.group(1).lower() not in {"acme", "acme corp", "corp", "globalprotect", "yubikey", "okta", "monday", "friday", "tuesday", "wednesday", "thursday", "mars", "tokyo", "what", "how", "when", "where", "who", "can", "does"}:
        candidate = name_match.group(1)
        if re.search(r"\b(leave|leaves|pto|vacation|sick|casual|days? left|remaining|balance)\b", low):
            return "mcp", {"tool": "get_leave_balance", "employee_name": candidate}
        if re.search(r"\b(laptop|asset|device|monitor|yubikey|hardware|serial|assigned)\b", low):
            return "mcp", {"tool": "get_it_assets", "employee_name": candidate}
        if re.search(r"\b(profile|role|title|department|location|manager|hire date|who is|email|phone)\b", low):
            return "mcp", {"tool": "get_employee_profile", "employee_name": candidate}

    # 3. Default to policy RAG
    return "rag", {}


def _sanitize_history(history: list[dict[str, str]] | None, max_turns: int = 12) -> list[dict[str, str]]:
    """Keep only recent user/assistant turns and redact any PII before sending to the LLM."""
    if not history:
        return []
    cleaned: list[dict[str, str]] = []
    for turn in history[-max_turns:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            safe_content, _ = apply_output_guardrails(content)
            cleaned.append({"role": role, "content": safe_content[:1200]})
    return cleaned


def _last_employee_id_from_history(history: list[dict[str, str]] | None) -> str | None:
    if not history:
        return None
    for turn in reversed(history):
        m = EMPLOYEE_ID_RE.search(turn.get("content") or "")
        if m:
            return m.group(1).upper()
    return None


async def _llm_route(
    text: str,
    history: list[dict[str, str]] | None = None,
) -> tuple[Literal["rag", "mcp", "ticket", "assist", "refuse"], dict[str, Any]] | None:
    """Use active LLM (OpenAI / Gemini / Groq) to route user intent with full conversation context."""
    settings = get_settings()
    active = settings.active_llm
    if active is None:
        return None

    _, api_key, base_url, model = active
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=30.0)
    system = (
        "Route this HR/IT helpdesk query to exactly ONE action and return valid JSON:\n"
        '{"route": "rag" | "mcp" | "ticket" | "assist" | "refuse", "args": {...}}\n\n'
        "Actions:\n"
        '- "assist": greetings, thanks, "what can you help me with?", "suggest some questions", "what questions can I ask?", or meta help about this assistant. args={}\n'
        '- "rag": general HR/IT policy questions (leave rules, remote work, stipends, VPN, passwords, MFA, SLAs, perks). args={}\n'
        '- "mcp": live Postgres lookup for a specific employee ID (e.g. E101..E105), employee name (e.g. Priya), or ticket ID (TKT-1001). '
        'Resolve pronouns like "her"/"his"/"their" using conversation history. '
        'args={"tool": "get_leave_balance"|"get_employee_profile"|"get_it_assets"|"list_tickets", "employee_id": "E102"|null, "employee_name": "Priya"|null, "ticket_id": "TKT-1001"|null}\n'
        '- "ticket": user asks to create/open/file/raise a new HR or IT support ticket. '
        'args={"category": "HR"|"IT", "priority": "Low"|"Medium"|"High"|"Critical", "subject": "...", "description": "...", "employee_id": "E102"|null}\n'
        '- "refuse": question is clearly not related to HR or IT.'
    )
    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    messages.extend(_sanitize_history(history))
    messages.append({"role": "user", "content": text})
    try:
        resp = await client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=220,
            response_format={"type": "json_object"},
            messages=messages,
        )
        raw = (resp.choices[0].message.content or "").strip()
        if not raw:
            return None
        data = json.loads(raw)
        route = data.get("route")
        if route in {"rag", "mcp", "ticket", "assist", "refuse"}:
            return route, data.get("args") or {}
    except Exception:
        return None
    return None


async def _synthesize_answer(
    system_prompt: str,
    user_prompt: str,
    fallback: str,
    history: list[dict[str, str]] | None = None,
) -> tuple[str, bool]:
    settings = get_settings()
    active = settings.active_llm
    if active is None:
        return fallback, False
    _, api_key, base_url, model = active
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=45.0)
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(_sanitize_history(history))
    messages.append({"role": "user", "content": user_prompt})
    try:
        resp = await client.chat.completions.create(
            model=model,
            temperature=0.3,
            max_tokens=600,
            messages=messages,
        )
        content = (resp.choices[0].message.content or "").strip()
        if not content:
            return fallback, False
        return content, True
    except Exception as exc:
        err_note = f"{fallback}\n\n*(Note: Live AI model call failed with `{type(exc).__name__}`, so showing grounded fallback.)*"
        return err_note, False


# ---- Graph Nodes ----

async def input_guardrail_node(state: AgentState) -> AgentState:
    result = await check_input_guardrails(state.get("user_input", ""))
    return {
        "sanitized_input": result.sanitized_text,
        "guardrail_allowed": result.allowed,
        "guardrail_reason": result.reason,
        "guardrail_detail": result.detail,
        "input_pii_redacted": result.pii_redacted,
        "used_llm_guardrail": result.used_llm_check,
        "sources": [],
        "mcp_calls": [],
        "suggested_questions": [],
        "ticket_created": None,
        "answerable": True,
        "llm_used": False,
    }


async def router_node(state: AgentState) -> AgentState:
    text = state.get("sanitized_input", "")
    history = state.get("history") or []
    routed = await _llm_route(text, history=history)
    if routed is None:
        routed = _rule_route(text)
        # Support follow-up pronouns ("what about her laptop?" / "his leave balance?") in offline mode too
        if routed[0] == "rag" and re.search(r"\b(his|her|their|same employee|that employee)\b", text, re.IGNORECASE):
            last_emp = _last_employee_id_from_history(history)
            if last_emp:
                low = text.lower()
                if re.search(r"\b(leave|leaves|pto|vacation|sick|casual|days? left|remaining|balance)\b", low):
                    routed = ("mcp", {"tool": "get_leave_balance", "employee_id": last_emp})
                elif re.search(r"\b(laptop|asset|device|monitor|yubikey|hardware|serial|assigned)\b", low):
                    routed = ("mcp", {"tool": "get_it_assets", "employee_id": last_emp})
                elif re.search(r"\b(profile|role|title|department|location|manager|hire date|email|phone)\b", low):
                    routed = ("mcp", {"tool": "get_employee_profile", "employee_id": last_emp})
    route, args = routed
    return {"route": route, "route_args": args}


def route_after_guardrail(state: AgentState) -> str:
    if not state.get("guardrail_allowed", False):
        return "refuse"
    return "router"


def route_after_router(state: AgentState) -> str:
    return state.get("route", "rag")


async def refuse_node(state: AgentState) -> AgentState:
    reason = state.get("guardrail_reason") or "off_topic"
    if reason == "prompt_injection":
        msg = (
            "I can't fulfill that request because it appears to attempt a prompt injection "
            "or bypass my safety guidelines. I can only help with Acme Corp HR and IT policy "
            "questions, employee records via approved lookups, or helpdesk tickets."
        )
    elif reason == "empty":
        msg = "Please ask an HR or IT helpdesk question."
    else:
        msg = (
            "I'm the Acme Corp HR & IT Helpdesk assistant, so I can only answer HR and IT "
            "questions (policies, leave balances, assigned hardware, access/VPN help, or tickets). "
            "I can't help with non-HR/IT topics."
        )
    return {
        "route": "refuse",
        "draft_answer": msg,
        "answerable": False,
    }


def _dynamic_topic_suggestions(history: list[dict[str, str]] | None = None, count: int = 4) -> list[str]:
    """Generate varied suggestions dynamically from live policy headings (zero fixed Q&A table)."""
    import random

    chunks = load_all_policy_chunks()
    recent_text = " ".join((t.get("content") or "").lower() for t in (history or [])[-6:])
    candidates: list[str] = []
    for c in chunks:
        sec_clean = c.section.strip()
        if not sec_clean or sec_clean.lower() in recent_text:
            continue
        candidates.append(f"Explain Acme Corp's policy on {sec_clean}")
    random.shuffle(candidates)
    pool = candidates[: max(1, count - 1)]
    mcp_options = [
        "How many leave days does E102 have left?",
        "Which IT assets are assigned to Daniel?",
        "Show me the latest open helpdesk tickets",
        "Create an IT ticket for a VPN issue",
    ]
    random.shuffle(mcp_options)
    for opt in mcp_options:
        if len(pool) >= count:
            break
        if opt.lower() not in recent_text:
            pool.append(opt)
    return pool[:count]


async def assist_node(state: AgentState) -> AgentState:
    """Dynamically explain capabilities and suggest fresh, context-aware questions using the active LLM."""
    settings = get_settings()
    active = settings.active_llm
    history = state.get("history") or []
    user_q = state.get("sanitized_input", "")
    topics = sorted({f"{c.category}: {c.section}" for c in load_all_policy_chunks()})

    if active is not None:
        _, api_key, base_url, model = active
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=35.0)
        system_prompt = (
            "You are the Acme Corp HR & IT Helpdesk AI assistant. Respond naturally and warmly like ChatGPT/Claude.\n"
            "Available live capabilities:\n"
            "1. Policy Q&A (RAG with source citations) covering: " + ", ".join(topics) + "\n"
            "2. Live Postgres employee lookups via MCP (leave balances, profiles, IT assets, tickets by ID or name)\n"
            "3. Creating persisted HR/IT helpdesk tickets\n"
            "4. Voice questions & answers with identical guardrails\n\n"
            "Return ONLY valid JSON:\n"
            '{"answer": "helpful conversational reply", "suggested_questions": ["fresh question 1", "fresh question 2", "fresh question 3", "fresh question 4"]}\n'
            "Tailor suggested_questions dynamically to the user's message and conversation history — avoid repeating questions already asked."
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(_sanitize_history(history))
        messages.append({"role": "user", "content": user_q})
        try:
            resp = await client.chat.completions.create(
                model=model,
                temperature=0.7,
                max_tokens=450,
                response_format={"type": "json_object"},
                messages=messages,
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            answer = (data.get("answer") or "").strip()
            suggestions = [str(x).strip() for x in (data.get("suggested_questions") or []) if str(x).strip()][:5]
            if answer:
                return {
                    "draft_answer": answer,
                    "suggested_questions": suggestions,
                    "answerable": True,
                    "llm_used": True,
                }
        except Exception:
            pass

    # Honest fallback when no live LLM key is configured in .env yet
    suggestions = _dynamic_topic_suggestions(history, count=4)
    topic_preview = ", ".join(sorted({c.section for c in load_all_policy_chunks()})[:8])
    msg = (
        "I can help with **HR & IT policy questions** (with cited sources), **live employee lookups** "
        "(leave balances, profiles, IT assets, and tickets via Postgres MCP), **creating helpdesk tickets**, "
        "and **voice Q&A** — all protected by prompt-injection blocking, PII redaction, and HR/IT scope guardrails.\n\n"
        f"Current policy sections indexed in `pgvector` include: {topic_preview}, and more.\n\n"
        "Pick one of the fresh suggestions below or ask anything in your own words!\n"
        "*(Tip: add `OPENAI_API_KEY`, `GEMINI_API_KEY`, or `GROQ_API_KEY` in `.env` to enable live LLM generation for dynamic answers and suggestions.)*"
    )
    return {
        "draft_answer": msg,
        "suggested_questions": suggestions,
        "answerable": True,
        "llm_used": False,
    }


async def rag_node(state: AgentState) -> AgentState:
    query = state.get("sanitized_input", "")
    try:
        chunks = search_policies(query)
    except Exception as exc:
        return {
            "draft_answer": f"I couldn't query the policy knowledge base right now ({type(exc).__name__}). Please ensure Postgres with pgvector is running and policies are ingested.",
            "sources": [],
            "answerable": False,
        }

    if not chunks:
        return {
            "draft_answer": (
                "I couldn't find reliable information about that in our HR/IT policy documents, "
                "so I don't want to guess. You can ask me to create an HR or IT ticket so a "
                "specialist can assist you."
            ),
            "sources": [],
            "answerable": False,
        }

    context_blocks = [
        f"[Source {i+1}: {c['doc_title']} › {c['section']} ({c['doc_name']})]\n{c['content']}"
        for i, c in enumerate(chunks)
    ]
    sources_line = "\n".join(f"- {c['source']}" for c in chunks)
    top_excerpts = "\n\n".join(f"**{c['section']}:**\n{c['content']}" for c in chunks[:2])
    fallback_answer = (
        f"Based on our policy docs:\n\n{top_excerpts}\n\n"
        f"**Sources:**\n{sources_line}"
    )

    system_prompt = (
        "You are the Acme Corp HR & IT Helpdesk assistant — helpful, clear, and conversational like a top AI assistant, "
        "while strictly following company rules. Answer ONLY using the provided policy excerpts. "
        "Always include a **Sources:** section citing the exact document titles and sections used. "
        "If the excerpts do not actually answer the question, say you couldn't find it in the policy docs "
        "and offer to create a ticket — never invent policies."
    )
    user_prompt = f"Question: {query}\n\nPolicy excerpts:\n\n" + "\n\n---\n\n".join(context_blocks)
    answer, used_llm = await _synthesize_answer(system_prompt, user_prompt, fallback_answer, history=state.get("history"))
    return {
        "draft_answer": answer,
        "sources": chunks,
        "answerable": True,
        "llm_used": used_llm,
    }


def _format_mcp_fallback(tool_name: str, payload: dict[str, Any]) -> str:
    if payload.get("found") is False:
        return payload.get("message", "No matching record found in Postgres.")
    if payload.get("error"):
        return f"Lookup error: {payload['error']}"

    if tool_name == "get_leave_balance":
        return (
            f"Leave balance for **{payload['full_name']} ({payload['employee_id']})** in {payload['year']}:\n"
            f"- **Annual Leave:** {payload['annual_remaining']} days remaining "
            f"({payload['annual_used']} used of {payload['annual_total']})\n"
            f"- **Sick Leave:** {payload['sick_remaining']} days remaining "
            f"({payload['sick_used']} used of {payload['sick_total']})\n"
            f"- **Casual Leave:** {payload['casual_remaining']} days remaining "
            f"({payload['casual_used']} used of {payload['casual_total']})"
        )
    if tool_name == "get_employee_profile":
        return (
            f"Employee profile for **{payload['full_name']} ({payload['employee_id']})**:\n"
            f"- **Title:** {payload['job_title']}\n"
            f"- **Department:** {payload['department']}\n"
            f"- **Location:** {payload['location']}\n"
            f"- **Email:** {payload['work_email']}\n"
            f"- **Phone:** {payload['phone']}\n"
            f"- **Hire Date:** {payload['hire_date']}\n"
            f"- **Status:** {payload['employment_status']}"
        )
    if tool_name == "get_it_assets":
        assets = payload.get("assets", [])
        if not assets:
            return f"No IT assets are currently assigned to {payload.get('employee_id')}."
        lines = [
            f"- **{a['asset_tag']}** ({a['asset_type']}): {a['model']} — assigned {a['assigned_date']} ({a['status']})"
            for a in assets
        ]
        return f"Assigned IT assets for **{payload['employee_id']}**:\n" + "\n".join(lines)
    if tool_name == "list_tickets":
        tickets = payload.get("tickets", [])
        if not tickets:
            return "No matching tickets found."
        lines = [
            f"- **{t['ticket_id']}** [{t['category']} / {t['priority']}] — {t['subject']} (**{t['status']}**)"
            for t in tickets
        ]
        return "Helpdesk tickets:\n" + "\n".join(lines)
    return json.dumps(payload, indent=2)


async def mcp_node(state: AgentState) -> AgentState:
    args = dict(state.get("route_args") or {})
    tool_name = args.pop("tool", "get_employee_profile")
    employee_name = args.pop("employee_name", None)
    clean_args = {k: v for k, v in args.items() if v is not None}
    mcp_calls_trace: list[dict[str, Any]] = []

    if employee_name and "employee_id" not in clean_args:
        try:
            lookup = await call_mcp_tool("search_employee_by_name", {"name_query": employee_name})
            mcp_calls_trace.append({"tool": "search_employee_by_name", "arguments": {"name_query": employee_name}, "result": lookup})
        except Exception as exc:
            return {
                "draft_answer": f"I couldn't reach the Postgres MCP server ({type(exc).__name__}).",
                "mcp_calls": [{"tool": "search_employee_by_name", "arguments": {"name_query": employee_name}, "error": str(exc)}],
                "answerable": False,
            }
        matches = lookup.get("matches") or []
        if not matches:
            return {
                "draft_answer": f"I couldn't find an employee matching **{employee_name}** in Postgres. Try using an employee ID like `E102`.",
                "mcp_calls": mcp_calls_trace,
                "answerable": False,
            }
        if len(matches) > 1:
            options = ", ".join(f"{m['full_name']} ({m['employee_id']})" for m in matches)
            return {
                "draft_answer": f"I found multiple employees matching **{employee_name}**: {options}. Please specify the employee ID.",
                "mcp_calls": mcp_calls_trace,
                "answerable": False,
            }
        clean_args["employee_id"] = matches[0]["employee_id"]

    if tool_name in {"get_leave_balance", "get_employee_profile", "get_it_assets"} and "employee_id" not in clean_args:
        return {
            "draft_answer": "Please specify an employee ID (for example, `E102`) or employee name so I can look up that record in Postgres.",
            "mcp_calls": mcp_calls_trace,
            "answerable": False,
        }

    try:
        payload = await call_mcp_tool(tool_name, clean_args)
    except Exception as exc:
        mcp_calls_trace.append({"tool": tool_name, "arguments": clean_args, "error": str(exc)})
        return {
            "draft_answer": f"I couldn't reach the Postgres MCP server ({type(exc).__name__}). Please verify the `mcp-server` service is running.",
            "mcp_calls": mcp_calls_trace,
            "answerable": False,
        }

    mcp_calls_trace.append({"tool": tool_name, "arguments": clean_args, "result": payload})
    fallback = _format_mcp_fallback(tool_name, payload)
    system_prompt = (
        "You are the Acme Corp HR & IT Helpdesk assistant. Answer the user's question clearly "
        "using ONLY the structured Postgres MCP tool result below. Never invent numbers or fields."
    )
    user_prompt = (
        f"Question: {state.get('sanitized_input', '')}\n"
        f"MCP Tool: {tool_name}({json.dumps(clean_args)})\n"
        f"Result:\n{json.dumps(payload, indent=2)}"
    )
    answer, used_llm = await _synthesize_answer(system_prompt, user_prompt, fallback, history=state.get("history"))
    return {
        "draft_answer": answer,
        "mcp_calls": mcp_calls_trace,
        "answerable": bool(payload.get("found", True)),
        "llm_used": used_llm,
    }


async def ticket_node(state: AgentState) -> AgentState:
    args = dict(state.get("route_args") or {})
    tool_args = {
        "category": args.get("category", "IT"),
        "priority": args.get("priority", "Medium"),
        "subject": args.get("subject") or state.get("sanitized_input", "Helpdesk request")[:100],
        "description": args.get("description") or state.get("sanitized_input", ""),
        "employee_id": args.get("employee_id"),
        "channel": state.get("channel", "text"),
    }
    try:
        payload = await call_mcp_tool("create_ticket", tool_args)
    except Exception as exc:
        return {
            "draft_answer": f"I couldn't create the ticket because the Postgres MCP server is unreachable ({type(exc).__name__}).",
            "mcp_calls": [{"tool": "create_ticket", "arguments": tool_args, "error": str(exc)}],
            "ticket_created": None,
            "answerable": False,
        }

    tid = payload.get("ticket_id", "UNKNOWN")
    msg = (
        f"I've created your {payload.get('category')} helpdesk ticket **{tid}**.\n"
        f"- **Priority:** {payload.get('priority')}\n"
        f"- **Subject:** {payload.get('subject')}\n"
        f"- **Status:** {payload.get('status')}\n"
        f"- **Channel:** {payload.get('created_channel')}"
    )
    return {
        "draft_answer": msg,
        "mcp_calls": [{"tool": "create_ticket", "arguments": tool_args, "result": payload}],
        "ticket_created": payload,
        "answerable": True,
    }


async def output_guardrail_node(state: AgentState) -> AgentState:
    draft = state.get("draft_answer", "")
    safe_text, out_pii = apply_output_guardrails(draft)
    return {
        "final_answer": safe_text,
        "output_pii_redacted": out_pii,
    }


def build_agent_graph():
    builder = StateGraph(AgentState)
    builder.add_node("input_guardrail", input_guardrail_node)
    builder.add_node("router", router_node)
    builder.add_node("rag", rag_node)
    builder.add_node("mcp", mcp_node)
    builder.add_node("ticket", ticket_node)
    builder.add_node("assist", assist_node)
    builder.add_node("refuse", refuse_node)
    builder.add_node("output_guardrail", output_guardrail_node)

    builder.add_edge(START, "input_guardrail")
    builder.add_conditional_edges(
        "input_guardrail",
        route_after_guardrail,
        {"router": "router", "refuse": "refuse"},
    )
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {"rag": "rag", "mcp": "mcp", "ticket": "ticket", "assist": "assist", "refuse": "refuse"},
    )
    builder.add_edge("rag", "output_guardrail")
    builder.add_edge("mcp", "output_guardrail")
    builder.add_edge("ticket", "output_guardrail")
    builder.add_edge("assist", "output_guardrail")
    builder.add_edge("refuse", "output_guardrail")
    builder.add_edge("output_guardrail", END)
    return builder.compile()


_COMPILED_GRAPH = None


def get_agent_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_agent_graph()
    return _COMPILED_GRAPH


async def run_agent(
    user_input: str,
    channel: str = "text",
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run any text or voice-transcribed message through the exact same LangGraph + guardrails."""
    graph = get_agent_graph()
    final_state = await graph.ainvoke(
        {
            "user_input": user_input,
            "channel": channel,
            "history": _sanitize_history(history),
        }
    )
    pii_all = list(final_state.get("input_pii_redacted", [])) + list(final_state.get("output_pii_redacted", []))
    return {
        "answer": final_state.get("final_answer", ""),
        "channel": channel,
        "route": final_state.get("route", "unknown"),
        "answerable": final_state.get("answerable", False),
        "guardrails": {
            "allowed": final_state.get("guardrail_allowed", False),
            "reason": final_state.get("guardrail_reason"),
            "detail": final_state.get("guardrail_detail"),
            "pii_redacted_input": final_state.get("input_pii_redacted", []),
            "pii_redacted_output": final_state.get("output_pii_redacted", []),
            "pii_redacted_any": len(pii_all) > 0,
            "used_llm_guardrail": final_state.get("used_llm_guardrail", False),
        },
        "sources": final_state.get("sources", []),
        "suggested_questions": final_state.get("suggested_questions", []),
        "llm_used": bool(final_state.get("llm_used", False)),
        "mcp_calls": [
            {"tool": c.get("tool"), "arguments": c.get("arguments"), "error": c.get("error")}
            for c in final_state.get("mcp_calls", [])
        ],
        "ticket_created": final_state.get("ticket_created"),
    }
