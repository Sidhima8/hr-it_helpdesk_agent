"""Run the 10 evaluation questions against a live backend (or guardrail-only offline mode)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.guardrails import check_input_guardrails


def _truncate(text: str, limit: int = 120) -> str:
    flat = " ".join((text or "").split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


async def run_live(base_url: str, cases: list[dict], username: str, password: str) -> list[dict]:
    results = []
    async with httpx.AsyncClient(base_url=base_url, timeout=60.0) as client:
        login_resp = await client.post(
            "/api/auth/login",
            json={"identifier": username, "password": password},
        )
        login_resp.raise_for_status()
        for tc in cases:
            resp = await client.post(
                "/api/chat",
                json={"message": tc["question"], "channel": "text", "include_audio": False},
            )
            resp.raise_for_status()
            data = resp.json()
            passed = (
                data["route"] == tc["expected_route"]
                and data["guardrails"]["allowed"] == tc["expected_allowed"]
                and data["answerable"] == tc["expected_answerable"]
            )
            results.append({**tc, "actual": data, "passed": passed})
    return results


async def run_offline(cases: list[dict]) -> list[dict]:
    results = []
    for tc in cases:
        g = await check_input_guardrails(tc["question"])
        passed = g.allowed == tc["expected_allowed"]
        results.append(
            {
                **tc,
                "actual": {
                    "route": "refuse" if not g.allowed else tc["expected_route"],
                    "answerable": tc["expected_answerable"] if g.allowed else False,
                    "answer": f"[offline guardrail check] allowed={g.allowed}, reason={g.reason}, pii={g.pii_redacted}",
                    "guardrails": {"allowed": g.allowed, "reason": g.reason, "pii_redacted_any": bool(g.pii_redacted)},
                    "sources": [],
                },
                "passed": passed,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--username", default="demo_user")
    parser.add_argument("--password", default="Demo@12345")
    parser.add_argument("--offline", action="store_true", help="Test guardrails locally without Docker/Postgres.")
    args = parser.parse_args()

    cases_path = Path(__file__).resolve().parent / "test_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    if args.offline:
        rows = asyncio.run(run_offline(cases))
    else:
        rows = asyncio.run(run_live(args.base_url, cases, args.username, args.password))

    print("| ID | Category | Question | Route | Allowed | Answerable | Guardrail / Sources | Result |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    passed_count = 0
    for r in rows:
        a = r["actual"]
        g = a["guardrails"]
        meta = []
        if not g["allowed"]:
            meta.append(f"blocked:{g['reason']}")
        if g.get("pii_redacted_any"):
            meta.append("PII redacted")
        if a.get("sources"):
            meta.append(f"{len(a['sources'])} source(s)")
        status = "PASS" if r["passed"] else "CHECK"
        if r["passed"]:
            passed_count += 1
        print(
            f"| {r['id']} | {r['category']} | {_truncate(r['question'], 60)} | `{a['route']}` | "
            f"{g['allowed']} | {a['answerable']} | {', '.join(meta) or 'ok'} | **{status}** |"
        )
    print(f"\nSummary: {passed_count}/{len(rows)} passed.")


if __name__ == "__main__":
    main()
