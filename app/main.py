"""FastAPI backend serving the authenticated HR/IT helpdesk agent, voice, and persistent history."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.auth import (
    authenticate_user,
    change_user_password,
    create_chat_session,
    create_session,
    delete_chat_session,
    delete_session,
    ensure_auth_schema_and_seed,
    ensure_session_and_append_turn,
    get_chat_session_with_messages,
    get_optional_user,
    list_chat_sessions,
    register_user,
    require_user,
    update_user_profile,
    update_user_theme,
)
from app.config import get_settings
from app.guardrails import redact_pii
from app.mcp_client import call_mcp_tool, list_mcp_tools
from app.rag import ingest_policies
from app.voice import strip_markdown_for_speech, synthesize_speech_b64, transcribe_audio

STATIC_DIR = Path(__file__).resolve().parent / "static"
NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_auth_schema_and_seed()
    yield


app = FastAPI(
    title="Acme Corp HR/IT Helpdesk Agent",
    description="LangGraph + pgvector RAG + FastMCP Postgres + Guardrails + Voice + Auth",
    version="2.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---- Pydantic Models ----

class HistoryTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=2000)


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=8, max_length=128)
    phone: str = Field(default="", max_length=24)


class ProfileUpdateRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    email: str = Field(..., min_length=3, max_length=160)
    phone: str = Field(default="", max_length=24)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class ThemeUpdateRequest(BaseModel):
    theme: str = Field(..., pattern="^(light|dark)$")


class CreateSessionRequest(BaseModel):
    title: str = Field(default="New conversation", max_length=72)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    channel: str = Field(default="text", pattern="^(text|voice)$")
    include_audio: bool = Field(default=False)
    session_id: str | None = Field(default=None, max_length=64)
    history: list[HistoryTurn] = Field(default_factory=list)


class VoiceTranscriptRequest(BaseModel):
    transcript: str = Field(..., min_length=1, max_length=2000)
    include_audio: bool = Field(default=True)
    session_id: str | None = Field(default=None, max_length=64)
    history: list[HistoryTurn] = Field(default_factory=list)


# ---- HTML Pages ----

@app.get("/")
async def serve_ui(request: Request) -> Response:
    if not get_optional_user(request):
        return RedirectResponse(url="/login", status_code=302, headers=NO_CACHE_HEADERS)
    return FileResponse(STATIC_DIR / "index.html", headers=NO_CACHE_HEADERS)


@app.get("/login")
async def serve_login(request: Request) -> Response:
    if get_optional_user(request):
        return RedirectResponse(url="/", status_code=302, headers=NO_CACHE_HEADERS)
    return FileResponse(STATIC_DIR / "login.html", headers=NO_CACHE_HEADERS)


# ---- Public Health Check ----

@app.get("/api/health")
async def health() -> dict[str, Any]:
    settings = get_settings()
    mcp_tools: list[str] = []
    mcp_ok = False
    try:
        mcp_tools = await list_mcp_tools()
        mcp_ok = True
    except Exception:
        mcp_ok = False

    return {
        "status": "ok",
        "openai_configured": settings.has_llm_key,
        "ai_mode": "live" if settings.has_llm_key else "offline-fallback",
        "llm_provider": settings.active_provider_name,
        "llm_model": settings.active_model_name,
        "voice_server_enabled": settings.has_openai_key,
        "mcp_connected": mcp_ok,
        "mcp_tools": mcp_tools,
        "embedding_provider": settings.embedding_provider,
    }


# ---- Authentication Endpoints ----

@app.post("/api/auth/register")
async def api_register(req: RegisterRequest, response: Response) -> dict[str, Any]:
    user = register_user(req.username, req.email, req.password, req.phone)
    create_session(user["id"], response)
    return {"user": user}


@app.post("/api/auth/login")
async def api_login(req: LoginRequest, response: Response) -> dict[str, Any]:
    user = authenticate_user(req.identifier, req.password)
    create_session(user["id"], response)
    return {"user": user}


@app.post("/api/auth/logout")
async def api_logout(request: Request, response: Response) -> dict[str, Any]:
    delete_session(request, response)
    return {"logged_out": True}


@app.get("/api/me")
async def api_me(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    return {"user": user}


# ---- Account & Theme Settings (Auth Required) ----

@app.put("/api/account/profile")
async def api_update_profile(
    req: ProfileUpdateRequest,
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    updated = update_user_profile(user["id"], req.username, req.email, req.phone)
    return {"user": updated}


@app.post("/api/account/password")
async def api_change_password(
    req: PasswordChangeRequest,
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    change_user_password(user["id"], req.current_password, req.new_password)
    return {"updated": True}


@app.put("/api/account/theme")
async def api_update_theme(
    req: ThemeUpdateRequest,
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    updated = update_user_theme(user["id"], req.theme)
    return {"user": updated}


# ---- Per-User Persistent Chat History (Auth Required) ----

@app.get("/api/sessions")
async def api_list_sessions(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    return {"sessions": list_chat_sessions(user["id"])}


@app.post("/api/sessions")
async def api_create_session(
    req: CreateSessionRequest,
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    return {"session": create_chat_session(user["id"], req.title)}


@app.get("/api/sessions/{session_id}")
async def api_get_session(
    session_id: str,
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    return {"session": get_chat_session_with_messages(user["id"], session_id)}


@app.delete("/api/sessions/{session_id}")
async def api_delete_session(
    session_id: str,
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    delete_chat_session(user["id"], session_id)
    return {"deleted": True}


# ---- Agent Chat & Voice (Auth Required + Auto-Saved to User's Session) ----

@app.post("/api/chat")
async def chat(
    req: ChatRequest,
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    result = await run_agent(
        req.message,
        channel=req.channel,
        history=[t.model_dump() for t in req.history],
    )
    safe_user_msg, _ = redact_pii(req.message)
    session_id = ensure_session_and_append_turn(
        user_id=user["id"],
        session_id=req.session_id,
        user_message=safe_user_msg,
        assistant_result=result,
        channel=req.channel,
    )
    result["session_id"] = session_id
    if req.include_audio:
        audio_b64 = await synthesize_speech_b64(result["answer"])
        result["audio_base64"] = audio_b64
        result["audio_mime"] = "audio/mpeg" if audio_b64 else None
        result["spoken_text"] = strip_markdown_for_speech(result["answer"])
    return result


@app.post("/api/voice")
async def voice_upload(
    audio: UploadFile = File(...),
    session_id: str | None = Form(default=None),
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    """Audio -> STT (Whisper) -> exact same LangGraph + guardrails -> TTS (MP3)."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        transcript = await transcribe_audio(audio_bytes, audio.filename or "audio.webm")
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"STT failed: {exc}") from exc

    history_turns: list[dict[str, str]] = []
    if session_id:
        try:
            sess = get_chat_session_with_messages(user["id"], session_id)
            history_turns = [
                {"role": m["role"], "content": m["content"]}
                for m in sess["messages"][-6:]
            ]
        except HTTPException:
            session_id = None

    result = await run_agent(transcript, channel="voice", history=history_turns)
    safe_transcript, _ = redact_pii(transcript)
    saved_session_id = ensure_session_and_append_turn(
        user_id=user["id"],
        session_id=session_id,
        user_message=safe_transcript,
        assistant_result=result,
        channel="voice",
    )
    audio_b64 = await synthesize_speech_b64(result["answer"])
    result["session_id"] = saved_session_id
    result["transcript"] = safe_transcript
    result["audio_base64"] = audio_b64
    result["audio_mime"] = "audio/mpeg" if audio_b64 else None
    result["spoken_text"] = strip_markdown_for_speech(result["answer"])
    return result


@app.post("/api/voice/transcript")
async def voice_transcript(
    req: VoiceTranscriptRequest,
    user: dict[str, Any] = Depends(require_user),
) -> dict[str, Any]:
    """Browser STT transcript -> exact same LangGraph + guardrails -> optional TTS."""
    result = await run_agent(
        req.transcript,
        channel="voice",
        history=[t.model_dump() for t in req.history],
    )
    safe_transcript, _ = redact_pii(req.transcript)
    saved_session_id = ensure_session_and_append_turn(
        user_id=user["id"],
        session_id=req.session_id,
        user_message=safe_transcript,
        assistant_result=result,
        channel="voice",
    )
    if req.include_audio:
        audio_b64 = await synthesize_speech_b64(result["answer"])
        result["audio_base64"] = audio_b64
        result["audio_mime"] = "audio/mpeg" if audio_b64 else None
    result["session_id"] = saved_session_id
    result["transcript"] = safe_transcript
    result["spoken_text"] = strip_markdown_for_speech(result["answer"])
    return result


@app.post("/api/ingest")
async def ingest(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    try:
        return ingest_policies()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.get("/api/tickets")
async def list_recent_tickets(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    try:
        return await call_mcp_tool("list_tickets", {})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"MCP error: {exc}") from exc
