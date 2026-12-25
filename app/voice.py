"""Voice pipeline (STT -> same LangGraph agent + guardrails -> TTS)."""

from __future__ import annotations

import base64
import io
import re

from app.config import get_settings


def strip_markdown_for_speech(text: str) -> str:
    """Clean markdown formatting so TTS reads the response naturally."""
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[-*]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"›", "section", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


async def transcribe_audio(audio_bytes: bytes, filename: str = "audio.webm") -> str:
    """Convert spoken audio to text using OpenAI Whisper."""
    settings = get_settings()
    if not settings.has_openai_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured for server-side Whisper STT. "
            "Use the browser speech-to-text mode or set OPENAI_API_KEY in .env."
        )

    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
    )
    buf = io.BytesIO(audio_bytes)
    buf.name = filename or "audio.webm"
    transcript = await client.audio.transcriptions.create(
        model=settings.stt_model,
        file=buf,
    )
    return (transcript.text or "").strip()


async def synthesize_speech_b64(text: str) -> str | None:
    """Convert guardrailed response text to base64 MP3 using OpenAI TTS."""
    settings = get_settings()
    if not settings.has_openai_key:
        return None

    spoken_text = strip_markdown_for_speech(text)[:4000]
    if not spoken_text:
        return None

    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
    )
    response = await client.audio.speech.create(
        model=settings.tts_model,
        voice=settings.tts_voice,
        input=spoken_text,
        response_format="mp3",
    )
    return base64.b64encode(response.content).decode("ascii")
