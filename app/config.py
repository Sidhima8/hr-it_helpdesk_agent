"""Application configuration loaded from environment variables / .env file.

Automatically supports OpenAI, Google Gemini, or Groq API keys without requiring
manual base URL changes. API keys remain strictly server-side.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _is_real_key(val: str) -> bool:
    s = (val or "").strip()
    if not s:
        return False
    lower = s.lower()
    return not (
        s.startswith("sk-your-")
        or s.startswith("AIza-your-")
        or s.startswith("gsk_your-")
        or "your-" in lower
        or "placeholder" in lower
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Providers (set any ONE real key in .env; OpenAI takes priority)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    embedding_provider: str = "auto"  # auto | openai | local

    # Voice (OpenAI Whisper STT + OpenAI TTS)
    stt_model: str = "whisper-1"
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"

    # Postgres + pgvector
    database_url: str = "postgresql://helpdesk_admin:change_me_in_prod@localhost:5432/helpdesk"

    # MCP Server
    mcp_server_url: str = "http://localhost:8001/mcp"

    # RAG & Guardrails
    docs_dir: Path = PROJECT_ROOT / "docs"
    rag_top_k: int = 4
    rag_min_similarity: float = 0.30
    use_llm_guardrails: bool = True

    @property
    def has_openai_key(self) -> bool:
        """True if an actual OpenAI key is configured (used for OpenAI embeddings/Whisper/TTS)."""
        return _is_real_key(self.openai_api_key) and "openai.com" in self.openai_base_url

    @property
    def active_llm(self) -> tuple[str, str, str, str] | None:
        """Return (provider_name, api_key, base_url, model) for the active LLM, or None."""
        if _is_real_key(self.openai_api_key):
            provider = "openai" if "openai.com" in self.openai_base_url else "openai-compatible"
            return (provider, self.openai_api_key.strip(), self.openai_base_url.strip(), self.llm_model.strip())
        if _is_real_key(self.gemini_api_key):
            return (
                "gemini",
                self.gemini_api_key.strip(),
                "https://generativelanguage.googleapis.com/v1beta/openai/",
                self.gemini_model.strip(),
            )
        if _is_real_key(self.groq_api_key):
            return (
                "groq",
                self.groq_api_key.strip(),
                "https://api.groq.com/openai/v1",
                self.groq_model.strip(),
            )
        return None

    @property
    def has_llm_key(self) -> bool:
        return self.active_llm is not None

    @property
    def active_provider_name(self) -> str:
        return self.active_llm[0] if self.active_llm else "offline-fallback"

    @property
    def active_model_name(self) -> str:
        return self.active_llm[3] if self.active_llm else "offline-rules"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
