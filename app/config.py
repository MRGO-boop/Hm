"""Application settings, loaded from environment variables and an optional .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh", "max"]
ProviderName = Literal["openai", "google"]
GeminiThinkingLevel = Literal["minimal", "low", "medium", "high"]


class Settings(BaseSettings):
    """Runtime configuration.

    All values have safe local-demo defaults except the API key of the selected
    provider (``PROVIDER=google`` reads ``GEMINI_API_KEY``; ``PROVIDER=openai``
    reads ``OPENAI_API_KEY``). Without a key the app still starts and refuses
    gracefully; real chat, embedding, speech-to-text and text-to-speech calls
    are disabled.
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Nova Harbor Labs HR & IT Helpdesk"
    # Server-controlled demo identity. The user can never choose another employee.
    demo_employee_id: str = "E102"

    # --- AI provider selection ---
    # "openai" is the code default; the shipped .env.example selects "google"
    # (free-tier Gemini). Both adapters implement the same Protocols.
    provider: ProviderName = "openai"

    # --- AI provider (Google Gemini, free tier) ---
    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_thinking_level: GeminiThinkingLevel = "minimal"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dimensions: int = 1536
    gemini_stt_model: str = "gemini-transcribe-1"
    gemini_tts_model: str = "gemini-3.8-flash-tts"
    gemini_tts_voice: str = "Kore"
    # Chat on free-tier Flash models can take tens of seconds when the service
    # is busy; voice calls use provider_timeout_seconds (45 s) instead.
    gemini_timeout_seconds: float = 90.0

    # --- AI provider (OpenAI) ---
    openai_api_key: str = ""
    openai_base_url: str | None = None
    chat_model: str = "gpt-6-luna"
    embedding_model: str = "text-embedding-3-small"
    stt_model: str = "gpt-transcribe"
    tts_api: Literal["realtime", "speech"] = "realtime"
    tts_model_realtime: str = "gpt-realtime-2.1-mini"
    tts_model_speech: str = "gpt-4o-mini-tts"
    tts_voice: str = "marin"
    reasoning_effort: ReasoningEffort = "low"
    provider_timeout_seconds: float = 45.0
    provider_max_retries: int = 1

    # --- Policy library / retrieval ---
    policy_dir: Path = Path("policies")
    chroma_dir: Path = Path("data/chroma")
    collection_name: str = "policies"
    retrieval_top_k: int = 4
    retrieval_min_similarity: float = 0.2

    # --- MCP / PostgreSQL (local demo credentials, see db/init.sql) ---
    mcp_database_url: str = (
        "postgresql://helpdesk_mcp:helpdesk_mcp_local_dev@localhost:55432/helpdesk"
    )
    mcp_timeout_seconds: float = 10.0

    # --- Request limits ---
    max_message_chars: int = 2000
    max_answer_chars: int = 1500
    max_audio_bytes: int = 10 * 1024 * 1024
    max_voice_seconds: int = 60

    @property
    def provider_configured(self) -> bool:
        if self.provider == "google":
            return bool(self.gemini_api_key.strip())
        return bool(self.openai_api_key.strip())

    @property
    def provider_key_name(self) -> str:
        """Environment variable that holds the selected provider's API key."""
        return "GEMINI_API_KEY" if self.provider == "google" else "OPENAI_API_KEY"

    @property
    def provider_label(self) -> str:
        return "Google Gemini" if self.provider == "google" else "OpenAI"

    @property
    def active_chat_model(self) -> str:
        return self.gemini_chat_model if self.provider == "google" else self.chat_model

    @property
    def active_embedding_model(self) -> str:
        if self.provider == "google":
            return self.gemini_embedding_model
        return self.embedding_model

    @property
    def active_stt_model(self) -> str:
        return self.gemini_stt_model if self.provider == "google" else self.stt_model

    @property
    def active_tts_model(self) -> str:
        if self.provider == "google":
            return self.gemini_tts_model
        return self.tts_model_speech if self.tts_api == "speech" else self.tts_model_realtime

    @property
    def active_tts_api(self) -> str:
        return "interactions" if self.provider == "google" else self.tts_api

    @property
    def embedding_index_tag(self) -> str:
        """Embedding model tag stored in the index metadata.

        Includes the output dimensionality for Gemini so changing dimensions
        forces a rebuild (stored and query vectors must always match).
        """
        if self.provider == "google":
            return f"{self.gemini_embedding_model}@{self.gemini_embedding_dimensions}"
        return self.embedding_model

    def resolved(self, path: Path) -> Path:
        """Resolve a possibly relative path against the project root."""
        return path if path.is_absolute() else (PROJECT_ROOT / path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
