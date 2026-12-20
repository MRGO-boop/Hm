"""Wiring: build the agent, providers and MCP client from settings."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Any

from app.config import PROJECT_ROOT, Settings
from app.graph import HelpdeskAgent
from app.mcp_client import StdioMCPClient
from app.providers.base import EmbeddingProvider, ProviderError, STTProvider, TTSProvider
from app.providers.google_provider import build_google_providers
from app.providers.openai_provider import build_openai_providers
from app.rag.index import PolicyIndex
from app.rag.retriever import Retriever

logger = logging.getLogger("helpdesk.bootstrap")


@dataclass
class Services:
    settings: Settings
    agent: HelpdeskAgent
    stt: STTProvider | None
    tts: TTSProvider | None
    tts_model: str | None = None
    # True only when real AI providers were constructed from configuration.
    # Tests inject deterministic fakes and set this explicitly.
    provider_configured: bool = False


class _UnconfiguredEmbedder:
    """Placeholder embedder used when no AI provider key is configured."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise ProviderError("provider_not_configured")


def build_services(settings: Settings) -> Services:
    providers: dict[str, Any] = {}
    if settings.provider_configured:
        try:
            if settings.provider == "google":
                providers = build_google_providers(settings)
            else:
                providers = build_openai_providers(settings)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("AI provider setup failed: %s", type(exc).__name__)
            providers = {}

    if providers:
        embedder: EmbeddingProvider = providers["embedder"]
        # Gemini uses an asymmetric retrieval embedding task for queries; other
        # providers (and the old dict shape) reuse the same embedder.
        query_embedder: EmbeddingProvider = providers.get("query_embedder", embedder)
        chat = providers["chat"]
        stt: STTProvider | None = providers["stt"]
        tts: TTSProvider | None = providers["tts"]
        tts_model: str | None = providers.get("tts_model")
    else:
        embedder = _UnconfiguredEmbedder()
        query_embedder = embedder
        chat = None
        stt = None
        tts = None
        tts_model = None

    index = PolicyIndex(settings.resolved(settings.chroma_dir), settings.collection_name)
    retriever = Retriever(
        index,
        query_embedder,
        top_k=settings.retrieval_top_k,
        min_similarity=settings.retrieval_min_similarity,
    )

    mcp_client = StdioMCPClient(
        command=[sys.executable, "-m", "app.mcp_server"],
        cwd=str(PROJECT_ROOT),
        env={
            "MCP_DATABASE_URL": settings.mcp_database_url,
            "PYTHONPATH": str(PROJECT_ROOT),
        },
        timeout_seconds=settings.mcp_timeout_seconds,
    )

    agent = HelpdeskAgent(
        settings=settings,
        chat=chat,
        retriever=retriever,
        mcp_client=mcp_client,
    )
    return Services(
        settings=settings,
        agent=agent,
        stt=stt,
        tts=tts,
        tts_model=tts_model,
        provider_configured=bool(providers),
    )
