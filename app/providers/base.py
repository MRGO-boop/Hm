"""Provider interfaces.

Chat, embeddings, speech-to-text and text-to-speech are each behind a small
Protocol. The LangGraph agent and the API depend only on these Protocols, so
tests and offline demos can swap in deterministic fakes and a different
vendor only needs new adapter classes.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel


async def close_client(client: Any) -> None:
    """Best-effort close for OpenAI (async ``close``) and google-genai (``aio.aclose``)."""
    aio = getattr(client, "aio", None)
    aclose = getattr(aio, "aclose", None) if aio is not None else None
    close = getattr(client, "close", None)
    for fn in (aclose, close):
        if callable(fn):
            try:
                result = fn()
                if inspect.isawaitable(result):
                    await result
            except Exception:
                pass
            return


class ProviderError(RuntimeError):
    """Safe, categorised provider failure. The message is a code, never raw details."""

    def __init__(self, code: str = "provider_unavailable") -> None:
        super().__init__(code)
        self.code = code


class STTError(ProviderError):
    """Speech-to-text failed."""


class TTSError(ProviderError):
    """Text-to-speech failed."""


@dataclass(frozen=True)
class SynthesizedAudio:
    mime_type: str
    data: bytes


TModel = TypeVar("TModel", bound=BaseModel)


class ChatModel(Protocol):
    async def generate(
        self,
        *,
        system: str,
        user: str,
        output_model: type[TModel],
        max_output_tokens: int = 400,
    ) -> TModel: ...


class EmbeddingProvider(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class STTProvider(Protocol):
    async def transcribe(
        self, audio: bytes, *, filename: str, content_type: str
    ) -> str: ...


class TTSProvider(Protocol):
    async def synthesize(self, text: str) -> SynthesizedAudio: ...
