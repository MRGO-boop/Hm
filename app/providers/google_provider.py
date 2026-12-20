"""Google Gemini adapters (``google-genai`` SDK).

Implements the same four Protocols as the OpenAI adapter:

* Chat / structured output: ``models.generate_content`` with a Pydantic
  ``response_schema`` and JSON MIME type, so the router and answerer receive
  typed objects or the call fails safely. ``thinking_level`` is configurable
  (``minimal`` keeps free-tier latency low on Flash-Lite models).
* Embeddings: ``gemini-embedding-001`` via ``models.embed_content`` with
  ``task_type`` RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY and a configurable
  ``output_dimensionality``. Vectors are L2-normalised in the adapter, as the
  Gemini docs require for non-default (truncated) dimensions.
* Speech-to-text: ``gemini-transcribe-1`` through the Interactions API with
  inline base64 audio (our uploads are capped at 10 MB, below the 20 MB inline
  limit) in verbatim transcription mode.
* Text-to-speech: ``gemini-3.8-flash-tts`` through the Interactions API. Unary
  requests return a complete 24 kHz mono WAV, so the base64 payload is decoded
  and checked for a RIFF header before it is returned.

The client always pins ``api_version="v1beta"``: TTS models are documented to
return 404 on the default ``v1`` version of google-genai >= 3.

Every failure is converted to a :class:`ProviderError` carrying only a short
code; vendor error text (which can echo request details) is never propagated.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
from typing import Any

from app.config import Settings
from app.providers.base import (
    ProviderError,
    STTError,
    SynthesizedAudio,
    TModel,
    TTSError,
)

try:  # google-genai is a pinned runtime dependency; import errors surface at startup.
    from google import genai
    from google.genai import types as genai_types
except Exception:  # pragma: no cover - only when dependency is missing
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

# Our validated upload MIME types (see app/voice.py) -> Gemini Transcribe 1
# supported audio MIME types. audio/mp4 (M4A container) is sent as audio/m4a.
GEMINI_AUDIO_MIME: dict[str, str] = {
    "audio/webm": "audio/webm",
    "audio/ogg": "audio/ogg",
    "audio/wav": "audio/wav",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/mpeg": "audio/mpeg",
    "audio/mp3": "audio/mp3",
    "audio/mp4": "audio/m4a",
    "audio/m4a": "audio/m4a",
    "audio/x-m4a": "audio/m4a",
    "audio/flac": "audio/flac",
    "audio/x-flac": "audio/flac",
}

_STT_MODE_VERBATIM = {"type": "verbatim"}

logger = logging.getLogger("helpdesk.providers.google")


def _safe_error_info(exc: BaseException) -> str:
    """Describe a failure without vendor text (which could echo request data)."""
    status = getattr(exc, "code", None)
    if not isinstance(status, int):
        status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    return f"{name}(status={status})" if isinstance(status, int) else name


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or (
        "timeout" in type(exc).__name__.lower()
    )


class GoogleChatModel:
    """Structured-output chat through ``generate_content``."""

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        thinking_level: str = "minimal",
    ) -> None:
        self._client = client
        self._model = model
        self._thinking_level = str(thinking_level).upper()

    def _config(self, *, system: str, output_model: type[TModel], max_output_tokens: int) -> Any:
        return genai_types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=output_model,
            max_output_tokens=max_output_tokens,
            temperature=0.0,
            thinking_config=genai_types.ThinkingConfig(
                thinking_level=genai_types.ThinkingLevel[self._thinking_level]
            ),
        )

    async def generate(
        self,
        *,
        system: str,
        user: str,
        output_model: type[TModel],
        max_output_tokens: int = 400,
    ) -> TModel:
        try:
            config = self._config(
                system=system, output_model=output_model, max_output_tokens=max_output_tokens
            )
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=user,
                config=config,
            )
        except ProviderError:
            raise
        except Exception as exc:
            logger.warning("gemini chat call failed: %s", _safe_error_info(exc))
            raise ProviderError("provider_unavailable") from None

        parsed = getattr(response, "parsed", None)
        if parsed is None:
            text = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise ProviderError("provider_bad_output")
            try:
                parsed = output_model.model_validate_json(text)
            except Exception:
                raise ProviderError("provider_bad_output") from None
        if isinstance(parsed, output_model):
            return parsed
        try:
            if hasattr(parsed, "model_dump"):
                return output_model.model_validate(parsed.model_dump())
            return output_model.model_validate(parsed)
        except Exception:
            raise ProviderError("provider_bad_output") from None


class GoogleEmbeddingProvider:
    """``gemini-embedding-001`` embeddings with a retrieval task type.

    ``embed`` is used for documents at ingestion time and for queries at
    retrieval time, so two instances with different ``task_type`` values are
    created from the same client (see :func:`build_google_providers`).
    """

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        dimensions: int = 1536,
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int = 64,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self._client = client
        self._model = model
        self._dimensions = int(dimensions)
        self._task_type = task_type
        self._batch_size = max(1, batch_size)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                response = await self._client.aio.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=genai_types.EmbedContentConfig(
                        task_type=self._task_type,
                        output_dimensionality=self._dimensions,
                    ),
                )
                items = list(getattr(response, "embeddings", None) or [])
                if len(items) != len(batch):
                    raise ProviderError("provider_bad_output")
                for item in items:
                    values = [float(component) for component in (getattr(item, "values", None) or [])]
                    # gemini-embedding-001 must be normalised manually when
                    # output_dimensionality is below the 3072 default; doing it
                    # unconditionally is harmless for already-normalised output.
                    if len(values) != self._dimensions:
                        raise ProviderError("provider_bad_output")
                    norm = math.sqrt(sum(component * component for component in values))
                    if not math.isfinite(norm) or norm <= 0.0:
                        raise ProviderError("provider_bad_output")
                    vectors.append([component / norm for component in values])
        except ProviderError:
            raise
        except Exception as exc:
            logger.warning("gemini embedding call failed: %s", _safe_error_info(exc))
            raise ProviderError("provider_unavailable") from None
        return vectors


class GoogleSTTProvider:
    """Transcription through the Interactions API with inline audio bytes."""

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        timeout_seconds: float = 45.0,
    ) -> None:
        self._client = client
        self._model = model
        self._timeout = timeout_seconds

    async def transcribe(self, audio: bytes, *, filename: str, content_type: str) -> str:
        declared = (content_type or "").split(";")[0].strip().lower()
        mime_type = GEMINI_AUDIO_MIME.get(declared, "audio/wav")
        payload = base64.b64encode(audio).decode("ascii")
        try:
            interaction = await asyncio.wait_for(
                self._client.aio.interactions.create(
                    model=self._model,
                    input=[{"type": "audio", "data": payload, "mime_type": mime_type}],
                    generation_config={
                        "transcription_config": {"mode": dict(_STT_MODE_VERBATIM)}
                    },
                ),
                timeout=self._timeout,
            )
        except Exception as exc:
            logger.warning("gemini speech-to-text call failed: %s", _safe_error_info(exc))
            raise STTError("stt_failed") from None
        text = getattr(interaction, "output_text", "") or ""
        return str(text).strip()


class GoogleTTS:
    """One-shot TTS through the Interactions API (unary WAV response)."""

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        voice: str,
        timeout_seconds: float = 45.0,
    ) -> None:
        self._client = client
        self._model = model
        self._voice = voice
        self._timeout = timeout_seconds

    async def synthesize(self, text: str) -> SynthesizedAudio:
        try:
            interaction = await asyncio.wait_for(
                self._client.aio.interactions.create(
                    model=self._model,
                    input=[
                        {
                            "type": "user_input",
                            "content": [{"type": "text", "text": text}],
                        }
                    ],
                    response_format={"type": "audio"},
                    generation_config={"speech_config": [{"voice": self._voice}]},
                ),
                timeout=self._timeout,
            )
        except Exception as exc:
            logger.warning("gemini text-to-speech call failed: %s", _safe_error_info(exc))
            if _is_timeout(exc):
                raise TTSError("tts_timeout") from None
            raise TTSError("tts_failed") from None

        status = getattr(interaction, "status", None)
        if status is not None and status != "completed":
            raise TTSError("tts_failed")
        audio = getattr(interaction, "output_audio", None)
        raw = getattr(audio, "data", None)
        if not raw:
            raise TTSError("tts_failed")
        try:
            data = (
                base64.b64decode(raw, validate=True)
                if isinstance(raw, str)
                else bytes(raw)
            )
        except Exception:
            raise TTSError("tts_failed") from None
        if len(data) < 44 or not data.startswith(b"RIFF"):
            raise TTSError("tts_failed")
        mime_type = getattr(audio, "mime_type", None) or "audio/wav"
        return SynthesizedAudio(mime_type=str(mime_type), data=data)


def create_google_client(settings: Settings) -> Any:
    """Build a google-genai client pinned to v1beta.

    No network call is made here. Retries are bounded by
    ``provider_max_retries`` (default 1 retry) and cover rate-limit/transient
    statuses only.
    """
    if genai is None or genai_types is None:  # pragma: no cover
        raise ProviderError("provider_sdk_missing")
    options = genai_types.HttpOptions(
        api_version="v1beta",
        timeout=int(settings.gemini_timeout_seconds * 1000),
        retry_options=genai_types.HttpRetryOptions(
            attempts=max(1, settings.provider_max_retries + 1),
            initial_delay=1.0,
            max_delay=8.0,
            http_status_codes=[429, 500, 502, 503, 504],
        ),
    )
    return genai.Client(api_key=settings.gemini_api_key, http_options=options)


def build_google_providers(settings: Settings) -> dict[str, Any]:
    """Build the configured Gemini provider set from settings."""
    client = create_google_client(settings)
    chat = GoogleChatModel(
        client,
        model=settings.gemini_chat_model,
        thinking_level=settings.gemini_thinking_level,
    )
    document_embedder = GoogleEmbeddingProvider(
        client,
        model=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
        task_type="RETRIEVAL_DOCUMENT",
    )
    query_embedder = GoogleEmbeddingProvider(
        client,
        model=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
        task_type="RETRIEVAL_QUERY",
    )
    stt = GoogleSTTProvider(
        client,
        model=settings.gemini_stt_model,
        timeout_seconds=settings.provider_timeout_seconds,
    )
    tts = GoogleTTS(
        client,
        model=settings.gemini_tts_model,
        voice=settings.gemini_tts_voice,
        timeout_seconds=settings.provider_timeout_seconds,
    )
    return {
        "client": client,
        "chat": chat,
        "embedder": document_embedder,
        "query_embedder": query_embedder,
        "stt": stt,
        "tts": tts,
        "tts_model": settings.gemini_tts_model,
    }
