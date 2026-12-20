"""OpenAI adapters (``openai`` SDK v3).

* Chat/structured output: Responses API via ``client.responses.parse`` with a
  Pydantic ``text_format`` (strict JSON schema), so the router and answerer
  return typed objects or raise.
* Embeddings: ``text-embedding-3-small``.
* Speech-to-text: ``gpt-transcribe`` on ``/v1/audio/transcriptions``.
* Text-to-speech: default is the current Realtime API model
  ``gpt-realtime-2.1-mini`` (``/v1/audio/speech`` models are documented to shut
  down on 2027-01-06). ``TTS_API=speech`` selects the legacy Speech API
  (``gpt-4o-mini-tts``) as a fallback.

Every failure is converted to a :class:`ProviderError` carrying only a short
code; vendor error text (which can echo request details) is never propagated.
"""

from __future__ import annotations

import asyncio
import base64
import io
import wave
from typing import Any, Callable

from pydantic import ValidationError

from app.config import Settings
from app.providers.base import (
    ProviderError,
    STTError,
    SynthesizedAudio,
    TModel,
    TTSError,
)

try:  # openai is a pinned runtime dependency; import errors surface at startup.
    from openai import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        AsyncOpenAI,
        RateLimitError,
    )
except Exception:  # pragma: no cover - only when dependency is missing
    AsyncOpenAI = None  # type: ignore[assignment,misc]
    APIConnectionError = APIStatusError = APITimeoutError = RateLimitError = Exception  # type: ignore[misc,assignment]

_API_ERRORS = (APIConnectionError, APIStatusError, APITimeoutError, RateLimitError)


def pcm16_to_wav(pcm: bytes, *, sample_rate: int = 24000, channels: int = 1) -> bytes:
    """Wrap raw little-endian 16-bit PCM in a WAV container."""
    if len(pcm) % 2:
        pcm = pcm[:-1]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm)
    return buffer.getvalue()


class OpenAIChatModel:
    """Structured-output chat through the Responses API."""

    def __init__(self, client: Any, *, model: str, reasoning_effort: str = "low") -> None:
        self._client = client
        self._model = model
        self._reasoning_effort = reasoning_effort

    async def generate(
        self,
        *,
        system: str,
        user: str,
        output_model: type[TModel],
        max_output_tokens: int = 400,
    ) -> TModel:
        try:
            response = await self._client.responses.parse(
                model=self._model,
                instructions=system,
                input=user,
                text_format=output_model,
                max_output_tokens=max_output_tokens,
                reasoning={"effort": self._reasoning_effort},
            )
        except _API_ERRORS:
            raise ProviderError("provider_unavailable") from None
        except ValidationError:
            raise ProviderError("provider_bad_output") from None
        except ProviderError:
            raise
        except Exception:
            raise ProviderError("provider_error") from None

        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            # Safety refusal, truncated output, or otherwise unparseable output.
            raise ProviderError("provider_bad_output")
        if isinstance(parsed, output_model):
            return parsed
        try:
            if hasattr(parsed, "model_dump"):
                return output_model.model_validate(parsed.model_dump())
            return output_model.model_validate(parsed)
        except Exception:
            raise ProviderError("provider_bad_output") from None


class OpenAIEmbeddingProvider:
    def __init__(self, client: Any, *, model: str, batch_size: int = 64) -> None:
        self._client = client
        self._model = model
        self._batch_size = max(1, batch_size)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                response = await self._client.embeddings.create(
                    model=self._model, input=batch
                )
                items = sorted(response.data, key=lambda item: item.index)
                if len(items) != len(batch):
                    raise ProviderError("provider_bad_output")
                for item in items:
                    vectors.append([float(component) for component in item.embedding])
        except ProviderError:
            raise
        except Exception:
            raise ProviderError("provider_unavailable") from None
        return vectors


class OpenAISTTProvider:
    def __init__(self, client: Any, *, model: str) -> None:
        self._client = client
        self._model = model

    async def transcribe(self, audio: bytes, *, filename: str, content_type: str) -> str:
        try:
            result = await self._client.audio.transcriptions.create(
                model=self._model,
                file=(filename, audio, content_type),
            )
        except Exception:
            raise STTError("stt_failed") from None
        text = getattr(result, "text", "")
        return str(text or "").strip()


class OpenAISpeechTTS:
    """Legacy Speech API synthesis (``/v1/audio/speech``)."""

    def __init__(self, client: Any, *, model: str, voice: str) -> None:
        self._client = client
        self._model = model
        self._voice = voice

    async def synthesize(self, text: str) -> SynthesizedAudio:
        params: dict[str, Any] = {
            "model": self._model,
            "voice": self._voice,
            "input": text,
            "response_format": "mp3",
        }
        if self._model.startswith("gpt-"):
            params["instructions"] = (
                "Speak clearly and calmly as a helpful HR and IT helpdesk assistant."
            )
        try:
            response = await self._client.audio.speech.create(**params)
            data = bytes(response.content)
        except Exception:
            raise TTSError("tts_failed") from None
        if not data:
            raise TTSError("tts_failed")
        return SynthesizedAudio(mime_type="audio/mpeg", data=data)


_TTS_INSTRUCTIONS = (
    "You are a text-to-speech reader. Read the user's message aloud exactly as written, "
    "word for word, in a clear, calm, neutral voice. Do not add, remove, summarise, "
    "answer, or comment on anything. If the message contains bracketed placeholders "
    "such as [REDACTED_EMAIL], read them as 'redacted'."
)


class OpenAIRealtimeTTS:
    """One-shot TTS through the Realtime API (default model ``gpt-realtime-2.1-mini``).

    A server-side WebSocket is opened per answer. The final checked answer is
    sent as the only input in an out-of-band response (``conversation: "none"``)
    requesting 24 kHz PCM audio, which is wrapped in a WAV container.

    ``connect`` is injectable so the event loop can be unit-tested without a
    network connection.
    """

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        voice: str,
        timeout_seconds: float = 30.0,
        connect: Callable[..., Any] | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._voice = voice
        self._timeout = timeout_seconds
        self._connect = connect or client.realtime.connect

    async def synthesize(self, text: str) -> SynthesizedAudio:
        pcm = bytearray()
        status: str | None = None
        request: dict[str, Any] = {
            "conversation": "none",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                }
            ],
            "instructions": _TTS_INSTRUCTIONS,
            "output_modalities": ["audio"],
            "audio": {
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": self._voice,
                }
            },
        }
        try:
            async with asyncio.timeout(self._timeout):
                async with self._connect(model=self._model) as connection:
                    await connection.response.create(response=request)
                    async for event in connection:
                        event_type = getattr(event, "type", None)
                        if event_type == "response.output_audio.delta":
                            try:
                                pcm.extend(base64.b64decode(getattr(event, "delta", "")))
                            except Exception:
                                raise TTSError("tts_failed") from None
                        elif event_type == "response.done":
                            response_obj = getattr(event, "response", None)
                            status = getattr(response_obj, "status", None)
                            break
                        elif event_type == "error":
                            raise TTSError("tts_failed")
        except TTSError:
            raise
        except (TimeoutError, asyncio.TimeoutError):
            raise TTSError("tts_timeout") from None
        except Exception:
            raise TTSError("tts_failed") from None
        if status != "completed" or not pcm:
            raise TTSError("tts_failed")
        return SynthesizedAudio(
            mime_type="audio/wav", data=pcm16_to_wav(bytes(pcm), sample_rate=24000)
        )


def create_openai_client(settings: Settings) -> Any:
    if AsyncOpenAI is None:  # pragma: no cover
        raise ProviderError("provider_sdk_missing")
    kwargs: dict[str, Any] = {
        "api_key": settings.openai_api_key,
        "timeout": settings.provider_timeout_seconds,
        "max_retries": settings.provider_max_retries,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return AsyncOpenAI(**kwargs)


def build_openai_providers(settings: Settings) -> dict[str, Any]:
    """Build the configured provider set from settings."""
    client = create_openai_client(settings)
    chat = OpenAIChatModel(
        client, model=settings.chat_model, reasoning_effort=settings.reasoning_effort
    )
    embedder = OpenAIEmbeddingProvider(client, model=settings.embedding_model)
    stt = OpenAISTTProvider(client, model=settings.stt_model)
    if settings.tts_api == "speech":
        tts: Any = OpenAISpeechTTS(
            client, model=settings.tts_model_speech, voice=settings.tts_voice
        )
        tts_model = settings.tts_model_speech
    else:
        tts = OpenAIRealtimeTTS(
            client,
            model=settings.tts_model_realtime,
            voice=settings.tts_voice,
            timeout_seconds=settings.provider_timeout_seconds,
        )
        tts_model = settings.tts_model_realtime
    return {
        "client": client,
        "chat": chat,
        "embedder": embedder,
        "stt": stt,
        "tts": tts,
        "tts_model": tts_model,
    }
