"""Adapter tests for the Google Gemini plumbing using an in-process fake SDK.

No network calls or credentials are made: a tiny fake ``client.aio`` records
request shapes and returns fake responses. These tests pin down:

* the structured-output request (JSON MIME type, Pydantic schema, thinking level),
* embeddings (asymmetric ``task_type``, output dimensionality, L2 normalisation
  required by Gemini for truncated dimensions, batching),
* Interactions API speech-to-text (inline base64 audio, verbatim mode) and
  text-to-speech (unary WAV decoding),
* error containment (vendor error text never leaks into exceptions or logs),
* the v1beta pin (TTS returns 404 on the SDK's default v1),
* provider-aware settings, health/session payloads and "not configured" copy.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types

from app.bootstrap import build_services
from app.config import PROJECT_ROOT, Settings
from app.providers.base import ProviderError, STTError, TTSError, close_client
from app.providers.fake import FakeSTT, FakeTTS
from app.providers.google_provider import (
    GoogleChatModel,
    GoogleEmbeddingProvider,
    GoogleSTTProvider,
    GoogleTTS,
    build_google_providers,
    create_google_client,
)
from app.schemas import PolicyAnswerDraft, RouteDecision

SECRET_MARKER = "AQ.secret-marker-should-never-leak"


def _wav_bytes() -> bytes:
    return (
        b"RIFF"
        + (40).to_bytes(4, "little")
        + b"WAVE"
        + b"fmt "
        + (16).to_bytes(4, "little")
        + b"\x01\x00\x01\x00"
        + (24000).to_bytes(4, "little")
        + (48000).to_bytes(4, "little")
        + b"\x02\x00\x10\x00"
        + b"data"
        + (4).to_bytes(4, "little")
        + b"\x00\x00\x00\x00"
    )


class _FakeGenerateAPI:
    def __init__(self, result: Any = None, error: BaseException | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


class _FakeEmbedAPI:
    def __init__(self, responses: list[Any] | None = None, error: BaseException | None = None) -> None:
        self.responses = list(responses or [])
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def embed_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        if not self.responses:
            raise AssertionError("unexpected extra embed_content call")
        return self.responses.pop(0)


class _FakeInteractions:
    def __init__(self, result: Any = None, error: BaseException | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.error, asyncio.TimeoutError):
            await asyncio.sleep(10)  # exercises asyncio.wait_for in the adapter
        if self.error is not None:
            raise self.error
        return self.result


def _client(
    *,
    generate: _FakeGenerateAPI | None = None,
    embed: _FakeEmbedAPI | None = None,
    interactions: _FakeInteractions | None = None,
) -> Any:
    aio = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=generate.generate_content if generate is not None else None,
            embed_content=embed.embed_content if embed is not None else None,
        ),
        interactions=interactions,
    )
    return SimpleNamespace(aio=aio)


def _embed_response(*vectors: list[float]) -> Any:
    return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vectors])


# ------------------------------------------------------------ settings/config


def test_default_settings_remain_openai() -> None:
    settings = Settings(_env_file=None, openai_api_key="not-a-real-key")
    assert settings.provider == "openai"
    assert settings.provider_configured is True
    assert settings.provider_key_name == "OPENAI_API_KEY"
    assert settings.provider_label == "OpenAI"
    assert settings.active_chat_model == "gpt-6-luna"
    assert settings.active_embedding_model == "text-embedding-3-small"
    assert settings.active_stt_model == "gpt-transcribe"
    assert settings.active_tts_model == "gpt-realtime-2.1-mini"
    assert settings.active_tts_api == "realtime"
    assert settings.embedding_index_tag == "text-embedding-3-small"


def test_google_settings_are_provider_aware() -> None:
    settings = Settings(
        _env_file=None,
        provider="google",
        gemini_api_key="not-a-real-key",
        gemini_embedding_dimensions=768,
    )
    assert settings.provider_configured is True
    assert settings.provider_key_name == "GEMINI_API_KEY"
    assert settings.provider_label == "Google Gemini"
    assert settings.active_chat_model == "gemini-3.5-flash-lite"
    assert settings.gemini_thinking_level == "minimal"
    assert settings.active_embedding_model == "gemini-embedding-001"
    assert settings.active_stt_model == "gemini-transcribe-1"
    assert settings.active_tts_model == "gemini-3.8-flash-tts"
    assert settings.active_tts_api == "interactions"
    assert settings.embedding_index_tag == "gemini-embedding-001@768"


def test_google_requires_its_own_key() -> None:
    # An OpenAI key must never make the Google provider look configured.
    settings = Settings(
        _env_file=None,
        provider="google",
        gemini_api_key="   ",
        openai_api_key="not-a-real-key",
    )
    assert settings.provider_configured is False

    openai_settings = Settings(
        _env_file=None,
        provider="openai",
        gemini_api_key="not-a-real-key",
        openai_api_key="",
    )
    assert openai_settings.provider_configured is False


# ----------------------------------------------------------------- chat model


async def test_chat_sends_json_schema_and_thinking_level() -> None:
    api = _FakeGenerateAPI(
        SimpleNamespace(
            parsed=RouteDecision(route="policy", suspected_injection=False, reason="leave"),
            text=None,
        )
    )
    chat = GoogleChatModel(_client(generate=api), model="gemini-3.5-flash-lite", thinking_level="minimal")
    result = await chat.generate(
        system="route this",
        user="<user_message>{}</user_message>",
        output_model=RouteDecision,
        max_output_tokens=120,
    )

    assert result == RouteDecision(route="policy", suspected_injection=False, reason="leave")
    assert len(api.calls) == 1
    call = api.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["contents"] == "<user_message>{}</user_message>"
    config = call["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert config.system_instruction == "route this"
    assert config.response_mime_type == "application/json"
    assert config.response_schema is RouteDecision
    assert config.max_output_tokens == 120
    assert config.temperature == 0.0
    assert config.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL


async def test_chat_parses_draft_from_text_fallback_and_dict() -> None:
    draft = {
        "answerable": True,
        "answer": "20 days of annual leave.",
        "citation_ids": ["LEAVE-2"],
    }
    api = _FakeGenerateAPI(SimpleNamespace(parsed=None, text=json.dumps(draft)))
    chat = GoogleChatModel(_client(generate=api), model="gemini-3.5-flash-lite")
    result = await chat.generate(system="answer", user="question", output_model=PolicyAnswerDraft)
    assert isinstance(result, PolicyAnswerDraft)
    assert result.answerable is True
    assert result.citation_ids == ["LEAVE-2"]

    api_dict = _FakeGenerateAPI(SimpleNamespace(parsed=draft, text=None))
    chat_dict = GoogleChatModel(_client(generate=api_dict), model="gemini-3.5-flash-lite")
    result_dict = await chat_dict.generate(system="answer", user="question", output_model=PolicyAnswerDraft)
    assert isinstance(result_dict, PolicyAnswerDraft)
    assert result_dict.citation_ids == ["LEAVE-2"]


@pytest.mark.parametrize(
    "bad_text",
    [
        json.dumps({"route": "not_a_route", "suspected_injection": False, "reason": "x"}),
        json.dumps({"route": "policy", "suspected_injection": "maybe", "reason": "x"}),
        "this is not json at all",
        "",
        None,
    ],
)
async def test_chat_invalid_or_missing_structured_output_is_bad_output(bad_text: Any) -> None:
    api = _FakeGenerateAPI(SimpleNamespace(parsed=None, text=bad_text))
    chat = GoogleChatModel(_client(generate=api), model="gemini-3.5-flash-lite")
    with pytest.raises(ProviderError) as excinfo:
        await chat.generate(system="s", user="u", output_model=RouteDecision)
    assert excinfo.value.code == "provider_bad_output"
    assert SECRET_MARKER not in str(excinfo.value)


async def test_chat_vendor_errors_are_contained_and_logged_without_text(caplog) -> None:
    api = _FakeGenerateAPI(error=RuntimeError(f"upstream 503 with {SECRET_MARKER}"))
    chat = GoogleChatModel(_client(generate=api), model="gemini-3.5-flash-lite")
    with caplog.at_level(logging.WARNING, logger="helpdesk.providers.google"):
        with pytest.raises(ProviderError) as excinfo:
            await chat.generate(system="s", user="u", output_model=RouteDecision)
    assert excinfo.value.code == "provider_unavailable"
    assert SECRET_MARKER not in str(excinfo.value)
    assert "upstream" not in str(excinfo.value)
    # The safe diagnostic line carries only the exception type/status.
    assert "gemini chat call failed: RuntimeError" in caplog.text
    assert SECRET_MARKER not in caplog.text


# ----------------------------------------------------------------- embeddings


async def test_embeddings_use_task_type_dimensions_and_normalise() -> None:
    api = _FakeEmbedAPI([_embed_response([3.0, 4.0], [0.0, 5.0])])
    embedder = GoogleEmbeddingProvider(
        _client(embed=api),
        model="gemini-embedding-001",
        dimensions=2,
        task_type="RETRIEVAL_QUERY",
    )
    vectors = await embedder.embed(["annual leave", "password reset"])

    assert len(vectors) == 2
    assert vectors[0] == pytest.approx([0.6, 0.8])
    assert vectors[1] == pytest.approx([0.0, 1.0])
    for vector in vectors:
        assert sum(v * v for v in vector) == pytest.approx(1.0)

    call = api.calls[0]
    assert call["model"] == "gemini-embedding-001"
    assert call["contents"] == ["annual leave", "password reset"]
    config = call["config"]
    assert isinstance(config, types.EmbedContentConfig)
    assert config.task_type == "RETRIEVAL_QUERY"
    assert config.output_dimensionality == 2


async def test_embeddings_empty_input_makes_no_call() -> None:
    api = _FakeEmbedAPI()
    embedder = GoogleEmbeddingProvider(_client(embed=api), model="gemini-embedding-001")
    assert await embedder.embed([]) == []
    assert api.calls == []


async def test_embeddings_are_batched_in_order() -> None:
    api = _FakeEmbedAPI(
        [
            _embed_response([1.0, 0.0], [0.0, 1.0]),
            _embed_response([3.0, 4.0]),
        ]
    )
    embedder = GoogleEmbeddingProvider(
        _client(embed=api),
        model="gemini-embedding-001",
        dimensions=2,
        task_type="RETRIEVAL_DOCUMENT",
        batch_size=2,
    )
    vectors = await embedder.embed(["a", "b", "c"])
    assert len(vectors) == 3
    assert vectors[2] == pytest.approx([0.6, 0.8])
    assert [len(call["contents"]) for call in api.calls] == [2, 1]
    assert all(call["config"].task_type == "RETRIEVAL_DOCUMENT" for call in api.calls)


@pytest.mark.parametrize(
    "response",
    [
        _embed_response([1.0, 0.0]),  # wrong count: 1 vector for 2 inputs
        _embed_response([1.0, 0.0], [0.0, 1.0, 0.0]),  # wrong dimensionality
        _embed_response([0.0, 0.0], [0.0, 1.0]),  # zero vector cannot be normalised
        _embed_response([float("nan"), 1.0], [0.0, 1.0]),  # non-finite component
    ],
)
async def test_embeddings_bad_shape_is_bad_output(response: Any) -> None:
    api = _FakeEmbedAPI([response])
    embedder = GoogleEmbeddingProvider(
        _client(embed=api), model="gemini-embedding-001", dimensions=2
    )
    with pytest.raises(ProviderError) as excinfo:
        await embedder.embed(["a", "b"])
    assert excinfo.value.code == "provider_bad_output"


async def test_embeddings_vendor_errors_do_not_leak() -> None:
    api = _FakeEmbedAPI(error=RuntimeError(f"quota exceeded for {SECRET_MARKER}"))
    embedder = GoogleEmbeddingProvider(_client(embed=api), model="gemini-embedding-001")
    with pytest.raises(ProviderError) as excinfo:
        await embedder.embed(["a"])
    assert excinfo.value.code == "provider_unavailable"
    assert SECRET_MARKER not in str(excinfo.value)


# ------------------------------------------------------------------------ STT


@pytest.mark.parametrize(
    "content_type,expected_mime",
    [
        ("audio/webm", "audio/webm"),
        ("audio/ogg", "audio/ogg"),
        ("audio/wav", "audio/wav"),
        ("audio/x-wav", "audio/wav"),
        ("audio/mpeg", "audio/mpeg"),
        ("audio/mp4", "audio/m4a"),
        ("audio/m4a", "audio/m4a"),
        ("audio/flac", "audio/flac"),
    ],
)
async def test_stt_sends_inline_audio_in_verbatim_mode(
    content_type: str, expected_mime: str
) -> None:
    interactions = _FakeInteractions(SimpleNamespace(output_text="  how many annual leave days  \n"))
    stt = GoogleSTTProvider(_client(interactions=interactions), model="gemini-transcribe-1")
    audio = b"fake-audio-bytes"
    text = await stt.transcribe(audio, filename="clip.bin", content_type=content_type)

    assert text == "how many annual leave days"
    assert len(interactions.calls) == 1
    call = interactions.calls[0]
    assert call["model"] == "gemini-transcribe-1"
    assert call["input"] == [
        {
            "type": "audio",
            "data": base64.b64encode(audio).decode("ascii"),
            "mime_type": expected_mime,
        }
    ]
    assert call["generation_config"] == {"transcription_config": {"mode": {"type": "verbatim"}}}


async def test_stt_errors_do_not_leak() -> None:
    interactions = _FakeInteractions(error=RuntimeError(f"bad audio {SECRET_MARKER}"))
    stt = GoogleSTTProvider(_client(interactions=interactions), model="gemini-transcribe-1")
    with pytest.raises(STTError) as excinfo:
        await stt.transcribe(b"x", filename="clip.wav", content_type="audio/wav")
    assert excinfo.value.code == "stt_failed"
    assert SECRET_MARKER not in str(excinfo.value)


# ------------------------------------------------------------------------ TTS


async def test_tts_posts_exact_text_and_decodes_wav() -> None:
    wav = _wav_bytes()
    encoded = base64.b64encode(wav).decode("ascii")
    interactions = _FakeInteractions(
        SimpleNamespace(
            status="completed",
            output_audio=SimpleNamespace(data=encoded, mime_type="audio/wav"),
        )
    )
    tts = GoogleTTS(
        _client(interactions=interactions),
        model="gemini-3.8-flash-tts",
        voice="Kore",
    )
    text = "Full-time employees receive 20 days of annual leave."
    audio = await tts.synthesize(text)

    assert audio.mime_type == "audio/wav"
    assert audio.data == wav
    assert len(interactions.calls) == 1
    call = interactions.calls[0]
    assert call["model"] == "gemini-3.8-flash-tts"
    assert call["response_format"] == {"type": "audio"}
    assert call["generation_config"] == {"speech_config": [{"voice": "Kore"}]}
    assert call["input"] == [
        {"type": "user_input", "content": [{"type": "text", "text": text}]}
    ]
    # The final checked answer is the only text sent to TTS - no hidden system prompt.
    assert set(call) == {"model", "input", "response_format", "generation_config"}


async def test_tts_accepts_raw_bytes_audio_and_default_mime() -> None:
    wav = _wav_bytes()
    interactions = _FakeInteractions(
        SimpleNamespace(status="completed", output_audio=SimpleNamespace(data=wav))
    )
    tts = GoogleTTS(_client(interactions=interactions), model="gemini-3.8-flash-tts", voice="Kore")
    audio = await tts.synthesize("hello")
    assert audio.data == wav
    assert audio.mime_type == "audio/wav"


@pytest.mark.parametrize(
    "interaction",
    [
        SimpleNamespace(status="failed", output_audio=SimpleNamespace(data="UklGRg==")),
        SimpleNamespace(status="completed", output_audio=None),
        SimpleNamespace(status="completed", output_audio=SimpleNamespace(data="")),
        SimpleNamespace(status="completed", output_audio=SimpleNamespace(data="not base64 !!")),
        SimpleNamespace(
            status="completed",
            output_audio=SimpleNamespace(data=base64.b64encode(b"OggS-not-a-wav").decode("ascii")),
        ),
        SimpleNamespace(
            status="completed",
            output_audio=SimpleNamespace(data=base64.b64encode(b"RIFF").decode("ascii")),
        ),
    ],
)
async def test_tts_bad_or_incomplete_audio_is_contained(interaction: Any) -> None:
    tts = GoogleTTS(
        _client(interactions=_FakeInteractions(interaction)),
        model="gemini-3.8-flash-tts",
        voice="Kore",
    )
    with pytest.raises(TTSError) as excinfo:
        await tts.synthesize("hello")
    assert excinfo.value.code == "tts_failed"


async def test_tts_timeout_and_vendor_error_do_not_leak() -> None:
    tts_timeout = GoogleTTS(
        _client(interactions=_FakeInteractions(error=asyncio.TimeoutError())),
        model="gemini-3.8-flash-tts",
        voice="Kore",
        timeout_seconds=0.01,
    )
    with pytest.raises(TTSError) as excinfo:
        await tts_timeout.synthesize("hello")
    assert excinfo.value.code == "tts_timeout"

    tts_error = GoogleTTS(
        _client(interactions=_FakeInteractions(error=RuntimeError(f"boom {SECRET_MARKER}"))),
        model="gemini-3.8-flash-tts",
        voice="Kore",
    )
    with pytest.raises(TTSError) as excinfo2:
        await tts_error.synthesize("hello")
    assert excinfo2.value.code == "tts_failed"
    assert SECRET_MARKER not in str(excinfo2.value)


# ---------------------------------------------------------- client / wiring


async def test_create_google_client_pins_v1beta_timeout_and_bounded_retries() -> None:
    settings = Settings(
        _env_file=None,
        provider="google",
        gemini_api_key="fake-key-not-real",
        gemini_timeout_seconds=12.5,
        provider_max_retries=2,
    )
    client = create_google_client(settings)
    options = client._api_client._http_options
    assert options.api_version == "v1beta"  # TTS is 404 on the SDK default v1
    assert options.timeout == 12500
    assert options.retry_options is not None
    assert options.retry_options.attempts == 3
    assert set(options.retry_options.http_status_codes or []) == {429, 500, 502, 503, 504}
    await close_client(client)
    assert type(client).__name__ == "Client"


def test_build_google_providers_wires_models_and_task_types(monkeypatch) -> None:
    fake_client = SimpleNamespace(aio=SimpleNamespace())
    monkeypatch.setattr(
        "app.providers.google_provider.create_google_client", lambda settings: fake_client
    )
    settings = Settings(_env_file=None, provider="google", gemini_api_key="fake-key-not-real")
    providers = build_google_providers(settings)

    assert providers["client"] is fake_client
    assert isinstance(providers["chat"], GoogleChatModel)
    assert isinstance(providers["embedder"], GoogleEmbeddingProvider)
    assert isinstance(providers["query_embedder"], GoogleEmbeddingProvider)
    assert isinstance(providers["stt"], GoogleSTTProvider)
    assert isinstance(providers["tts"], GoogleTTS)
    assert providers["tts_model"] == "gemini-3.8-flash-tts"
    assert providers["embedder"]._task_type == "RETRIEVAL_DOCUMENT"
    assert providers["query_embedder"]._task_type == "RETRIEVAL_QUERY"
    assert providers["embedder"]._dimensions == 1536
    assert providers["chat"]._model == "gemini-3.5-flash-lite"
    assert providers["tts"]._voice == "Kore"


def test_build_services_dispatches_to_google_only_when_selected(monkeypatch, tmp_path) -> None:
    calls: list[str] = []

    def fake_google(settings):
        calls.append("google")
        return {
            "chat": object(),
            "embedder": object(),
            "query_embedder": object(),
            "stt": object(),
            "tts": object(),
            "tts_model": "gemini-3.8-flash-tts",
        }

    def fake_openai(settings):
        calls.append("openai")
        return {}

    monkeypatch.setattr("app.bootstrap.build_google_providers", fake_google)
    monkeypatch.setattr("app.bootstrap.build_openai_providers", fake_openai)
    base = dict(
        _env_file=None,
        provider="google",
        gemini_api_key="fake-key-not-real",
        chroma_dir=tmp_path / "chroma",
        policy_dir=PROJECT_ROOT / "policies",
        mcp_database_url="postgresql://x:y@127.0.0.1:1/helpdesk",
    )
    services = build_services(Settings(**base))
    assert calls == ["google"]
    assert services.provider_configured is True
    assert services.tts_model == "gemini-3.8-flash-tts"

    # A Google setup failure falls back to an unconfigured service set safely.
    def broken_google(settings):
        calls.append("google-broken")
        raise RuntimeError("no client")

    monkeypatch.setattr("app.bootstrap.build_google_providers", broken_google)
    services_broken = build_services(Settings(**base))
    assert calls[-1] == "google-broken"
    assert services_broken.provider_configured is False
    assert services_broken.stt is None
    assert services_broken.tts is None


# ------------------------------------------------------- API/provider labels


def _client_for(app) -> Any:
    import httpx

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000")


async def test_health_and_session_report_the_active_google_provider(make_app) -> None:
    app = make_app(
        provider="google",
        gemini_api_key="fake-key-not-real",
        openai_api_key="",
        stt=FakeSTT(),
        tts=FakeTTS(),
        tts_model="gemini-3.8-flash-tts",
    )
    async with _client_for(app) as client:
        health = (await client.get("/api/health")).json()
        session = (await client.get("/api/session")).json()

    assert health["provider"] == "google"
    assert health["required_key"] == "GEMINI_API_KEY"
    assert health["provider_configured"] is True
    assert health["chat_model"] == "gemini-3.5-flash-lite"
    assert health["embedding_model"] == "gemini-embedding-001"
    assert health["stt_model"] == "gemini-transcribe-1"
    assert health["tts_api"] == "interactions"
    assert health["tts_model"] == "gemini-3.8-flash-tts"
    assert session["provider"] == "google"
    assert session["required_key"] == "GEMINI_API_KEY"


async def test_unconfigured_google_app_names_the_right_key(make_app) -> None:
    app = make_app(
        provider="google",
        gemini_api_key="",
        openai_api_key="",
        provider_configured=False,
        chat=None,
        stt=None,
        tts=None,
    )
    async with _client_for(app) as client:
        health = (await client.get("/api/health")).json()
        chat = await client.post(
            "/api/chat",
            json={"message": "How many days of annual leave do full-time employees get?"},
        )
        voice = await client.post(
            "/api/voice",
            files={"audio": ("clip.wav", _wav_bytes(), "audio/wav")},
        )

    assert health["provider"] == "google"
    assert health["provider_configured"] is False
    assert health["required_key"] == "GEMINI_API_KEY"
    assert health["chat_model"] is None
    assert health["stt_model"] is None
    assert health["tts_api"] is None
    assert health["tts_model"] is None

    assert chat.status_code == 200
    chat_body = chat.json()
    assert chat_body["outcome"] == "provider_unavailable"
    assert "GEMINI_API_KEY" in chat_body["answer"]
    assert "OPENAI_API_KEY" not in chat_body["answer"]

    assert voice.status_code == 503
    voice_body = voice.json()
    assert voice_body["error"]["code"] == "provider_not_configured"
    assert "GEMINI_API_KEY" in voice_body["error"]["message"]
    assert "OPENAI_API_KEY" not in voice_body["error"]["message"]
