"""Adapter tests for the OpenAI plumbing using in-process HTTP and event fakes.

No network calls or credentials: the OpenAI SDK client is pointed at an
``httpx2.MockTransport`` and the Realtime TTS connection is replaced with a
fake async event stream. These tests pin down request shapes, response parsing,
error containment (vendor error text never leaks) and the fact that the TTS
request carries exactly the text it is given.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import wave
from types import SimpleNamespace
from typing import Any, Callable

import httpx2
import pytest
from openai import AsyncOpenAI

from app.config import Settings
from app.providers.base import ProviderError, STTError, TTSError
from app.providers.openai_provider import (
    OpenAIChatModel,
    OpenAIEmbeddingProvider,
    OpenAIRealtimeTTS,
    OpenAISpeechTTS,
    OpenAISTTProvider,
    build_openai_providers,
    pcm16_to_wav,
)
from app.schemas import PolicyAnswerDraft, RouteDecision

SECRET_MARKER = "sk-proj-LEAKCANARY1234567890"


def _client(handler: Callable[[httpx2.Request], httpx2.Response]) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="test-key-not-real",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )


def _response_payload(text: str) -> dict[str, Any]:
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-6-luna",
        "output": [
            {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


# ----------------------------------------------------------------- chat model


async def test_chat_uses_responses_api_with_strict_schema_and_parses_output() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx2.Response(
            200,
            json=_response_payload(
                json.dumps({"route": "policy", "suspected_injection": False, "reason": "leave question"})
            ),
            request=request,
        )

    client = _client(handler)
    chat = OpenAIChatModel(client, model="gpt-6-luna", reasoning_effort="low")
    result = await chat.generate(
        system="route this",
        user="<user_message>{}</user_message>",
        output_model=RouteDecision,
        max_output_tokens=120,
    )
    await client.close()

    assert result == RouteDecision(route="policy", suspected_injection=False, reason="leave question")
    assert captured["path"].endswith("/responses")
    body = captured["body"]
    assert body["model"] == "gpt-6-luna"
    assert body["instructions"] == "route this"
    assert body["input"] == "<user_message>{}</user_message>"
    assert body["max_output_tokens"] == 120
    assert body["reasoning"] == {"effort": "low"}
    text_format = body["text"]["format"]
    assert text_format["type"] == "json_schema"
    assert text_format["name"] == "RouteDecision"
    assert text_format["strict"] is True
    schema = text_format["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"route", "suspected_injection", "reason"}
    # Strict structured outputs reject string length constraints, so none may
    # be sent in the schema.
    assert "maxLength" not in json.dumps(schema)


async def test_chat_parses_draft_model_and_handles_parsed_instance() -> None:
    draft = {
        "answerable": True,
        "answer": "20 days of annual leave.",
        "citation_ids": ["LEAVE-2"],
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_response_payload(json.dumps(draft)), request=request)

    client = _client(handler)
    chat = OpenAIChatModel(client, model="gpt-6-luna")
    result = await chat.generate(
        system="answer", user="question", output_model=PolicyAnswerDraft
    )
    await client.close()
    assert isinstance(result, PolicyAnswerDraft)
    assert result.answerable is True
    assert result.citation_ids == ["LEAVE-2"]


@pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
async def test_chat_api_errors_become_safe_provider_errors(status: int) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status,
            json={"error": {"message": f"upstream failure with {SECRET_MARKER}", "type": "server_error"}},
            request=request,
        )

    client = _client(handler)
    chat = OpenAIChatModel(client, model="gpt-6-luna")
    with pytest.raises(ProviderError) as excinfo:
        await chat.generate(system="s", user="u", output_model=RouteDecision)
    await client.close()
    # APIStatusError and RateLimitError both map to provider_unavailable.
    assert excinfo.value.code in {"provider_unavailable", "provider_error"}
    assert SECRET_MARKER not in str(excinfo.value)
    assert "upstream failure" not in str(excinfo.value)


async def test_chat_missing_parsed_output_is_bad_output() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        payload = _response_payload("{}")
        payload["output"] = []
        payload["status"] = "incomplete"
        return httpx2.Response(200, json=payload, request=request)

    client = _client(handler)
    chat = OpenAIChatModel(client, model="gpt-6-luna")
    with pytest.raises(ProviderError) as excinfo:
        await chat.generate(system="s", user="u", output_model=RouteDecision)
    await client.close()
    assert excinfo.value.code == "provider_bad_output"


@pytest.mark.parametrize(
    "bad_text",
    [
        json.dumps({"route": "not_a_route", "suspected_injection": False, "reason": "x"}),
        json.dumps({"route": "policy", "suspected_injection": "maybe", "reason": "x"}),
        "this is not json at all",
    ],
)
async def test_chat_invalid_structured_output_is_bad_output(bad_text: str) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_response_payload(bad_text), request=request)

    client = _client(handler)
    chat = OpenAIChatModel(client, model="gpt-6-luna")
    with pytest.raises(ProviderError) as excinfo:
        await chat.generate(system="s", user="u", output_model=RouteDecision)
    await client.close()
    assert excinfo.value.code == "provider_bad_output"
    assert SECRET_MARKER not in str(excinfo.value)


# ---------------------------------------------------------------- embeddings


async def test_embeddings_send_model_input_and_decode_vectors() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        captured.append(body)
        assert request.url.path.endswith("/embeddings")
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "model": body["model"],
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [3.0, 4.0]},
                    {"object": "embedding", "index": 0, "embedding": [1.0, 2.0]},
                ],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
            request=request,
        )

    client = _client(handler)
    embedder = OpenAIEmbeddingProvider(client, model="text-embedding-3-small", batch_size=8)
    vectors = await embedder.embed(["first", "second"])
    await client.close()

    # Items are ordered by their `index` field, not by arrival order.
    assert vectors == [[1.0, 2.0], [3.0, 4.0]]
    assert len(captured) == 1
    assert captured[0]["model"] == "text-embedding-3-small"
    assert captured[0]["input"] == ["first", "second"]


async def test_embeddings_batch_requests_are_chunked_in_order() -> None:
    inputs: list[list[str]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        inputs.append(body["input"])
        data = []
        for index, text in enumerate(body["input"]):
            value = float(len(text))
            data.append(
                {
                    "object": "embedding",
                    "index": index,
                    "embedding": [value, value + 0.5],
                }
            )
        return httpx2.Response(
            200,
            json={"object": "list", "model": body["model"], "data": data, "usage": {"prompt_tokens": 5, "total_tokens": 5}},
            request=request,
        )

    client = _client(handler)
    embedder = OpenAIEmbeddingProvider(client, model="text-embedding-3-small", batch_size=2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    vectors = await embedder.embed(texts)
    await client.close()

    assert inputs == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert vectors == [[1.0, 1.5], [2.0, 2.5], [3.0, 3.5], [4.0, 4.5], [5.0, 5.5]]
    assert await embedder.embed([]) == []


async def test_embedding_errors_are_safe_and_count_mismatch_is_bad_output() -> None:
    def failing(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            500,
            json={"error": {"message": f"failed with {SECRET_MARKER}"}},
            request=request,
        )

    client = _client(failing)
    embedder = OpenAIEmbeddingProvider(client, model="text-embedding-3-small")
    with pytest.raises(ProviderError) as excinfo:
        await embedder.embed(["hello"])
    await client.close()
    assert excinfo.value.code == "provider_unavailable"
    assert SECRET_MARKER not in str(excinfo.value)

    def short(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
            request=request,
        )

    client = _client(short)
    embedder = OpenAIEmbeddingProvider(client, model="text-embedding-3-small", batch_size=8)
    with pytest.raises(ProviderError) as excinfo:
        await embedder.embed(["one", "two"])
    await client.close()
    assert excinfo.value.code == "provider_bad_output"


# ------------------------------------------------------------------------ STT


async def test_stt_uploads_audio_as_multipart_and_trims_text() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["path"] = request.url.path
        captured["content_type"] = request.headers.get("content-type", "")
        captured["body"] = request.content
        return httpx2.Response(200, json={"text": "  how much leave do I have  "}, request=request)

    client = _client(handler)
    stt = OpenAISTTProvider(client, model="gpt-transcribe")
    audio = b"RIFF\x00\x00\x00\x00WAVEfake-audio-bytes"
    text = await stt.transcribe(audio, filename="recording.wav", content_type="audio/wav")
    await client.close()

    assert text == "how much leave do I have"
    assert captured["path"].endswith("/audio/transcriptions")
    assert captured["content_type"].startswith("multipart/form-data; boundary=")
    body = captured["body"]
    for needle in (b'name="model"', b"gpt-transcribe", b'name="file"', b"recording.wav", b"audio/wav"):
        assert needle in body
    assert audio in body


async def test_stt_errors_become_safe_stt_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            500,
            json={"error": {"message": f"transcription failed: {SECRET_MARKER}"}},
            request=request,
        )

    client = _client(handler)
    stt = OpenAISTTProvider(client, model="gpt-transcribe")
    with pytest.raises(STTError) as excinfo:
        await stt.transcribe(b"audio", filename="recording.wav", content_type="audio/wav")
    await client.close()
    assert excinfo.value.code == "stt_failed"
    assert SECRET_MARKER not in str(excinfo.value)


# ---------------------------------------------------------------- speech TTS


async def test_speech_tts_sends_final_text_and_returns_mp3() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx2.Response(
            200,
            content=b"ID3fake-mp3-payload",
            headers={"content-type": "audio/mpeg"},
            request=request,
        )

    client = _client(handler)
    tts = OpenAISpeechTTS(client, model="gpt-4o-mini-tts", voice="marin")
    final_answer = "Employees get 20 days. Contact [REDACTED_EMAIL]."
    audio = await tts.synthesize(final_answer)
    await client.close()

    assert captured["path"].endswith("/audio/speech")
    assert captured["body"]["model"] == "gpt-4o-mini-tts"
    assert captured["body"]["voice"] == "marin"
    assert captured["body"]["input"] == final_answer
    assert captured["body"]["response_format"] == "mp3"
    assert "instructions" in captured["body"]  # gpt-* speech models accept style instructions
    assert audio.mime_type == "audio/mpeg"
    assert audio.data == b"ID3fake-mp3-payload"


async def test_speech_tts_errors_and_empty_audio_are_safe() -> None:
    def failing(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            500,
            json={"error": {"message": f"synthesis failed {SECRET_MARKER}"}},
            request=request,
        )

    client = _client(failing)
    tts = OpenAISpeechTTS(client, model="gpt-4o-mini-tts", voice="marin")
    with pytest.raises(TTSError) as excinfo:
        await tts.synthesize("hello")
    await client.close()
    assert excinfo.value.code == "tts_failed"
    assert SECRET_MARKER not in str(excinfo.value)

    def empty(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b"", headers={"content-type": "audio/mpeg"}, request=request)

    client = _client(empty)
    tts = OpenAISpeechTTS(client, model="gpt-4o-mini-tts", voice="marin")
    with pytest.raises(TTSError) as excinfo:
        await tts.synthesize("hello")
    await client.close()
    assert excinfo.value.code == "tts_failed"


# -------------------------------------------------------------- realtime TTS


class _FakeConnection:
    def __init__(self, events: list[Any], *, create_delay: float = 0.0) -> None:
        self.events = list(events)
        self.create_delay = create_delay
        self.created_requests: list[dict[str, Any]] = []
        self.response = self  # connection.response.create(response=...)

    async def create(self, *, response: dict[str, Any] | None = None, **kwargs: Any) -> None:
        payload = response if response is not None else kwargs.get("response")
        self.created_requests.append(payload)
        if self.create_delay:
            await asyncio.sleep(self.create_delay)

    def __aiter__(self) -> "_FakeConnection":
        return self

    async def __anext__(self) -> Any:
        if not self.events:
            raise StopAsyncIteration
        item = self.events.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class _FakeRealtimeConnect:
    """Callable returning an async context manager, mirroring ``client.realtime.connect``."""

    def __init__(self, events: list[Any], *, create_delay: float = 0.0, enter_error: Exception | None = None) -> None:
        self.events = events
        self.create_delay = create_delay
        self.enter_error = enter_error
        self.models: list[str] = []
        self.connection: _FakeConnection | None = None

    def __call__(self, *, model: str) -> "_FakeRealtimeConnect":
        self.models.append(model)
        self.connection = _FakeConnection(self.events, create_delay=self.create_delay)
        return self

    async def __aenter__(self) -> _FakeConnection:
        if self.enter_error is not None:
            raise self.enter_error
        assert self.connection is not None
        return self.connection

    async def __aexit__(self, *exc: Any) -> bool:
        return False


def _delta_event(pcm: bytes) -> Any:
    return SimpleNamespace(type="response.output_audio.delta", delta=base64.b64encode(pcm).decode("ascii"))


def _done_event(status: str = "completed") -> Any:
    return SimpleNamespace(type="response.done", response=SimpleNamespace(status=status))


FINAL_CHECKED_ANSWER = (
    "Here are the policies. Contact [REDACTED_EMAIL] or [REDACTED_PHONE]. "
    "Remaining days are taken from the HR system record."
)


async def test_realtime_tts_sends_exact_text_once_and_wraps_pcm_as_wav() -> None:
    pcm = b"\x01\x00\x02\x00\x03\x00\x04\x00"
    connect = _FakeRealtimeConnect(
        [_delta_event(pcm[:4]), _delta_event(pcm[4:]), _done_event("completed")]
    )
    tts = OpenAIRealtimeTTS(
        client=object(), model="gpt-realtime-2.1-mini", voice="marin", timeout_seconds=2, connect=connect
    )
    audio = await tts.synthesize(FINAL_CHECKED_ANSWER)

    assert connect.models == ["gpt-realtime-2.1-mini"]
    assert connect.connection is not None
    assert len(connect.connection.created_requests) == 1
    request = connect.connection.created_requests[0]
    assert request["conversation"] == "none"
    assert request["output_modalities"] == ["audio"]
    assert request["audio"]["output"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert request["audio"]["output"]["voice"] == "marin"
    assert request["instructions"]
    assert len(request["input"]) == 1
    assert request["input"][0]["role"] == "user"
    content = request["input"][0]["content"]
    assert content == [{"type": "input_text", "text": FINAL_CHECKED_ANSWER}]
    # The text is sent verbatim and only once (no raw draft, no second turn).
    assert [c["text"] for c in content] == [FINAL_CHECKED_ANSWER]

    assert audio.mime_type == "audio/wav"
    with wave.open(io.BytesIO(audio.data), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 24000
        assert reader.getnframes() == 4
        assert reader.readframes(4) == pcm


async def test_pcm16_to_wav_pads_odd_length_and_sets_header() -> None:
    wav = pcm16_to_wav(b"\x01\x02\x03", sample_rate=16000)
    with wave.open(io.BytesIO(wav), "rb") as reader:
        assert reader.getframerate() == 16000
        assert reader.getframerate() == 16000 and reader.getnframes() == 1
        assert reader.readframes(1) == b"\x01\x02"


@pytest.mark.parametrize(
    "events",
    [
        [_done_event("completed")],  # completed but no audio
        [_done_event("failed")],
        [_delta_event(b"\x01\x00"), _done_event("incomplete")],
        [_delta_event(b"\x01\x00")],  # stream ends without response.done
        [SimpleNamespace(type="error", error=SimpleNamespace(message=f"bad {SECRET_MARKER}"))],
        [RuntimeError(f"stream broke with {SECRET_MARKER}")],
    ],
)
async def test_realtime_tts_failures_are_contained(events: list[Any]) -> None:
    connect = _FakeRealtimeConnect(events)
    tts = OpenAIRealtimeTTS(
        client=object(), model="gpt-realtime-2.1-mini", voice="marin", timeout_seconds=2, connect=connect
    )
    with pytest.raises(TTSError) as excinfo:
        await tts.synthesize(FINAL_CHECKED_ANSWER)
    assert excinfo.value.code == "tts_failed"
    assert SECRET_MARKER not in str(excinfo.value)


async def test_realtime_tts_connect_error_is_contained() -> None:
    connect = _FakeRealtimeConnect([], enter_error=RuntimeError(f"connect failed {SECRET_MARKER}"))
    tts = OpenAIRealtimeTTS(
        client=object(), model="gpt-realtime-2.1-mini", voice="marin", timeout_seconds=2, connect=connect
    )
    with pytest.raises(TTSError) as excinfo:
        await tts.synthesize(FINAL_CHECKED_ANSWER)
    assert excinfo.value.code == "tts_failed"
    assert SECRET_MARKER not in str(excinfo.value)


async def test_realtime_tts_timeout_maps_to_tts_timeout() -> None:
    connect = _FakeRealtimeConnect([_done_event("completed")], create_delay=5.0)
    tts = OpenAIRealtimeTTS(
        client=object(), model="gpt-realtime-2.1-mini", voice="marin", timeout_seconds=0.05, connect=connect
    )
    with pytest.raises(TTSError) as excinfo:
        await tts.synthesize(FINAL_CHECKED_ANSWER)
    assert excinfo.value.code == "tts_timeout"


# --------------------------------------------------------------------- wiring


async def test_build_openai_providers_wires_realtime_tts_by_default() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key-not-real",
        tts_api="realtime",
        openai_base_url="http://127.0.0.1:9/v1",
    )
    providers = build_openai_providers(settings)
    try:
        assert isinstance(providers["chat"], OpenAIChatModel)
        assert isinstance(providers["embedder"], OpenAIEmbeddingProvider)
        assert isinstance(providers["stt"], OpenAISTTProvider)
        assert isinstance(providers["tts"], OpenAIRealtimeTTS)
        assert providers["tts_model"] == settings.tts_model_realtime
    finally:
        await providers["client"].close()

    speech_settings = settings.model_copy(update={"tts_api": "speech"})
    providers = build_openai_providers(speech_settings)
    try:
        assert isinstance(providers["tts"], OpenAISpeechTTS)
        assert providers["tts_model"] == settings.tts_model_speech
    finally:
        await providers["client"].close()


async def test_create_openai_client_does_not_make_network_calls() -> None:
    from app.providers.openai_provider import create_openai_client

    settings = Settings(_env_file=None, openai_api_key="test-key-not-real")
    client = create_openai_client(settings)
    try:
        assert client.api_key == "test-key-not-real"
        assert client.max_retries == settings.provider_max_retries
    finally:
        await client.close()
