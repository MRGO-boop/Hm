"""Smoke-test the REAL provider configuration (chat, embeddings, STT, TTS).

Works for either provider selected by ``PROVIDER`` in ``.env`` (``google`` or
``openai``). This script never falls back to fakes. It exits 2 when the
selected provider's API key is missing, and exits 1 if any live call fails. It
prints model names, audio MIME/size and transcript length only — never the API
key, prompt text, transcript text or raw provider error text.

    python -m scripts.smoke_provider
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings, get_settings  # noqa: E402
from app.prompts import ROUTER_SYSTEM, build_router_user  # noqa: E402
from app.providers.base import ProviderError, SynthesizedAudio, close_client  # noqa: E402
from app.providers.google_provider import build_google_providers  # noqa: E402
from app.providers.openai_provider import build_openai_providers  # noqa: E402
from app.schemas import RouteDecision  # noqa: E402

_TTS_SAMPLE = "Annual leave is twenty days per calendar year."


def _safe_error(exc: BaseException) -> str:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if isinstance(exc, ProviderError):
        return f"{type(exc).__name__}({exc.code})"
    if isinstance(exc, TimeoutError):
        return "TimeoutError"
    return f"{type(exc).__name__}" + (f" status={status}" if status is not None else "")


async def run(settings: Settings) -> int:
    if not settings.provider_configured:
        print(
            f"FAIL: {settings.provider_key_name} is not set. This smoke test only "
            f"exercises the real provider (PROVIDER={settings.provider}); add your key "
            "to .env and run again.",
            file=sys.stderr,
        )
        return 2

    if settings.provider == "google":
        providers: dict[str, Any] = build_google_providers(settings)
    else:
        providers = build_openai_providers(settings)
    client = providers["client"]
    chat = providers["chat"]
    embedder = providers["embedder"]
    stt = providers["stt"]
    tts = providers["tts"]
    tts_model = providers["tts_model"]

    failures = 0

    async def check(name: str, call: Callable[[], Awaitable[str]]) -> None:
        nonlocal failures
        try:
            detail = await call()
            print(f"PASS: {name} ({detail})")
        except Exception as exc:  # noqa: BLE001 - summary only
            failures += 1
            print(f"FAIL: {name} -> {_safe_error(exc)}")

    async def check_chat() -> str:
        result = await chat.generate(
            system=ROUTER_SYSTEM,
            user=build_router_user("How many annual leave days do full-time employees get?"),
            output_model=RouteDecision,
            max_output_tokens=200,
        )
        if result.route != "policy":
            raise AssertionError(f"expected route=policy, got {result.route}")
        return f"provider={settings.provider} model={settings.active_chat_model} route={result.route}"

    async def check_embeddings() -> str:
        vectors = await embedder.embed(["annual leave allowance", "password reset"])
        if len(vectors) != 2 or not vectors[0] or len(vectors[0]) != len(vectors[1]):
            raise AssertionError("unexpected embedding shape")
        return f"model={settings.active_embedding_model} dims={len(vectors[0])}"

    synth: dict[str, SynthesizedAudio] = {}

    async def check_tts() -> str:
        audio = await tts.synthesize(_TTS_SAMPLE)
        if not audio.data:
            raise AssertionError("empty audio")
        synth["audio"] = audio
        return (
            f"api={settings.active_tts_api} model={tts_model} "
            f"mime={audio.mime_type} bytes={len(audio.data)}"
        )

    async def check_stt() -> str:
        if "audio" not in synth:
            raise AssertionError("TTS did not produce audio to transcribe")
        audio = synth["audio"]
        extension = {
            "audio/wav": "wav",
            "audio/mpeg": "mp3",
            "audio/mp3": "mp3",
            "audio/mp4": "m4a",
            "audio/ogg": "ogg",
            "audio/webm": "webm",
        }.get(audio.mime_type, "wav")
        text = await stt.transcribe(
            audio.data,
            filename=f"smoke.{extension}",
            content_type=audio.mime_type,
        )
        if not text.strip():
            raise AssertionError("empty transcript")
        return f"model={settings.active_stt_model} transcript_chars={len(text)}"

    await check("chat structured output", check_chat)
    await check("embeddings", check_embeddings)
    await check("text-to-speech", check_tts)
    await check("speech-to-text (round-trip of the TTS audio)", check_stt)

    await close_client(client)

    if failures:
        print(f"Provider smoke: {failures} check(s) failed", file=sys.stderr)
        return 1
    print("Provider smoke: PASS")
    return 0


def main() -> int:
    return asyncio.run(run(get_settings()))


if __name__ == "__main__":
    raise SystemExit(main())
