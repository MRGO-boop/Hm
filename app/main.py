"""FastAPI application: JSON chat API, voice endpoint, health/session endpoints
and the static single-screen browser UI.

The same endpoint code is used in production (``create_app()`` with real
services) and in tests (``create_app(services)`` with injected fakes).
Request logs include method, path, status, duration and request ID only — never
message text, transcripts, audio or secrets.
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.bootstrap import Services, build_services
from app.config import Settings, get_settings
from app.graph import AgentResult
from app.guardrails.redaction import redact_text
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    SessionResponse,
    VoiceResponse,
)
from app.providers.base import ProviderError, TTSProvider
from app.voice import AudioValidationError, to_audio_payload, validate_audio_upload

logger = logging.getLogger("helpdesk.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"

EXAMPLE_QUESTIONS: list[str] = [
    "How many days of annual leave do full-time employees get, and can unused days be carried over?",
    "How many days per week do hybrid employees need to be in the office?",
    "I forgot my password and can't sign in. What should I do?",
    "What is the response target for a P1 outage?",
    "How much annual leave do I have left?",
    "What's my sick leave balance?",
]

DISCLAIMER = (
    "Synthetic demo data only. Answers are limited to the indexed policies and "
    "the demo leave record. Voice replies are AI-generated."
)

_EMPTY_TRANSCRIPT_ANSWER = (
    "I didn't catch any speech. Please record again and speak clearly."
)


def _error_response(request_id: str, status_code: int, code: str, message: str) -> JSONResponse:
    response = JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )
    response.headers["X-Request-ID"] = request_id
    return response


def _result_fields(result: AgentResult, settings: Settings, request_id: str) -> dict:
    return {
        "request_id": request_id,
        "outcome": result.outcome,
        "route": result.route,
        "answer": result.answer,
        "citations": result.citations,
        "redactions": result.redactions,
        "demo_employee_id": settings.demo_employee_id,
    }


async def _attach_audio(response: ChatResponse, tts: TTSProvider | None) -> None:
    """Synthesize speech for the *final checked* answer only.

    ``response.answer`` is the post-finalize text (validated, redacted, code
    rendered where applicable). Nothing else is ever passed to TTS, and a TTS
    failure never removes the text answer.
    """
    if tts is None:
        response.audio = None
        response.audio_error = "tts_unavailable"
        return
    try:
        audio = await tts.synthesize(response.answer)
    except ProviderError as exc:
        response.audio = None
        response.audio_error = "tts_timeout" if exc.code == "tts_timeout" else "tts_unavailable"
        return
    except Exception:
        response.audio = None
        response.audio_error = "tts_unavailable"
        return
    if not audio.data:
        response.audio = None
        response.audio_error = "tts_unavailable"
        return
    response.audio = to_audio_payload(audio)
    response.audio_error = None


def _configure_logging() -> None:
    """Emit ``helpdesk.*`` INFO logs (method, path, status, duration, request ID only).

    Only called for the real app (not when tests inject fake services), so test
    log capture through the root logger keeps working. Request bodies,
    transcripts, answers and secrets are never logged anywhere.
    """
    helpdesk_logger = logging.getLogger("helpdesk")
    if helpdesk_logger.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    helpdesk_logger.addHandler(handler)
    helpdesk_logger.setLevel(logging.INFO)
    helpdesk_logger.propagate = False


def create_app(services: Services | None = None) -> FastAPI:
    settings: Settings = services.settings if services is not None else get_settings()
    if services is None:
        _configure_logging()
        services = build_services(settings)

    app = FastAPI(
        title=settings.app_name,
        description="Local, explainable HR/IT helpdesk demo (synthetic data).",
        version="1.0.0",
    )
    app.state.services = services

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Never echo the request body or validation details (they can contain
        # user text); return only a safe, generic error shape.
        request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
        return _error_response(
            request_id,
            422,
            "invalid_request",
            "The request could not be processed. Check the field types and size limits.",
        )

    @app.middleware("http")
    async def request_context(request, call_next):
        request_id = uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error(
                "unhandled error request_id=%s path=%s type=%s",
                request_id,
                request.url.path,
                type(exc).__name__,
            )
            response = _error_response(
                request_id, 500, "internal_error", "Something went wrong while handling the request."
            )
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        logger.info(
            "%s %s -> %s (%.0f ms) request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    # ------------------------------------------------------------- static UI

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    # --------------------------------------------------------------- meta API

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        agent = services.agent
        return HealthResponse(
            provider=settings.provider,
            required_key=settings.provider_key_name,
            provider_configured=services.provider_configured,
            policy_chunks=agent.policy_chunk_count,
            demo_employee_id=settings.demo_employee_id,
            chat_model=settings.active_chat_model if services.provider_configured else None,
            embedding_model=settings.active_embedding_model,
            stt_model=settings.active_stt_model if services.stt is not None else None,
            tts_api=settings.active_tts_api if services.tts is not None else None,
            tts_model=services.tts_model if services.tts is not None else None,
        )

    @app.get("/api/session", response_model=SessionResponse)
    async def session() -> SessionResponse:
        return SessionResponse(
            app_name=settings.app_name,
            provider=settings.provider,
            required_key=settings.provider_key_name,
            demo_employee_id=settings.demo_employee_id,
            examples=EXAMPLE_QUESTIONS,
            max_message_chars=settings.max_message_chars,
            max_voice_seconds=settings.max_voice_seconds,
            provider_configured=services.provider_configured,
            voice_enabled=services.stt is not None and services.tts is not None,
            disclaimer=DISCLAIMER,
        )

    # ----------------------------------------------------------------- chat

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        # Same request ID as the X-Request-ID header and access log line.
        request_id = request.state.request_id
        result = await services.agent.handle(payload.message)
        response = ChatResponse(**_result_fields(result, settings, request_id))
        if payload.speak:
            await _attach_audio(response, services.tts)
        return response

    # ---------------------------------------------------------------- voice

    @app.post(
        "/api/voice",
        response_model=VoiceResponse,
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            502: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def voice(request: Request, audio: UploadFile = File(...)) -> VoiceResponse:
        request_id = request.state.request_id
        declared_type = audio.content_type
        data = await audio.read(settings.max_audio_bytes + 1)
        await audio.close()
        try:
            validated = validate_audio_upload(
                data, declared_type, max_bytes=settings.max_audio_bytes
            )
        except AudioValidationError as exc:
            return _error_response(request_id, exc.status_code, exc.code, exc.message)
        finally:
            del data

        if services.stt is None:
            return _error_response(
                request_id,
                503,
                "provider_not_configured",
                f"Speech-to-text isn't configured. Add {settings.provider_key_name} to .env and restart the app.",
            )

        try:
            transcript = await services.stt.transcribe(
                validated.data,
                filename=f"recording.{validated.extension}",
                content_type=validated.content_type,
            )
        except ProviderError:
            return _error_response(
                request_id, 502, "stt_failed", "Speech-to-text failed. Please try recording again."
            )
        except Exception:
            return _error_response(
                request_id, 502, "stt_failed", "Speech-to-text failed. Please try recording again."
            )

        transcript_clean = (transcript or "").strip()
        if not transcript_clean:
            result = AgentResult(
                outcome="refused_invalid_input",
                route="invalid_input",
                answer=_EMPTY_TRANSCRIPT_ANSWER,
                citations=[],
                redactions={},
            )
        else:
            # Same agent, same guardrails as typed chat.
            result = await services.agent.handle(transcript_clean)

        # The transcript is echoed back for display, so redact it first: secrets
        # or PII spoken aloud are not returned in plaintext even though the agent
        # also redacts its own copy before any model call (counts are not double
        # counted here; the agent's redaction counts are the ones reported).
        display_transcript = redact_text(transcript_clean).text if transcript_clean else ""
        response = VoiceResponse(
            **_result_fields(result, settings, request_id), transcript=display_transcript
        )
        if transcript_clean:
            await _attach_audio(response, services.tts)
        return response

    return app


def __getattr__(name: str):
    """Create the default application lazily on first access.

    ``uvicorn app.main:app`` (and ``from app.main import app``) work as usual,
    while importing ``create_app`` in tests or scripts does not build the real
    services or touch the default Chroma directory as a side effect.
    """
    if name == "app":
        application = create_app()
        globals()["app"] = application
        return application
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
