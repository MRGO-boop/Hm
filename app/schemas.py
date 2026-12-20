"""Pydantic models shared by the API, the agent and the providers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

RouteName = Literal["policy", "employee", "out_of_scope"]

Outcome = Literal[
    "answered_policy",
    "answered_employee",
    "unanswerable",
    "no_leave_record",
    "refused_out_of_scope",
    "refused_injection",
    "refused_identity",
    "refused_invalid_input",
    "tool_unavailable",
    "retrieval_unavailable",
    "answer_unverified",
    "provider_unavailable",
    "internal_error",
]


class RouteDecision(BaseModel):
    """Structured output returned by the router model."""

    # No string-length constraints here: strict JSON-schema structured outputs
    # on the Responses API reject maxLength. Length is enforced in code instead.
    route: RouteName
    suspected_injection: bool = False
    reason: str = ""


class PolicyAnswerDraft(BaseModel):
    """Structured output returned by the policy answer model."""

    answerable: bool
    answer: str = ""
    citation_ids: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    section_id: str
    section_title: str
    document_id: str
    document_title: str
    source: str
    text: str


class AudioPayload(BaseModel):
    mime_type: str
    base64_data: str


class ChatRequest(BaseModel):
    # The agent applies the product limit (max_message_chars) with a friendly
    # message; this outer bound only protects the JSON parser.
    message: str = Field(max_length=20_000)
    speak: bool = False


class ChatResponse(BaseModel):
    request_id: str
    outcome: Outcome
    route: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    redactions: dict[str, int] = Field(default_factory=dict)
    demo_employee_id: str
    audio: AudioPayload | None = None
    audio_error: str | None = None


class VoiceResponse(ChatResponse):
    transcript: str = ""


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    provider: str = "openai"
    required_key: str = "OPENAI_API_KEY"
    provider_configured: bool
    policy_chunks: int
    demo_employee_id: str
    chat_model: str | None = None
    embedding_model: str
    stt_model: str | None = None
    tts_api: str | None = None
    tts_model: str | None = None


class SessionResponse(BaseModel):
    app_name: str
    provider: str = "openai"
    required_key: str = "OPENAI_API_KEY"
    demo_employee_id: str
    examples: list[str]
    max_message_chars: int
    max_voice_seconds: int
    provider_configured: bool
    voice_enabled: bool
    disclaimer: str


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


def parse_leave_payload(data: dict[str, Any]) -> "LeaveBalancePayload":
    return LeaveBalancePayload.model_validate(data)


class LeaveTypeBalance(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    entitlement_days: float
    used_days: float
    remaining_days: float


class LeaveBalancePayload(BaseModel):
    """Shape of the JSON returned by the MCP tool ``get_leave_balance``.

    Parsed at a trust boundary, so ``found`` is strictly a boolean (the string
    "yes" must not be coerced) and non-finite numbers are rejected.
    """

    model_config = ConfigDict(extra="ignore")

    found: StrictBool
    reason: str | None = None
    employee_id: str | None = None
    as_of: str | None = None
    balances: dict[str, LeaveTypeBalance] | None = None
    hr_shared_contact: dict[str, str] | None = None
