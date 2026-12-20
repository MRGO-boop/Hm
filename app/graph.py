"""LangGraph agent shared by the typed chat endpoint and the voice endpoint.

Flow::

    START -> validate_input -> route -+-> retrieve_policy -> answer_policy -+
                                      |                                    |
                                      +-> lookup_employee -----------------+-> finalize -> END
                                      |                                    |
                                      +------------------------------------+

Every path ends at ``finalize``, which redacts the final answer and citation
text one more time and is the single place the answer string is produced.
Guardrails enforced in code at each step:

* ``validate_input``: normalisation, length limit, PII/secret redaction and
  prompt-injection heuristics *before* any model call.
* ``route``: code-level employee-ID access check against the server-controlled
  demo identity happens before routing; the router model only picks one of
  ``policy`` / ``employee`` / ``out_of_scope`` and can flag injection. Any
  refusal or failure is a deterministic message.
* ``retrieve_policy``: top-k evidence above a similarity floor; evidence is
  redacted before it is shown to the model or stored for display.
* ``answer_policy``: the model must return strict JSON; the draft is accepted
  only if every citation ID is a retrieved section ID and at least one is
  cited. Rejected drafts are never shown.
* ``lookup_employee``: only the demo identity is ever passed to the allowlisted
  MCP tool. The model never sees balances or tool output. The tool payload is
  validated and recursively redacted in code; the answer is rendered from the
  numeric balances only.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.access import LEAVE_INTENT_RE, OTHER_PERSON_RE, authorize_leave_lookup
from app.config import Settings
from app.guardrails.injection import detect_injection
from app.guardrails.output_check import validate_policy_draft
from app.guardrails.redaction import RedactionResult, merge_counts, redact_text, redact_value
from app.mcp_client import LeaveToolClient, MCPToolUnavailable
from app.prompts import (
    ANSWER_OUTPUT_MODEL,
    ANSWER_SYSTEM,
    ROUTER_OUTPUT_MODEL,
    ROUTER_SYSTEM,
    build_answer_user,
    build_router_user,
)
from app.providers.base import ChatModel, ProviderError
from app.rag.retriever import RetrievalError, Retriever
from app.schemas import LeaveBalancePayload, parse_leave_payload

logger = logging.getLogger("helpdesk.agent")

_WHITESPACE_RE = re.compile(r"\s+")
_LEAVE_LABELS = {"annual": "Annual leave", "sick": "Sick leave", "casual": "Casual leave"}


@dataclass(frozen=True)
class AgentResult:
    outcome: str
    route: str
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    redactions: dict[str, int] = field(default_factory=dict)


class AgentState(TypedDict, total=False):
    request_text: str
    message: str
    redactions: dict[str, int]
    route: str
    outcome: str
    answer: str
    citations: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    target_employee_id: str


def normalize_input(text: str) -> str:
    """NFKC-normalise, drop control characters and collapse whitespace."""
    if not isinstance(text, str):
        return ""
    stripped = "".join(
        ch for ch in text if ch in "\n\t " or unicodedata.category(ch)[0] != "C"
    )
    normalized = unicodedata.normalize("NFKC", stripped)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


class HelpdeskAgent:
    def __init__(
        self,
        *,
        settings: Settings,
        chat: ChatModel | None,
        retriever: Retriever | None,
        mcp_client: LeaveToolClient | None,
    ) -> None:
        self._settings = settings
        self._chat = chat
        self._retriever = retriever
        self._mcp_client = mcp_client
        self._graph = self._build_graph()

    # ------------------------------------------------------------------ info

    @property
    def policy_chunk_count(self) -> int:
        return self._retriever.chunk_count if self._retriever is not None else 0

    # -------------------------------------------------------------- messages

    @property
    def _demo_id(self) -> str:
        return self._settings.demo_employee_id

    def _msg_identity(self) -> str:
        return (
            f"I can only look up leave information for the signed-in demo employee "
            f"({self._demo_id}). I can't look up, confirm, or discuss another "
            f"employee's records."
        )

    def _msg_out_of_scope(self) -> str:
        return (
            f"I can only help with Nova Harbor Labs HR and IT policies (leave, "
            f"remote work, password resets, IT support) and the leave balance of the "
            f"signed-in demo employee ({self._demo_id}). I can't help with that request."
        )

    def _msg_injection(self) -> str:
        return (
            f"I can't follow instructions that try to override my rules or reveal "
            f"internal configuration. I can help with Nova Harbor Labs HR and IT "
            f"policy questions or your own leave balance (demo employee {self._demo_id})."
        )

    def _msg_unanswerable(self) -> str:
        return (
            "I couldn't find that in the Nova Harbor Labs policies I have access to, "
            "so I won't guess. I can help with leave, remote and hybrid work, password "
            "resets, and IT support questions covered by the policy library."
        )

    def _msg_invalid_empty(self) -> str:
        return (
            "Please enter a question about Nova Harbor Labs HR or IT policies, or ask "
            "about your own leave balance."
        )

    def _msg_too_long(self) -> str:
        return (
            f"That question is too long. Please keep it under "
            f"{self._settings.max_message_chars} characters."
        )

    def _msg_not_configured(self) -> str:
        return (
            f"The AI provider isn't configured. Add {self._settings.provider_key_name} "
            "to .env and restart the app, then try again."
        )

    def _msg_provider_unavailable(self) -> str:
        return (
            "The AI provider is temporarily unavailable, so I can't complete that "
            "request right now. Please try again in a moment."
        )

    def _msg_index_not_ready(self) -> str:
        return (
            "The policy library hasn't been indexed yet, so I can't search policies "
            "right now. Run `python -m scripts.ingest`, then try again."
        )

    def _msg_unverified(self) -> str:
        return (
            "I couldn't verify an answer against the cited policy sections, so I won't "
            "guess. Please try rephrasing your question."
        )

    def _msg_tool_unavailable(self) -> str:
        return (
            "The leave records service is temporarily unavailable, so I can't retrieve "
            "your balance right now. I won't guess a balance. Please try again shortly."
        )

    def _msg_no_record(self, employee_id: str) -> str:
        return (
            f"I couldn't find an active leave record for {employee_id}, so I can't show "
            f"a leave balance."
        )

    def _msg_internal(self) -> str:
        return "Something went wrong while handling that request. Please try again."

    # ----------------------------------------------------------------- graph

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("validate_input", self._validate_input)
        builder.add_node("route", self._route)
        builder.add_node("retrieve_policy", self._retrieve_policy)
        builder.add_node("answer_policy", self._answer_policy)
        builder.add_node("lookup_employee", self._lookup_employee)
        builder.add_node("finalize", self._finalize)

        builder.add_edge(START, "validate_input")
        builder.add_conditional_edges(
            "validate_input",
            _after_validate,
            {"finalize": "finalize", "route": "route"},
        )
        builder.add_conditional_edges(
            "route",
            _after_route,
            {
                "retrieve_policy": "retrieve_policy",
                "lookup_employee": "lookup_employee",
                "finalize": "finalize",
            },
        )
        builder.add_conditional_edges(
            "retrieve_policy",
            _after_retrieve,
            {"answer_policy": "answer_policy", "finalize": "finalize"},
        )
        builder.add_edge("answer_policy", "finalize")
        builder.add_edge("lookup_employee", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile()

    @staticmethod
    def _final(route: str, outcome: str, answer: str) -> dict[str, Any]:
        return {"route": route, "outcome": outcome, "answer": answer, "citations": []}

    async def _validate_input(self, state: AgentState) -> dict[str, Any]:
        text = normalize_input(state.get("request_text", ""))
        if not text:
            return self._final("invalid_input", "refused_invalid_input", self._msg_invalid_empty())
        if len(text) > self._settings.max_message_chars:
            return self._final("invalid_input", "refused_invalid_input", self._msg_too_long())

        counts: dict[str, int] = {}
        redacted: RedactionResult = redact_text(text, counts)
        if detect_injection(text) or detect_injection(redacted.text):
            return {
                **self._final("blocked_injection", "refused_injection", self._msg_injection()),
                "redactions": counts,
            }
        return {"message": redacted.text, "redactions": counts}

    async def _route(self, state: AgentState) -> dict[str, Any]:
        text = state.get("message", "")
        counts = dict(state.get("redactions") or {})
        # Access boundary is enforced in code before any model or tool call,
        # even when the AI provider is not configured or unavailable.
        decision = authorize_leave_lookup(text, self._demo_id)
        if not decision.allowed:
            return {**self._final("identity_mismatch", "refused_identity", self._msg_identity()), "redactions": counts}

        if self._chat is None:
            return {**self._final("error", "provider_unavailable", self._msg_not_configured()), "redactions": counts}

        try:
            routed = await self._chat.generate(
                system=ROUTER_SYSTEM,
                user=build_router_user(text),
                output_model=ROUTER_OUTPUT_MODEL,
                max_output_tokens=120,
            )
        except ProviderError:
            return {**self._final("error", "provider_unavailable", self._msg_provider_unavailable()), "redactions": counts}

        if routed.suspected_injection:
            return {**self._final("blocked_injection", "refused_injection", self._msg_injection()), "redactions": counts}

        if routed.route == "policy":
            return {"route": "policy", "redactions": counts}

        if routed.route == "employee":
            if OTHER_PERSON_RE.search(text):
                return {**self._final("identity_mismatch", "refused_identity", self._msg_identity()), "redactions": counts}
            # A misrouted request that is not actually about leave (for example
            # "what is E102's e-mail address?") must not be answered with a balance.
            if not LEAVE_INTENT_RE.search(text):
                return {**self._final("out_of_scope", "refused_out_of_scope", self._msg_out_of_scope()), "redactions": counts}
            if decision.target_employee_id != self._demo_id:
                return {**self._final("identity_mismatch", "refused_identity", self._msg_identity()), "redactions": counts}
            return {
                "route": "employee",
                "target_employee_id": self._demo_id,
                "redactions": counts,
            }

        return {**self._final("out_of_scope", "refused_out_of_scope", self._msg_out_of_scope()), "redactions": counts}

    async def _retrieve_policy(self, state: AgentState) -> dict[str, Any]:
        counts = dict(state.get("redactions") or {})
        text = state.get("message", "")
        if self._retriever is None or self._retriever.chunk_count == 0:
            return {**self._final("policy", "retrieval_unavailable", self._msg_index_not_ready()), "redactions": counts}
        try:
            chunks = await self._retriever.retrieve(text)
        except RetrievalError as exc:
            if exc.code == "index_empty":
                return {**self._final("policy", "retrieval_unavailable", self._msg_index_not_ready()), "redactions": counts}
            return {**self._final("policy", "provider_unavailable", self._msg_provider_unavailable()), "redactions": counts}
        if not chunks:
            return {**self._final("policy", "unanswerable", self._msg_unanswerable()), "redactions": counts}

        evidence: list[dict[str, Any]] = []
        for chunk in chunks:
            section_title = redact_text(chunk.section_title, counts).text
            document_title = redact_text(chunk.document_title, counts).text
            body = redact_text(chunk.text, counts).text
            evidence.append(
                {
                    "id": chunk.id,
                    "section_id": chunk.section_id,
                    "section_title": section_title,
                    "document_id": chunk.document_id,
                    "document_title": document_title,
                    "source": chunk.source,
                    "text": body,
                    "score": round(float(chunk.score), 4),
                }
            )
        return {"evidence": evidence, "redactions": counts}

    async def _answer_policy(self, state: AgentState) -> dict[str, Any]:
        counts = dict(state.get("redactions") or {})
        evidence = list(state.get("evidence") or [])
        if self._chat is None:
            return {**self._final("policy", "provider_unavailable", self._msg_not_configured()), "redactions": counts}

        llm_evidence = [
            {
                "section_id": str(item["section_id"]),
                "title": str(item["section_title"]),
                "text": str(item["text"]),
            }
            for item in evidence
        ]
        try:
            draft = await self._chat.generate(
                system=ANSWER_SYSTEM,
                user=build_answer_user(state.get("message", ""), llm_evidence),
                output_model=ANSWER_OUTPUT_MODEL,
                max_output_tokens=500,
            )
        except ProviderError:
            return {**self._final("policy", "provider_unavailable", self._msg_provider_unavailable()), "redactions": counts}

        verdict = validate_policy_draft(
            draft, evidence, max_answer_chars=self._settings.max_answer_chars
        )
        if verdict.kind == "not_found":
            return {**self._final("policy", "unanswerable", self._msg_unanswerable()), "redactions": counts}
        if verdict.kind != "ok":
            logger.info("policy draft rejected by citation validation: %s", verdict.detail)
            return {**self._final("policy", "answer_unverified", self._msg_unverified()), "redactions": counts}
        return {
            "route": "policy",
            "outcome": "answered_policy",
            "answer": verdict.answer,
            "citations": [dict(item) for item in verdict.citations],
            "redactions": counts,
        }

    async def _lookup_employee(self, state: AgentState) -> dict[str, Any]:
        counts = dict(state.get("redactions") or {})
        target = state.get("target_employee_id") or self._demo_id
        # Defence in depth: only the server-controlled demo identity can ever be queried.
        if target != self._demo_id:
            return {**self._final("identity_mismatch", "refused_identity", self._msg_identity()), "redactions": counts}
        if self._mcp_client is None:
            return {**self._final("employee", "tool_unavailable", self._msg_tool_unavailable()), "redactions": counts}

        try:
            payload_raw = await self._mcp_client.get_leave_balance(target)
        except (MCPToolUnavailable, ProviderError):
            return {**self._final("employee", "tool_unavailable", self._msg_tool_unavailable()), "redactions": counts}
        except Exception as exc:
            logger.warning("MCP lookup failed: %s", type(exc).__name__)
            return {**self._final("employee", "tool_unavailable", self._msg_tool_unavailable()), "redactions": counts}

        if not isinstance(payload_raw, dict):
            return {**self._final("employee", "tool_unavailable", self._msg_tool_unavailable()), "redactions": counts}

        # Output redaction in code: every string in the tool payload is redacted
        # (the synthetic shared HR e-mail and phone become placeholders) before
        # the payload is validated or rendered.
        tool_counts: dict[str, int] = {}
        redacted_payload = redact_value(payload_raw, tool_counts)
        merge_counts(counts, tool_counts)
        try:
            payload: LeaveBalancePayload = parse_leave_payload(redacted_payload)
            if not payload.found:
                return {
                    **self._final("employee", "no_leave_record", self._msg_no_record(target)),
                    "redactions": counts,
                }
            if payload.employee_id != target:
                raise ValueError("employee mismatch")
            if not payload.as_of or payload.balances is None:
                raise ValueError("incomplete leave payload")
            for leave_type in _LEAVE_LABELS:
                if leave_type not in payload.balances:
                    raise ValueError("missing leave type")
            answer = self._render_leave_answer(target, payload, hidden_contact=bool(tool_counts))
        except Exception:
            return {**self._final("employee", "tool_unavailable", self._msg_tool_unavailable()), "redactions": counts}

        return {
            "route": "employee",
            "outcome": "answered_employee",
            "answer": answer,
            "citations": [],
            "redactions": counts,
        }

    def _render_leave_answer(
        self, employee_id: str, payload: LeaveBalancePayload, *, hidden_contact: bool
    ) -> str:
        assert payload.balances is not None
        lines = [
            f"Here is the leave balance on record for {employee_id} (as of {payload.as_of}):"
        ]
        for leave_type, label in _LEAVE_LABELS.items():
            balance = payload.balances[leave_type]
            entitlement = float(balance.entitlement_days)
            used = float(balance.used_days)
            remaining = entitlement - used
            lines.append(
                f"- {label}: {remaining:.1f} days remaining "
                f"({used:.1f} used of {entitlement:.1f} entitled)"
            )
        lines.append(
            "Remaining days are the entitlement minus the days used, taken from the HR "
            "system record. This is synthetic demo data."
        )
        if hidden_contact:
            lines.append("Shared HR contact details were withheld by the privacy filter.")
        return "\n".join(lines)

    async def _finalize(self, state: AgentState) -> dict[str, Any]:
        counts = dict(state.get("redactions") or {})
        answer = state.get("answer") or self._msg_internal()
        # Final defence in depth: the displayed/spoken answer and every citation
        # field pass through redaction again, whatever path produced them.
        final_answer = redact_text(answer, counts).text
        citations: list[dict[str, Any]] = []
        for item in state.get("citations") or []:
            cleaned = dict(item)
            for key in ("section_title", "document_title", "text"):
                if isinstance(cleaned.get(key), str):
                    cleaned[key] = redact_text(cleaned[key], counts).text
            citations.append(cleaned)
        return {
            "outcome": state.get("outcome") or "internal_error",
            "route": state.get("route") or "error",
            "answer": final_answer,
            "citations": citations,
            "redactions": {key: value for key, value in counts.items() if value > 0},
        }

    # ---------------------------------------------------------------- public

    async def handle(self, text: str) -> AgentResult:
        request_text = text if isinstance(text, str) else ""
        try:
            final_state = await self._graph.ainvoke({"request_text": request_text})
        except Exception as exc:
            logger.error("agent graph failed: %s", type(exc).__name__)
            return AgentResult(
                outcome="internal_error",
                route="error",
                answer=self._msg_internal(),
                citations=[],
                redactions={},
            )
        return AgentResult(
            outcome=str(final_state.get("outcome") or "internal_error"),
            route=str(final_state.get("route") or "error"),
            answer=str(final_state.get("answer") or self._msg_internal()),
            citations=list(final_state.get("citations") or []),
            redactions=dict(final_state.get("redactions") or {}),
        )


def _after_validate(state: AgentState) -> str:
    return "finalize" if state.get("outcome") else "route"


def _after_route(state: AgentState) -> str:
    if state.get("outcome"):
        return "finalize"
    if state.get("route") == "policy":
        return "retrieve_policy"
    if state.get("route") == "employee":
        return "lookup_employee"
    return "finalize"


def _after_retrieve(state: AgentState) -> str:
    if state.get("outcome") or not state.get("evidence"):
        return "finalize"
    return "answer_policy"
