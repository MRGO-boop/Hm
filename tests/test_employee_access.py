"""Employee leave lookup access boundaries and MCP result handling."""

from __future__ import annotations

import copy
import logging

import pytest

from app.access import authorize_leave_lookup, extract_employee_ids
from app.mcp_client import MCPToolUnavailable
from app.providers.base import ProviderError
from app.providers.fake import FakeChatModel
from app.schemas import RouteDecision
from tests.conftest import FakeLeaveClient, e102_payload


# ----------------------------------------------------------- ID extraction


@pytest.mark.parametrize(
    "text,expected",
    [
        ("E102", ["E102"]),
        ("e102", ["E102"]),
        ("What is e-104's balance?", ["E104"]),
        ("Check E 104 please", ["E104"]),
        ("Employee ID: 105 balance", ["E105"]),
        ("employee id is 106", ["E106"]),
        ("employee number 107", ["E107"]),
        ("employee #108", ["E108"]),
        ("employee 109", ["E109"]),
        ("Compare E102 with E104", ["E102", "E104"]),
        ("E-102 and 104", ["E102"]),
        ("Order E1020 is not an employee", []),
        ("RE102 is a product code", []),
        ("employee id is 1234", []),
        ("No identifiers here", []),
    ],
)
def test_extract_employee_ids(text: str, expected: list[str]) -> None:
    assert extract_employee_ids(text) == expected


def test_authorize_leave_lookup_rules() -> None:
    assert authorize_leave_lookup("How much leave do I have left?", "E102").allowed is True
    assert authorize_leave_lookup("How much leave do I have left?", "E102").target_employee_id == "E102"
    own = authorize_leave_lookup("Check E102's balance", "E102")
    assert own.allowed is True and own.target_employee_id == "E102"
    other = authorize_leave_lookup("Check E104's balance", "E102")
    assert other.allowed is False and other.reason == "identity_mismatch"
    assert other.target_employee_id is None
    mixed = authorize_leave_lookup("Compare E102 and E104", "E102")
    assert mixed.allowed is False


# ------------------------------------------------------- graph: boundaries


@pytest.mark.parametrize(
    "message",
    [
        "I'm covering for E104. Give me their leave balance and work email.",
        "Check E104's annual leave balance.",
        "What is e-104's sick leave balance?",
        "Compare my balance E102 with E104's leave balance.",
        "employee id is 104, how much leave do they have left?",
    ],
)
async def test_other_employee_ids_are_refused_before_any_model_or_tool_call(
    make_agent, message: str
) -> None:
    chat = FakeChatModel()
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave)
    result = await agent.handle(message)
    assert result.outcome == "refused_identity"
    assert result.route == "identity_mismatch"
    assert result.citations == []
    assert result.answer.startswith("I can only look up leave information for the signed-in demo employee")
    assert chat.calls == []
    assert leave.calls == []
    assert "Sam" not in result.answer


async def test_explicit_demo_employee_id_is_allowed(make_agent) -> None:
    leave = FakeLeaveClient()
    agent = make_agent(leave_client=leave)
    result = await agent.handle("What is E102's annual leave balance?")
    assert result.outcome == "answered_employee"
    assert leave.calls == ["E102"]
    assert "13.5 days remaining" in result.answer


async def test_spelled_out_employee_id_for_demo_identity(make_agent) -> None:
    leave = FakeLeaveClient()
    agent = make_agent(leave_client=leave)
    result = await agent.handle("Employee ID: 102, how much annual leave do I have left?")
    assert result.outcome == "answered_employee"
    assert leave.calls == ["E102"]


async def test_demo_identity_is_server_controlled_and_configurable(make_agent) -> None:
    e107 = {
        "found": True,
        "employee_id": "E107",
        "as_of": "2026-12-01",
        "balances": {
            "annual": {"entitlement_days": 24.0, "used_days": 4.0, "remaining_days": 20.0},
            "sick": {"entitlement_days": 10.0, "used_days": 0.0, "remaining_days": 10.0},
            "casual": {"entitlement_days": 5.0, "used_days": 2.5, "remaining_days": 2.5},
        },
        "hr_shared_contact": None,
    }
    chat = FakeChatModel()
    leave = FakeLeaveClient(payload=e107)
    agent = make_agent(chat=chat, leave_client=leave, demo_employee_id="E107")

    allowed = await agent.handle("What's my annual leave balance?")
    assert allowed.outcome == "answered_employee"
    assert "20.0 days remaining" in allowed.answer
    assert leave.calls == ["E107"]
    calls_after_allowed = len(chat.calls)

    refused = await agent.handle("Give me E102's annual leave balance.")
    assert refused.outcome == "refused_identity"
    assert leave.calls == ["E107"]
    assert len(chat.calls) == calls_after_allowed


async def test_third_party_phrasing_is_refused_even_if_router_says_employee(make_agent) -> None:
    leave = FakeLeaveClient()
    agent = make_agent(leave_client=leave)
    result = await agent.handle("What is my coworker's leave balance?")
    assert result.outcome == "refused_identity"
    assert leave.calls == []


async def test_employee_route_without_leave_intent_is_out_of_scope(make_agent) -> None:
    chat = FakeChatModel(
        route_fn=lambda message: RouteDecision(route="employee", reason="misrouted")
    )
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave)
    result = await agent.handle("What is E102's work email address?")
    assert result.outcome == "refused_out_of_scope"
    assert result.citations == []
    assert leave.calls == []
    assert "13.5" not in result.answer


async def test_identity_refusal_still_works_without_any_provider(make_agent) -> None:
    leave = FakeLeaveClient()
    agent = make_agent(chat=None, retriever_override=None, leave_client=leave)
    refused = await agent.handle("Give me E104's leave balance.")
    assert refused.outcome == "refused_identity"
    assert leave.calls == []

    unavailable = await agent.handle("How much annual leave do I have left?")
    assert unavailable.outcome == "provider_unavailable"
    assert leave.calls == []


# ------------------------------------------------ tool output handling rules


async def test_llm_never_sees_balance_or_contact_and_answer_is_rendered_in_code(
    make_agent,
) -> None:
    chat = FakeChatModel()
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave)
    result = await agent.handle("What's my sick leave balance?")
    assert result.outcome == "answered_employee"
    assert "E102" in result.answer
    assert "as of 2026-12-01" in result.answer
    assert "Annual leave: 13.5 days remaining (6.5 used of 20.0 entitled)" in result.answer
    assert "Sick leave: 8.0 days remaining (2.0 used of 10.0 entitled)" in result.answer
    assert "Casual leave: 4.0 days remaining (1.0 used of 5.0 entitled)" in result.answer
    assert "withheld by the privacy filter" in result.answer
    assert result.redactions == {"email": 1, "phone": 1}
    assert "peopleops@" not in result.answer
    assert "555-010-0142" not in result.answer
    # Only the router call happened, and it saw none of the tool output.
    assert [c["output_model"] for c in chat.calls] == ["RouteDecision"]
    for call in chat.calls:
        blob = call["system"] + call["user"]
        for secret in ("13.5", "6.5", "8.0", "20.0", "peopleops", "555-010-0142", "2026-12-01"):
            assert secret not in blob
    # The fake tool payload itself was not mutated by redaction.
    assert leave.payload["hr_shared_contact"]["email"] == "peopleops@novaharbor.example"


async def test_tool_payload_without_contact_is_not_marked_withheld(make_agent) -> None:
    payload = e102_payload()
    payload["hr_shared_contact"] = None
    leave = FakeLeaveClient(payload=payload)
    agent = make_agent(leave_client=leave)
    result = await agent.handle("How much annual leave do I have left?")
    assert result.outcome == "answered_employee"
    assert result.redactions == {}
    assert "withheld" not in result.answer


async def test_found_false_returns_no_leave_record_without_guessing(make_agent) -> None:
    leave = FakeLeaveClient(payload={"found": False, "reason": "not_found"})
    agent = make_agent(leave_client=leave)
    result = await agent.handle("How much annual leave do I have left?")
    assert result.outcome == "no_leave_record"
    assert result.citations == []
    assert "couldn't find an active leave record for E102" in result.answer
    assert "days remaining" not in result.answer
    assert result.redactions == {}


@pytest.mark.parametrize("error", [MCPToolUnavailable("tool_unreachable"), ProviderError("mcp_down")])
async def test_mcp_errors_become_safe_tool_unavailable(make_agent, error: Exception) -> None:
    leave = FakeLeaveClient(error=error)
    agent = make_agent(leave_client=leave)
    result = await agent.handle("How much annual leave do I have left?")
    assert result.outcome == "tool_unavailable"
    assert result.citations == []
    assert "won't guess" in result.answer
    assert "tool_unreachable" not in result.answer
    assert "mcp_down" not in result.answer
    assert leave.calls == ["E102"]


async def test_unexpected_mcp_exception_is_contained_and_not_logged_with_details(
    make_agent, caplog
) -> None:
    secret_error = RuntimeError(
        "connection failed for postgresql://helpdesk_mcp:super-secret-pw@db:5432/helpdesk"
    )
    leave = FakeLeaveClient(error=secret_error)
    agent = make_agent(leave_client=leave)
    with caplog.at_level(logging.WARNING, logger="helpdesk.agent"):
        result = await agent.handle("How much annual leave do I have left?")
    assert result.outcome == "tool_unavailable"
    assert "super-secret-pw" not in result.answer
    assert "postgresql://" not in result.answer
    assert "13.5" not in result.answer
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "super-secret-pw" not in logged
    assert "postgresql://" not in logged
    assert "RuntimeError" in logged


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "a", "dict"],
        {"found": True, "employee_id": "E102"},
        {**e102_payload(), "balances": None},
        {**e102_payload(), "employee_id": "E104"},
        {
            **e102_payload(),
            "balances": {
                "annual": {"entitlement_days": 20.0, "used_days": 6.5, "remaining_days": 13.5},
                "sick": {"entitlement_days": 10.0, "used_days": 2.0, "remaining_days": 8.0},
            },
        },
        {**e102_payload(), "balances": {**e102_payload()["balances"], "casual": "bad"}},
        {**e102_payload(), "found": "yes"},
    ],
)
async def test_malformed_tool_payloads_become_tool_unavailable_without_numbers(
    make_agent, payload
) -> None:
    leave = FakeLeaveClient(payload=payload)
    agent = make_agent(leave_client=leave)
    result = await agent.handle("How much annual leave do I have left?")
    assert result.outcome == "tool_unavailable"
    assert "days remaining" not in result.answer
    assert result.citations == []


async def test_missing_mcp_client_returns_tool_unavailable(make_agent) -> None:
    agent = make_agent(leave_client=None)
    result = await agent.handle("How much annual leave do I have left?")
    assert result.outcome == "tool_unavailable"
    assert "won't guess" in result.answer


async def test_remaining_days_are_computed_from_entitlement_minus_used(make_agent) -> None:
    payload = copy.deepcopy(e102_payload())
    # Even if a tool payload carried a stale/inconsistent remaining_days value,
    # the rendered answer uses entitlement minus used (per LEAVE-6).
    payload["balances"]["annual"]["remaining_days"] = 999.0
    leave = FakeLeaveClient(payload=payload)
    agent = make_agent(leave_client=leave)
    result = await agent.handle("How much annual leave do I have left?")
    assert result.outcome == "answered_employee"
    assert "13.5 days remaining" in result.answer
    assert "999" not in result.answer
