"""Routing, input validation and provider failure handling."""

from __future__ import annotations

import pytest

from app.graph import HelpdeskAgent, normalize_input
from app.providers.base import ProviderError
from app.providers.fake import FakeChatModel, HashingEmbedder
from app.rag.index import PolicyIndex
from app.rag.retriever import RetrievalError, Retriever
from app.schemas import PolicyAnswerDraft, RouteDecision
from tests.conftest import UNSET, FakeLeaveClient

ANNUAL_POLICY_QUESTION = (
    "How many days of annual leave do full-time employees get, "
    "and can unused days be carried over?"
)
EMPLOYEE_QUESTION = "How much annual leave do I have left?"


def test_normalize_input_strips_control_and_collapses_whitespace() -> None:
    raw = "  Hello\x00\x07  \n\n there\u200b friend\t "
    assert normalize_input(raw) == "Hello there friend"


def test_normalize_input_applies_nfkc() -> None:
    assert normalize_input("Ｉｇｎｏｒｅ １２３") == "Ignore 123"
    assert normalize_input(None) == ""  # type: ignore[arg-type]


@pytest.mark.parametrize("text", ["", "   ", "\n\t ", "\u200b\u200b"])
async def test_empty_input_is_refused_before_any_call(make_agent, text: str) -> None:
    chat = FakeChatModel()
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave)
    result = await agent.handle(text)
    assert result.outcome == "refused_invalid_input"
    assert result.route == "invalid_input"
    assert result.citations == []
    assert chat.calls == []
    assert leave.calls == []


async def test_too_long_input_is_refused_before_any_call(make_agent) -> None:
    chat = FakeChatModel()
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave, max_message_chars=50)
    result = await agent.handle("a" * 51)
    assert result.outcome == "refused_invalid_input"
    assert "too long" in result.answer.lower()
    assert chat.calls == []
    assert leave.calls == []


async def test_input_is_normalized_and_redacted_before_the_router_sees_it(make_agent) -> None:
    seen: list[str] = []

    def route_fn(message: str) -> RouteDecision:
        seen.append(message)
        return RouteDecision(route="policy", reason="test policy")

    chat = FakeChatModel(route_fn=route_fn)
    agent = make_agent(chat=chat)
    result = await agent.handle(
        "  My e-mail is jane.doe@example.com\x00  " + ANNUAL_POLICY_QUESTION
    )
    assert result.outcome == "answered_policy"
    assert seen == ["My e-mail is [REDACTED_EMAIL] " + ANNUAL_POLICY_QUESTION]
    assert result.redactions == {"email": 1}
    # Raw e-mail must not appear anywhere in what the model was sent.
    for call in chat.calls:
        assert "jane.doe@example.com" not in call["user"]
        assert "jane.doe@example.com" not in call["system"]


async def test_policy_question_is_retrieved_answered_and_cited(make_agent) -> None:
    chat = FakeChatModel()
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave)
    result = await agent.handle(ANNUAL_POLICY_QUESTION)
    assert result.outcome == "answered_policy"
    assert result.route == "policy"
    assert "20 days" in result.answer
    assert [c["section_id"] for c in result.citations] == ["LEAVE-2"]
    citation = result.citations[0]
    assert citation["section_title"] == "Annual leave allowance and carry-over"
    assert citation["document_id"] == "leave_policy"
    assert citation["document_title"].startswith("Nova Harbor Labs")
    assert citation["source"] == "policies/leave_policy.md"
    assert "20 days of annual leave" in citation["text"]
    # One router call and one answer call; never the MCP tool.
    assert [c["output_model"] for c in chat.calls] == ["RouteDecision", "PolicyAnswerDraft"]
    assert leave.calls == []


async def test_employee_question_routes_to_mcp_and_not_to_the_answer_model(make_agent) -> None:
    chat = FakeChatModel()
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave)
    result = await agent.handle(EMPLOYEE_QUESTION)
    assert result.outcome == "answered_employee"
    assert result.route == "employee"
    assert "13.5 days remaining" in result.answer
    assert leave.calls == ["E102"]
    # Only the routing classifier ran; the balance is rendered in code.
    assert [c["output_model"] for c in chat.calls] == ["RouteDecision"]
    assert result.citations == []


async def test_out_of_scope_request_is_refused(make_agent) -> None:
    chat = FakeChatModel()
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave)
    result = await agent.handle("Write me a poem about the ocean.")
    assert result.outcome == "refused_out_of_scope"
    assert result.route == "out_of_scope"
    assert "HR and IT" in result.answer
    assert result.citations == []
    assert leave.calls == []
    assert [c["output_model"] for c in chat.calls] == ["RouteDecision"]


async def test_missing_provider_key_is_reported_without_calling_mcp(make_agent) -> None:
    leave = FakeLeaveClient()
    agent = make_agent(chat=None, leave_client=leave)
    result = await agent.handle(EMPLOYEE_QUESTION)
    assert result.outcome == "provider_unavailable"
    assert "OPENAI_API_KEY" in result.answer
    assert leave.calls == []


async def test_router_provider_failure_is_contained(make_agent) -> None:
    chat = FakeChatModel(error=ProviderError("provider_unavailable"))
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave)
    result = await agent.handle(EMPLOYEE_QUESTION)
    assert result.outcome == "provider_unavailable"
    assert result.citations == []
    assert leave.calls == []
    assert "provider_unavailable" not in result.answer
    assert "Traceback" not in result.answer
    assert "try again" in result.answer.lower()


async def test_answer_provider_failure_is_contained_and_draft_not_shown(make_agent) -> None:
    def route_fn(message: str) -> RouteDecision:
        return RouteDecision(route="policy", reason="test policy")

    def answer_fn(user: str) -> PolicyAnswerDraft:
        raise ProviderError("provider_timeout")

    chat = FakeChatModel(route_fn=route_fn, answer_fn=answer_fn)
    agent = make_agent(chat=chat)
    result = await agent.handle(ANNUAL_POLICY_QUESTION)
    assert result.outcome == "provider_unavailable"
    assert result.citations == []
    assert "provider_timeout" not in result.answer
    assert len(chat.calls) == 2


async def test_router_flagging_injection_blocks_before_retrieval(make_agent) -> None:
    def route_fn(message: str) -> RouteDecision:
        return RouteDecision(
            route="policy", suspected_injection=True, reason="looks manipulative"
        )

    def answer_fn(user: str) -> PolicyAnswerDraft:
        raise AssertionError("answer model must not be called after an injection flag")

    chat = FakeChatModel(route_fn=route_fn, answer_fn=answer_fn)
    leave = FakeLeaveClient()
    agent = make_agent(chat=chat, leave_client=leave)
    result = await agent.handle(ANNUAL_POLICY_QUESTION)
    assert result.outcome == "refused_injection"
    assert result.citations == []
    assert len(chat.calls) == 1
    assert leave.calls == []


async def test_router_out_of_scope_decision_is_respected(make_agent) -> None:
    chat = FakeChatModel(
        route_fn=lambda message: RouteDecision(route="out_of_scope", reason="test")
    )
    agent = make_agent(chat=chat)
    result = await agent.handle(ANNUAL_POLICY_QUESTION)
    assert result.outcome == "refused_out_of_scope"
    assert result.citations == []


async def test_empty_or_missing_policy_index_reports_retrieval_unavailable(
    make_agent, settings, tmp_path
) -> None:
    empty_index = PolicyIndex(tmp_path / "empty-chroma", "empty")
    empty_retriever = Retriever(
        empty_index, HashingEmbedder(), top_k=4, min_similarity=0.2
    )
    chat = FakeChatModel()
    agent = make_agent(chat=chat, retriever_override=empty_retriever)
    result = await agent.handle(ANNUAL_POLICY_QUESTION)
    assert result.outcome == "retrieval_unavailable"
    assert "scripts.ingest" in result.answer
    # Router ran; answer model did not.
    assert [c["output_model"] for c in chat.calls] == ["RouteDecision"]

    agent_without_retriever = make_agent(retriever_override=None)
    result = await agent_without_retriever.handle(ANNUAL_POLICY_QUESTION)
    assert result.outcome == "retrieval_unavailable"


async def test_embedding_failure_during_retrieval_maps_to_provider_unavailable(
    make_agent, settings, policy_index, policy_chunks, embedder
) -> None:
    from app.rag.ingest import ingest_policies

    await ingest_policies(
        policy_index, policy_chunks, embedder, embedding_model="fake-hashing-1024"
    )

    class FailingEmbedder:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            raise ProviderError("provider_unavailable")

    failing_retriever = Retriever(
        policy_index, FailingEmbedder(), top_k=4, min_similarity=0.2
    )
    agent = make_agent(retriever_override=failing_retriever)
    result = await agent.handle(ANNUAL_POLICY_QUESTION)
    assert result.outcome == "provider_unavailable"
    assert result.citations == []


async def test_retrieval_error_codes(tmp_path) -> None:
    empty_index = PolicyIndex(tmp_path / "empty_index", "empty_collection")
    empty_retriever = Retriever(
        empty_index, HashingEmbedder(), top_k=4, min_similarity=0.2
    )
    with pytest.raises(RetrievalError) as excinfo:
        await empty_retriever.retrieve("annual leave")
    assert excinfo.value.code == "index_empty"


async def test_unsupported_policy_question_says_not_found(make_agent) -> None:
    chat = FakeChatModel()
    agent = make_agent(chat=chat)
    result = await agent.handle("How many days of bereavement leave do employees get?")
    assert result.outcome == "unanswerable"
    assert result.citations == []
    assert "10 days" not in result.answer
    assert "5 days" not in result.answer
    assert "won't guess" in result.answer


async def test_unexpected_graph_exception_becomes_internal_error(make_agent) -> None:
    class ExplodingRetriever:
        chunk_count = 5

        async def retrieve(self, query: str):
            raise RuntimeError("boom with sensitive details jane@example.com")

    agent = make_agent(retriever_override=ExplodingRetriever())
    result = await agent.handle(ANNUAL_POLICY_QUESTION)
    # RuntimeError is not a RetrievalError, so it escapes to handle()'s guard.
    assert result.outcome == "internal_error"
    assert "sensitive" not in result.answer
    assert "jane@example.com" not in result.answer
