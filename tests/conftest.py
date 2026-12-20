"""Shared pytest fixtures.

All tests are credential-free: deterministic fake providers are injected, and
the only external dependency is the local PostgreSQL container for tests marked
``integration`` (skipped automatically when the database is not reachable).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from app.bootstrap import Services
from app.config import PROJECT_ROOT, Settings
from app.graph import HelpdeskAgent
from app.main import create_app
from app.providers.fake import FakeChatModel, HashingEmbedder
from app.rag.index import PolicyIndex
from app.rag.ingest import ingest_policies, load_policy_chunks
from app.rag.retriever import Retriever

FAKE_EMBEDDING_MODEL = "fake-hashing-1024"
UNSET = object()


def e102_payload() -> dict[str, Any]:
    return {
        "found": True,
        "employee_id": "E102",
        "as_of": "2026-12-01",
        "balances": {
            "annual": {"entitlement_days": 20.0, "used_days": 6.5, "remaining_days": 13.5},
            "sick": {"entitlement_days": 10.0, "used_days": 2.0, "remaining_days": 8.0},
            "casual": {"entitlement_days": 5.0, "used_days": 1.0, "remaining_days": 4.0},
        },
        "hr_shared_contact": {
            "email": "peopleops@novaharbor.example",
            "phone": "+1-555-010-0142",
        },
    }


class FakeLeaveClient:
    """In-memory stand-in for the MCP leave tool client."""

    def __init__(
        self,
        payload: Any = None,
        *,
        error: Exception | None = None,
        payloads: dict[str, Any] | None = None,
    ) -> None:
        self.payload = e102_payload() if payload is None else payload
        self.error = error
        self.payloads = dict(payloads or {})
        self.calls: list[str] = []

    async def get_leave_balance(self, employee_id: str) -> Any:
        self.calls.append(employee_id)
        if self.error is not None:
            raise self.error
        if employee_id in self.payloads:
            return copy.deepcopy(self.payloads[employee_id])
        return copy.deepcopy(self.payload)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # _env_file=None: tests never read a developer's .env or make live calls.
    return Settings(
        _env_file=None,
        demo_employee_id="E102",
        chroma_dir=tmp_path / "chroma",
        collection_name="policies_test",
        openai_api_key="",
        policy_dir=PROJECT_ROOT / "policies",
        retrieval_top_k=4,
        retrieval_min_similarity=0.2,
        max_message_chars=600,
        max_answer_chars=600,
        max_audio_bytes=100_000,
        max_voice_seconds=60,
        mcp_database_url="postgresql://helpdesk_mcp:helpdesk_mcp_local_dev@127.0.0.1:1/helpdesk",
    )


@pytest.fixture(scope="session")
def policy_chunks():
    return load_policy_chunks(PROJECT_ROOT / "policies", source_prefix="policies")


@pytest.fixture
def policy_index(settings: Settings) -> PolicyIndex:
    return PolicyIndex(
        settings.resolved(settings.chroma_dir), settings.collection_name
    )


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dims=1024)


@pytest.fixture
async def retriever(
    settings: Settings, policy_index: PolicyIndex, policy_chunks, embedder: HashingEmbedder
) -> Retriever:
    await ingest_policies(
        policy_index, policy_chunks, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )
    return Retriever(
        policy_index,
        embedder,
        top_k=settings.retrieval_top_k,
        min_similarity=settings.retrieval_min_similarity,
    )


@pytest.fixture
def fake_leave_client() -> FakeLeaveClient:
    return FakeLeaveClient()


@pytest.fixture
def make_agent(settings: Settings, retriever: Retriever, fake_leave_client: FakeLeaveClient):
    def _make(
        *,
        chat: Any = UNSET,
        leave_client: Any = UNSET,
        retriever_override: Any = UNSET,
        **setting_updates: Any,
    ) -> HelpdeskAgent:
        effective = settings.model_copy(update=setting_updates) if setting_updates else settings
        return HelpdeskAgent(
            settings=effective,
            chat=FakeChatModel() if chat is UNSET else chat,
            retriever=retriever if retriever_override is UNSET else retriever_override,
            mcp_client=fake_leave_client if leave_client is UNSET else leave_client,
        )

    return _make


@pytest.fixture
def make_app(settings: Settings, retriever: Retriever, fake_leave_client: FakeLeaveClient):
    def _make(
        *,
        chat: Any = UNSET,
        leave_client: Any = UNSET,
        retriever_override: Any = UNSET,
        stt: Any = None,
        tts: Any = None,
        tts_model: str | None = None,
        provider_configured: bool = True,
        **setting_updates: Any,
    ):
        effective = settings.model_copy(update=setting_updates) if setting_updates else settings
        agent = HelpdeskAgent(
            settings=effective,
            chat=FakeChatModel() if chat is UNSET else chat,
            retriever=retriever if retriever_override is UNSET else retriever_override,
            mcp_client=fake_leave_client if leave_client is UNSET else leave_client,
        )
        services = Services(
            settings=effective,
            agent=agent,
            stt=stt,
            tts=tts,
            tts_model=tts_model or ("fake-tts" if tts is not None else None),
            provider_configured=provider_configured,
        )
        return create_app(services)

    return _make
