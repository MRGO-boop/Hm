"""Retrieval behaviour over the persistent Chroma index."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.providers.base import ProviderError
from app.providers.fake import HashingEmbedder
from app.rag.index import PolicyIndex
from app.rag.ingest import ingest_policies
from app.rag.retriever import RetrievalError, Retriever, RetrievedChunk
from tests.conftest import FAKE_EMBEDDING_MODEL


async def test_retrieve_returns_relevant_chunks_sorted_by_score(retriever: Retriever) -> None:
    chunks = await retriever.retrieve(
        "How many days of annual leave can be carried over to next year?"
    )
    assert 1 <= len(chunks) <= 4
    assert all(isinstance(chunk, RetrievedChunk) for chunk in chunks)
    assert chunks[0].section_id == "LEAVE-2"
    scores = [chunk.score for chunk in chunks]
    assert scores == sorted(scores, reverse=True)
    assert all(score >= 0.2 for score in scores)
    top = chunks[0]
    assert top.section_title == "Annual leave allowance and carry-over"
    assert top.document_id == "leave_policy"
    assert top.source == "policies/leave_policy.md"
    assert "carried over" in top.text


async def test_hybrid_question_retrieves_wfh_schedule(retriever: Retriever) -> None:
    chunks = await retriever.retrieve(
        "How many days per week do hybrid employees need to be in the office?"
    )
    assert chunks and chunks[0].section_id == "WFH-2"
    assert "anchor days" in chunks[0].text


async def test_top_k_limits_results(
    policy_index: PolicyIndex, policy_chunks, embedder: HashingEmbedder
) -> None:
    await ingest_policies(
        policy_index, policy_chunks, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )
    retriever = Retriever(policy_index, embedder, top_k=2, min_similarity=0.0)
    chunks = await retriever.retrieve("leave policy")
    assert len(chunks) == 2


async def test_similarity_floor_filters_everything(
    policy_index: PolicyIndex, policy_chunks, embedder: HashingEmbedder
) -> None:
    await ingest_policies(
        policy_index, policy_chunks, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )
    strict = Retriever(policy_index, embedder, top_k=4, min_similarity=2.0)
    assert await strict.retrieve("How many days of annual leave?") == []


async def test_empty_index_raises_index_empty(tmp_path: Path) -> None:
    empty = PolicyIndex(tmp_path / "empty", "empty")
    retriever = Retriever(empty, HashingEmbedder(), top_k=4)
    with pytest.raises(RetrievalError) as excinfo:
        await retriever.retrieve("annual leave")
    assert excinfo.value.code == "index_empty"
    assert str(excinfo.value) == "index_empty"


async def test_embedding_failures_raise_safe_retrieval_error(
    policy_index: PolicyIndex, policy_chunks, embedder: HashingEmbedder
) -> None:
    await ingest_policies(
        policy_index, policy_chunks, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )

    class ExplodingEmbedder:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            raise ProviderError("provider_unavailable")

    class EmptyEmbedder:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            return []

    for bad in (ExplodingEmbedder(), EmptyEmbedder()):
        retriever = Retriever(policy_index, bad, top_k=4)
        with pytest.raises(RetrievalError) as excinfo:
            await retriever.retrieve("annual leave")
        assert excinfo.value.code == "embedding_provider_error"


async def test_index_query_failure_is_contained() -> None:
    class BrokenIndex:
        def count(self) -> int:
            return 3

        def query(self, embedding, *, top_k: int):
            raise RuntimeError("disk full at secret path C:/private")

    retriever = Retriever(BrokenIndex(), HashingEmbedder(), top_k=4)  # type: ignore[arg-type]
    with pytest.raises(RetrievalError) as excinfo:
        await retriever.retrieve("annual leave")
    assert excinfo.value.code == "index_unavailable"
    assert "secret" not in str(excinfo.value)
    assert "disk" not in str(excinfo.value)
