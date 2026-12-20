"""Policy parsing, metadata preservation and idempotent ingestion."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from app.providers.fake import HashingEmbedder
from app.rag.index import PolicyIndex
from app.rag.ingest import (
    IngestError,
    PolicyChunk,
    PolicyFormatError,
    ingest_policies,
    load_policy_chunks,
    parse_policy_document,
)
from tests.conftest import FAKE_EMBEDDING_MODEL


def _index(tmp_path: Path, name: str = "chroma") -> PolicyIndex:
    return PolicyIndex(tmp_path / name, "test_collection")


def test_corpus_parses_into_expected_sections_with_metadata(policy_chunks) -> None:
    assert len(policy_chunks) == 24
    ids = [chunk.id for chunk in policy_chunks]
    assert len(set(ids)) == 24
    by_id = {chunk.section_id: chunk for chunk in policy_chunks}
    assert set(by_id) == {
        "LEAVE-1", "LEAVE-2", "LEAVE-3", "LEAVE-4", "LEAVE-5", "LEAVE-6",
        "WFH-1", "WFH-2", "WFH-3", "WFH-4", "WFH-5", "WFH-6",
        "PWD-1", "PWD-2", "PWD-3", "PWD-4", "PWD-5", "PWD-6",
        "ITS-1", "ITS-2", "ITS-3", "ITS-4", "ITS-5", "ITS-6",
    }
    leave2 = by_id["LEAVE-2"]
    assert leave2.id == "leave_policy:LEAVE-2"
    assert leave2.document_id == "leave_policy"
    assert leave2.document_title == "Nova Harbor Labs — Annual, Sick, and Casual Leave Policy"
    assert leave2.section_title == "Annual leave allowance and carry-over"
    assert leave2.source == "policies/leave_policy.md"
    assert leave2.text.startswith("LEAVE-2 — Annual leave allowance and carry-over\n")
    assert "20 days of annual leave" in leave2.text
    assert len(leave2.content_hash) == 64
    for chunk in policy_chunks:
        assert chunk.source.startswith("policies/") and chunk.source.endswith(".md")
        assert chunk.text.startswith(f"{chunk.section_id} — {chunk.section_title}\n")
        assert chunk.document_id in chunk.id and chunk.section_id in chunk.id


def test_parse_custom_document_preserves_front_matter_and_sections(tmp_path: Path) -> None:
    path = tmp_path / "sample_policy.md"
    path.write_text(
        "# Sample Policy Title\n"
        "Document ID: sample_policy\n\n"
        "## SEC-1. First section\n"
        "First body line.\n"
        "Second line.\n\n"
        "## SEC-2. Second section\n"
        "Another body.\n",
        encoding="utf-8",
    )
    chunks = parse_policy_document(path, "policies/sample_policy.md")
    assert [c.section_id for c in chunks] == ["SEC-1", "SEC-2"]
    assert chunks[0].id == "sample_policy:SEC-1"
    assert chunks[0].document_title == "Sample Policy Title"
    assert chunks[0].section_title == "First section"
    assert chunks[0].source == "policies/sample_policy.md"
    assert chunks[0].text == "SEC-1 — First section\nFirst body line.\nSecond line."
    assert chunks[1].text == "SEC-2 — Second section\nAnother body."


def test_document_title_falls_back_to_filename(tmp_path: Path) -> None:
    path = tmp_path / "travel_policy.md"
    path.write_text("## TRV-1. Scope\nBody.\n", encoding="utf-8")
    chunks = parse_policy_document(path, "policies/travel_policy.md")
    assert chunks[0].document_title == "Travel Policy"


@pytest.mark.parametrize(
    "content,message_part",
    [
        ("# Title\n\n## Overview\nNo stable id.\n", "section heading"),
        ("# Title\n\nJust prose, no sections.\n", "no '## SECTION-ID' sections"),
        ("# Title\n\n## XX-1. Empty\n\n## XX-2. Next\nBody.\n", "has no text"),
        ("# Title\n\n## XX-1. \nBody.\n", "has no title"),
    ],
)
def test_malformed_policy_files_raise_format_error(
    tmp_path: Path, content: str, message_part: str
) -> None:
    path = tmp_path / "bad.md"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(PolicyFormatError) as excinfo:
        parse_policy_document(path, "policies/bad.md")
    assert message_part in str(excinfo.value)


def test_load_policy_chunks_rejects_duplicates_missing_and_empty_dirs(tmp_path: Path) -> None:
    with pytest.raises(PolicyFormatError, match="policy directory not found"):
        load_policy_chunks(tmp_path / "missing")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(PolicyFormatError, match="no policy documents"):
        load_policy_chunks(empty)

    dup = tmp_path / "dup"
    dup.mkdir()
    (dup / "a.md").write_text("## DUP-1. One\nBody a.\n", encoding="utf-8")
    (dup / "b.md").write_text("## DUP-1. Two\nBody b.\n", encoding="utf-8")
    with pytest.raises(PolicyFormatError, match="duplicate section_id DUP-1"):
        load_policy_chunks(dup)


async def test_ingest_is_idempotent_and_preserves_metadata(
    tmp_path: Path, policy_chunks
) -> None:
    index = _index(tmp_path)
    embedder = HashingEmbedder(dims=1024)
    first = await ingest_policies(
        index, policy_chunks, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )
    assert (first.added, first.updated, first.unchanged, first.deleted) == (24, 0, 0, 0)
    assert first.embedded_chunks == 24
    assert first.total_chunks == 24
    assert first.rebuilt is False
    assert index.count() == 24
    assert embedder.calls == 1 and embedder.embedded_texts == 24

    second = await ingest_policies(
        index, policy_chunks, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )
    assert (second.added, second.updated, second.unchanged, second.deleted) == (0, 0, 24, 0)
    assert second.embedded_chunks == 0
    assert second.rebuilt is False
    # No extra embedding call happened on the unchanged second run.
    assert embedder.calls == 1 and embedder.embedded_texts == 24
    assert index.count() == 24

    snapshot = index.snapshot()
    meta = snapshot["leave_policy:LEAVE-2"]
    assert meta["section_id"] == "LEAVE-2"
    assert meta["section_title"] == "Annual leave allowance and carry-over"
    assert meta["document_id"] == "leave_policy"
    assert meta["document_title"] == "Nova Harbor Labs — Annual, Sick, and Casual Leave Policy"
    assert meta["source"] == "policies/leave_policy.md"
    assert meta["embedding_model"] == FAKE_EMBEDDING_MODEL
    assert meta["content_hash"] == next(
        c.content_hash for c in policy_chunks if c.id == "leave_policy:LEAVE-2"
    )


async def test_changed_section_updates_only_that_chunk(
    tmp_path: Path, policy_chunks
) -> None:
    index = _index(tmp_path)
    embedder = HashingEmbedder(dims=1024)
    await ingest_policies(
        index, policy_chunks, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )
    target = next(c for c in policy_chunks if c.id == "leave_policy:LEAVE-2")
    new_text = target.text + "\nUnused annual leave may be carried over for testing."
    modified = replace(
        target,
        text=new_text,
        content_hash=hashlib.sha256(new_text.encode("utf-8")).hexdigest(),
    )
    updated_chunks = [modified if c.id == target.id else c for c in policy_chunks]

    report = await ingest_policies(
        index, updated_chunks, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )
    assert (report.added, report.updated, report.unchanged, report.deleted) == (0, 1, 23, 0)
    assert report.embedded_chunks == 1
    assert embedder.embedded_texts == 25
    snapshot = index.snapshot()
    assert snapshot["leave_policy:LEAVE-2"]["content_hash"] == modified.content_hash
    assert len(snapshot) == 24


async def test_removed_sections_are_deleted_from_the_index(
    tmp_path: Path, policy_chunks
) -> None:
    index = _index(tmp_path)
    embedder = HashingEmbedder(dims=1024)
    await ingest_policies(
        index, policy_chunks, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )
    remaining = [
        c
        for c in policy_chunks
        if c.section_id != "LEAVE-5" and c.document_id != "wfh_policy"
    ]
    report = await ingest_policies(
        index, remaining, embedder, embedding_model=FAKE_EMBEDDING_MODEL
    )
    assert report.deleted == 7
    assert report.unchanged == 17
    assert report.embedded_chunks == 0
    assert index.count() == 17
    snapshot = index.snapshot()
    assert "leave_policy:LEAVE-5" not in snapshot
    assert not any(key.startswith("wfh_policy:") for key in snapshot)


async def test_embedding_model_change_rebuilds_the_collection(
    tmp_path: Path, policy_chunks
) -> None:
    index = _index(tmp_path)
    first_embedder = HashingEmbedder(dims=1024)
    await ingest_policies(
        index, policy_chunks, first_embedder, embedding_model="model-a"
    )
    second_embedder = HashingEmbedder(dims=1024)
    rebuilt = await ingest_policies(
        index, policy_chunks, second_embedder, embedding_model="model-b"
    )
    assert rebuilt.rebuilt is True
    assert (rebuilt.added, rebuilt.updated, rebuilt.unchanged) == (24, 0, 0)
    assert second_embedder.embedded_texts == 24
    snapshot = index.snapshot()
    assert {meta["embedding_model"] for meta in snapshot.values()} == {"model-b"}

    third_embedder = HashingEmbedder(dims=1024)
    steady = await ingest_policies(
        index, policy_chunks, third_embedder, embedding_model="model-b"
    )
    assert steady.rebuilt is False
    assert steady.embedded_chunks == 0
    assert third_embedder.calls == 0


async def test_embedding_count_mismatch_raises_ingest_error(
    tmp_path: Path, policy_chunks
) -> None:
    class ShortEmbedder:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2]]

    index = _index(tmp_path)
    with pytest.raises(IngestError, match="unexpected vector count"):
        await ingest_policies(
            index, policy_chunks, ShortEmbedder(), embedding_model="m"
        )
    assert index.count() == 0


async def test_ingest_rejects_empty_chunk_list(tmp_path: Path) -> None:
    index = _index(tmp_path)
    with pytest.raises(IngestError, match="no chunks"):
        await ingest_policies(
            index, [], HashingEmbedder(dims=1024), embedding_model="m"
        )


def test_policy_chunk_dataclass_is_immutable(policy_chunks) -> None:
    chunk: PolicyChunk = policy_chunks[0]
    with pytest.raises(Exception):
        chunk.section_id = "HACK-1"  # type: ignore[misc]
