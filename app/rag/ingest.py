"""Policy parsing and idempotent, content-addressed ingestion.

Section IDs are part of the source Markdown (``## LEAVE-2. Annual leave ...``)
and are preserved as chunk metadata, so they are stable across re-ingestion and
can be validated as citation identifiers at answer time.

Ingestion is idempotent: unchanged sections (same content hash and same
embedding model) are not re-embedded; changed sections are upserted; sections
removed from the source files are deleted from the index. If the embedding
model recorded in the index differs from the configured one, the collection is
rebuilt so that stored and query vectors always come from the same model.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from app.providers.base import EmbeddingProvider
from app.rag.index import PolicyIndex

_SECTION_HEADING_RE = re.compile(r"^##\s+([A-Z]{2,6}-\d+)\b[.:]?\s*(.*?)\s*$")
_DOC_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")


class PolicyFormatError(ValueError):
    """Raised when a policy file does not follow the expected section format."""


class IngestError(RuntimeError):
    """Raised when ingestion cannot complete consistently."""


@dataclass(frozen=True)
class PolicyChunk:
    id: str
    document_id: str
    document_title: str
    section_id: str
    section_title: str
    source: str
    text: str
    content_hash: str


@dataclass(frozen=True)
class IngestReport:
    added: int
    updated: int
    unchanged: int
    deleted: int
    embedded_chunks: int
    total_chunks: int
    rebuilt: bool = False


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_chunk(
    *,
    document_id: str,
    document_title: str,
    section_id: str,
    section_title: str,
    body: str,
    source: str,
) -> PolicyChunk:
    text = f"{section_id} — {section_title}\n{body}"
    return PolicyChunk(
        id=f"{document_id}:{section_id}",
        document_id=document_id,
        document_title=document_title,
        section_id=section_id,
        section_title=section_title,
        source=source,
        text=text,
        content_hash=_hash(text),
    )


def parse_policy_document(path: Path, source_label: str) -> list[PolicyChunk]:
    """Parse one Markdown policy file into chunks with stable section IDs."""
    lines = path.read_text(encoding="utf-8").splitlines()
    document_id = path.stem
    document_title = document_id.replace("_", " ").title()

    sections: list[dict[str, object]] = []
    current: dict[str, object] | None = None

    for line_no, line in enumerate(lines, start=1):
        if current is None and not sections:
            title_match = _DOC_TITLE_RE.match(line)
            if title_match:
                document_title = title_match.group(1).strip()
                continue
        if line.startswith("## "):
            heading = _SECTION_HEADING_RE.match(line)
            if not heading:
                raise PolicyFormatError(
                    f"{path.name}:{line_no}: section heading must look like "
                    f"'## LEAVE-1. Title' with a stable ID"
                )
            current = {
                "section_id": heading.group(1),
                "section_title": heading.group(2).strip(),
                "body_lines": [],
            }
            sections.append(current)
            continue
        if current is not None:
            body_lines = current["body_lines"]
            assert isinstance(body_lines, list)
            body_lines.append(line)

    if not sections:
        raise PolicyFormatError(f"{path.name}: no '## SECTION-ID' sections found")

    chunks: list[PolicyChunk] = []
    for section in sections:
        section_id = str(section["section_id"])
        section_title = str(section["section_title"])
        body_lines = section["body_lines"]
        assert isinstance(body_lines, list)
        body = "\n".join(str(line) for line in body_lines).strip()
        if not section_title:
            raise PolicyFormatError(f"{path.name}: section {section_id} has no title")
        if not body:
            raise PolicyFormatError(f"{path.name}: section {section_id} has no text")
        chunks.append(
            _make_chunk(
                document_id=document_id,
                document_title=document_title,
                section_id=section_id,
                section_title=section_title,
                body=body,
                source=source_label,
            )
        )
    return chunks


def load_policy_chunks(policy_dir: Path, *, source_prefix: str = "policies") -> list[PolicyChunk]:
    """Load every ``*.md`` file in ``policy_dir`` in deterministic order.

    Section IDs must be unique across the whole corpus because citations use
    the section ID alone.
    """
    directory = Path(policy_dir)
    if not directory.is_dir():
        raise PolicyFormatError(f"policy directory not found: {directory}")
    paths = sorted(directory.glob("*.md"))
    if not paths:
        raise PolicyFormatError(f"no policy documents (*.md) found in {directory}")

    chunks: list[PolicyChunk] = []
    seen: dict[str, str] = {}
    for path in paths:
        source = f"{source_prefix}/{path.name}"
        for chunk in parse_policy_document(path, source):
            if chunk.section_id in seen:
                raise PolicyFormatError(
                    f"duplicate section_id {chunk.section_id} in {source} "
                    f"(already defined in {seen[chunk.section_id]})"
                )
            seen[chunk.section_id] = source
            chunks.append(chunk)
    return chunks


async def ingest_policies(
    index: PolicyIndex,
    chunks: list[PolicyChunk],
    embedder: EmbeddingProvider,
    *,
    embedding_model: str,
) -> IngestReport:
    """Idempotently synchronise ``chunks`` into ``index``."""
    if not chunks:
        raise IngestError("no chunks to ingest")

    existing = index.snapshot()
    rebuilt = False
    if existing and any(
        str(meta.get("embedding_model", "")) != embedding_model
        for meta in existing.values()
    ):
        index.reset()
        existing = {}
        rebuilt = True

    current_ids = {chunk.id for chunk in chunks}
    changed = [
        chunk
        for chunk in chunks
        if chunk.id not in existing
        or existing[chunk.id].get("content_hash") != chunk.content_hash
        or str(existing[chunk.id].get("embedding_model", "")) != embedding_model
    ]
    stale_ids = [chunk_id for chunk_id in existing if chunk_id not in current_ids]

    if changed:
        vectors = await embedder.embed([chunk.text for chunk in changed])
        if len(vectors) != len(changed):
            raise IngestError("embedding provider returned an unexpected vector count")
        metadatas = [
            {
                "document_id": chunk.document_id,
                "document_title": chunk.document_title,
                "section_id": chunk.section_id,
                "section_title": chunk.section_title,
                "source": chunk.source,
                "content_hash": chunk.content_hash,
                "embedding_model": embedding_model,
            }
            for chunk in changed
        ]
        index.upsert(
            ids=[chunk.id for chunk in changed],
            embeddings=vectors,
            documents=[chunk.text for chunk in changed],
            metadatas=metadatas,
        )

    if stale_ids:
        index.delete(stale_ids)

    added = sum(1 for chunk in changed if chunk.id not in existing)
    updated = sum(1 for chunk in changed if chunk.id in existing)
    return IngestReport(
        added=added,
        updated=updated,
        unchanged=len(chunks) - len(changed),
        deleted=len(stale_ids),
        embedded_chunks=len(changed),
        total_chunks=len(chunks),
        rebuilt=rebuilt,
    )
