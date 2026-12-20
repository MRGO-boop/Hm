"""Persistent Chroma-backed index and its result dataclass.

Embeddings are always computed by the application's ``EmbeddingProvider`` and
passed in explicitly; Chroma's built-in embedding function is never used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    section_id: str
    section_title: str
    document_id: str
    document_title: str
    source: str
    text: str
    score: float


class PolicyIndex:
    """Thin wrapper around a persistent Chroma collection using cosine distance."""

    def __init__(self, chroma_dir: Path, collection_name: str) -> None:
        self._chroma_dir = Path(chroma_dir)
        self._chroma_dir.mkdir(parents=True, exist_ok=True)
        self._name = collection_name
        self._client = chromadb.PersistentClient(
            path=str(self._chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._get_or_create()

    def _get_or_create(self) -> Any:
        return self._client.get_or_create_collection(
            name=self._name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return int(self._collection.count())

    def reset(self) -> None:
        try:
            self._client.delete_collection(self._name)
        except Exception:
            pass
        self._collection = self._get_or_create()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return ``{chunk_id: metadata}`` for every stored chunk."""
        if self.count() == 0:
            return {}
        result = self._collection.get(include=["metadatas"])
        ids = result.get("ids") or []
        metadatas = result.get("metadatas") or []
        snapshot: dict[str, dict[str, Any]] = {}
        for chunk_id, metadata in zip(ids, metadatas):
            snapshot[str(chunk_id)] = dict(metadata or {})
        return snapshot

    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def delete(self, ids: list[str]) -> None:
        if ids:
            self._collection.delete(ids=list(ids))

    def query(self, embedding: list[float], *, top_k: int) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0:
            return []
        n_results = max(1, min(top_k, total))
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        chunks: list[RetrievedChunk] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            meta = dict(metadata or {})
            try:
                score = 1.0 - float(distance)
            except (TypeError, ValueError):
                score = 0.0
            chunks.append(
                RetrievedChunk(
                    id=str(chunk_id),
                    section_id=str(meta.get("section_id", "")),
                    section_title=str(meta.get("section_title", "")),
                    document_id=str(meta.get("document_id", "")),
                    document_title=str(meta.get("document_title", "")),
                    source=str(meta.get("source", "")),
                    text=str(document or ""),
                    score=score,
                )
            )
        return chunks
