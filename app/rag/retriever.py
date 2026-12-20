"""Policy retrieval over the persistent index."""

from __future__ import annotations

from app.providers.base import EmbeddingProvider, ProviderError
from app.rag.index import PolicyIndex, RetrievedChunk


class RetrievalError(RuntimeError):
    """Retrieval failure with a safe code (never raw provider details)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class Retriever:
    def __init__(
        self,
        index: PolicyIndex,
        embedder: EmbeddingProvider,
        *,
        top_k: int = 4,
        min_similarity: float = 0.2,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._top_k = max(1, top_k)
        self._min_similarity = float(min_similarity)

    @property
    def chunk_count(self) -> int:
        return self._index.count()

    async def retrieve(self, query: str) -> list[RetrievedChunk]:
        if self.chunk_count == 0:
            raise RetrievalError("index_empty")
        try:
            vectors = await self._embedder.embed([query])
        except ProviderError:
            raise RetrievalError("embedding_provider_error") from None
        if not vectors:
            raise RetrievalError("embedding_provider_error")
        try:
            candidates = self._index.query(vectors[0], top_k=self._top_k)
        except Exception:
            raise RetrievalError("index_unavailable") from None
        return [chunk for chunk in candidates if chunk.score >= self._min_similarity][
            : self._top_k
        ]


__all__ = ["RetrievalError", "RetrievedChunk", "Retriever"]
