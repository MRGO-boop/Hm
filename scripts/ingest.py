"""Ingest the synthetic policy Markdown into the persistent Chroma index.

Usage (from the project root, with the virtual environment active):

    python -m scripts.ingest                 # real provider embeddings (needs the provider key)
    python -m scripts.ingest --reset         # rebuild the collection from scratch first
    python -m scripts.ingest --fake          # offline check with the deterministic fake embedder
    python -m scripts.ingest --fake --reset  # rebuild using fake embeddings

The embedding provider follows ``PROVIDER`` in ``.env`` (``google`` uses
``gemini-embedding-001`` with the RETRIEVAL_DOCUMENT task type; ``openai`` uses
``text-embedding-3-small``).

Ingestion is idempotent: unchanged sections are not re-embedded. If the index
was built with a different embedding model (or Gemini output dimensionality)
than the one now configured, it is rebuilt automatically so stored and query
vectors always match.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Allow ``python scripts/ingest.py`` as well as ``python -m scripts.ingest``.
if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings, get_settings  # noqa: E402
from app.providers.base import EmbeddingProvider, ProviderError, close_client  # noqa: E402
from app.providers.fake import HashingEmbedder  # noqa: E402
from app.providers.google_provider import (  # noqa: E402
    GoogleEmbeddingProvider,
    create_google_client,
)
from app.providers.openai_provider import (  # noqa: E402
    OpenAIEmbeddingProvider,
    create_openai_client,
)
from app.rag.index import PolicyIndex  # noqa: E402
from app.rag.ingest import (  # noqa: E402
    IngestError,
    IngestReport,
    PolicyFormatError,
    ingest_policies,
    load_policy_chunks,
)

FAKE_EMBEDDING_MODEL = "fake-hashing-1024"


class IngestNotConfigured(RuntimeError):
    """Raised when ingestion needs real embeddings but no provider API key is set."""


async def run_ingest(
    settings: Settings,
    *,
    fake: bool = False,
    reset: bool = False,
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
) -> IngestReport:
    """Load, parse and upsert all policies. Returns a report."""
    policy_dir = settings.resolved(settings.policy_dir)
    chunks = load_policy_chunks(policy_dir, source_prefix="policies")

    index = PolicyIndex(
        chroma_dir if chroma_dir is not None else settings.resolved(settings.chroma_dir),
        collection_name or settings.collection_name,
    )
    if reset:
        index.reset()

    client = None
    if fake:
        embedder: EmbeddingProvider = HashingEmbedder(dims=1024)
        model_tag = FAKE_EMBEDDING_MODEL
    else:
        if not settings.provider_configured:
            raise IngestNotConfigured(
                f"{settings.provider_key_name} is not configured. Set it in .env to build "
                f"the real index with {settings.provider_label} embeddings, or pass --fake "
                "for an offline check with deterministic fake embeddings (not suitable for "
                "live answers)."
            )
        if settings.provider == "google":
            client = create_google_client(settings)
            embedder = GoogleEmbeddingProvider(
                client,
                model=settings.gemini_embedding_model,
                dimensions=settings.gemini_embedding_dimensions,
                task_type="RETRIEVAL_DOCUMENT",
            )
        else:
            client = create_openai_client(settings)
            embedder = OpenAIEmbeddingProvider(client, model=settings.embedding_model)
        model_tag = settings.embedding_index_tag

    try:
        return await ingest_policies(
            index, chunks, embedder, embedding_model=model_tag
        )
    finally:
        if client is not None:
            await close_client(client)


def _print_report(report: IngestReport, *, fake: bool, settings: Settings) -> None:
    if fake:
        mode = f"fake embeddings ({FAKE_EMBEDDING_MODEL})"
    else:
        mode = f"{settings.provider_label} embeddings ({settings.embedding_index_tag})"
    print(f"Embedding mode: {mode}")
    print(
        json.dumps(
            {
                "added": report.added,
                "updated": report.updated,
                "unchanged": report.unchanged,
                "deleted": report.deleted,
                "embedded_chunks": report.embedded_chunks,
                "total_chunks": report.total_chunks,
                "rebuilt": report.rebuilt,
            },
            indent=2,
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest policy Markdown into Chroma.")
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use the deterministic fake embedder (no API key; for offline checks only).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the collection before ingesting.",
    )
    parser.add_argument(
        "--allow-unconfigured",
        action="store_true",
        help="Exit 0 with a message instead of failing when the provider API key is missing "
        "(used by the container entrypoint so the UI can still start).",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    try:
        report = asyncio.run(
            run_ingest(settings, fake=args.fake, reset=args.reset)
        )
    except IngestNotConfigured as exc:
        if args.allow_unconfigured:
            print(f"Skipping ingestion: {exc}")
            return 0
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (PolicyFormatError, IngestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except ProviderError as exc:
        print(
            f"ERROR: embedding provider failed ({exc.code}). Check "
            f"{settings.provider_key_name}, network access and the embedding model name "
            f"(PROVIDER={settings.provider}, model={settings.active_embedding_model}).",
            file=sys.stderr,
        )
        return 1
    _print_report(report, fake=args.fake, settings=settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
