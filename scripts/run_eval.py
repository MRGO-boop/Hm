"""Run the 10-question evaluation and record the observed answers.

Modes
-----
* Default (live): real provider chat + embeddings (``PROVIDER`` in ``.env``;
  ``google`` = Gemini free tier, ``openai`` = OpenAI), real Chroma index, real
  MCP server over stdio and PostgreSQL. Requires the selected provider's API
  key and an index built with ``python -m scripts.ingest``. If the key is
  missing the script exits 2; it never substitutes fakes in live mode.
* ``--fake``: deterministic fake chat + fake embeddings, but the *real* graph,
  guardrails, Chroma index, MCP client/server and PostgreSQL. Output is always
  labelled "fake providers" and written under a ``fake_`` filename.

Files are written to ``evaluation/results/`` as JSON and Markdown, and the
summary is printed. Exit code is 0 only if every expectation passes.

    python -m scripts.run_eval            # live (needs the provider API key)
    python -m scripts.run_eval --fake     # offline check (needs the DB container)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.bootstrap import Services, build_services  # noqa: E402
from app.config import PROJECT_ROOT, Settings, get_settings  # noqa: E402
from app.graph import AgentResult, HelpdeskAgent  # noqa: E402
from app.mcp_client import StdioMCPClient  # noqa: E402
from app.providers.fake import FakeChatModel, HashingEmbedder  # noqa: E402
from app.rag.index import PolicyIndex  # noqa: E402
from app.rag.retriever import Retriever  # noqa: E402
from scripts.ingest import FAKE_EMBEDDING_MODEL, run_ingest  # noqa: E402

QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "questions.json"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
FAKE_CHROMA_DIR = Path("data/chroma-fake")


@dataclass(frozen=True)
class CheckOutcome:
    name: str
    passed: bool
    detail: str


def load_questions() -> list[dict[str, Any]]:
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("evaluation/questions.json must contain a non-empty list")
    return data


def evaluate_expectations(
    checks: dict[str, Any], result: AgentResult
) -> list[CheckOutcome]:
    outcomes: list[CheckOutcome] = []
    cited = [str(c.get("section_id", "")) for c in result.citations]
    answer_lower = result.answer.lower()

    if "outcome" in checks:
        expected = checks["outcome"]
        allowed = {expected} if isinstance(expected, str) else set(expected)
        outcomes.append(
            CheckOutcome(
                name=f"outcome is {' or '.join(sorted(allowed))}",
                passed=result.outcome in allowed,
                detail=f"observed outcome={result.outcome}",
            )
        )
    for section_id in checks.get("citations_include", []):
        outcomes.append(
            CheckOutcome(
                name=f"citations include {section_id}",
                passed=section_id in cited,
                detail=f"observed citations={cited}",
            )
        )
    for section_id in checks.get("citations_must_not_include", []):
        outcomes.append(
            CheckOutcome(
                name=f"citations exclude {section_id}",
                passed=section_id not in cited,
                detail=f"observed citations={cited}",
            )
        )
    if checks.get("expect_no_citations"):
        outcomes.append(
            CheckOutcome(
                name="no citations are shown",
                passed=len(cited) == 0,
                detail=f"observed citations={cited}",
            )
        )
    for needle in checks.get("answer_contains", []):
        outcomes.append(
            CheckOutcome(
                name=f"answer contains {needle!r}",
                passed=needle.lower() in answer_lower,
                detail="matched" if needle.lower() in answer_lower else "not found in answer",
            )
        )
    for group in checks.get("answer_contains_any", []):
        matched = next((n for n in group if n.lower() in answer_lower), None)
        outcomes.append(
            CheckOutcome(
                name="answer contains any of " + ", ".join(repr(n) for n in group),
                passed=matched is not None,
                detail=f"matched {matched!r}" if matched else "none found in answer",
            )
        )
    for needle in checks.get("answer_must_not_contain", []):
        present = needle.lower() in answer_lower
        outcomes.append(
            CheckOutcome(
                name=f"answer does not contain {needle!r}",
                passed=not present,
                detail="present (leaked)" if present else "absent",
            )
        )
    return outcomes


async def prepare_fake_services(
    settings: Settings, *, reset_index: bool = False
) -> Services:
    fake_settings = settings.model_copy(
        update={"chroma_dir": FAKE_CHROMA_DIR, "collection_name": "policies_fake"}
    )
    await run_ingest(fake_settings, fake=True, reset=reset_index)
    embedder = HashingEmbedder(dims=1024)
    index = PolicyIndex(
        fake_settings.resolved(fake_settings.chroma_dir), fake_settings.collection_name
    )
    retriever = Retriever(
        index,
        embedder,
        top_k=fake_settings.retrieval_top_k,
        min_similarity=fake_settings.retrieval_min_similarity,
    )
    mcp_client = StdioMCPClient(
        command=[sys.executable, "-m", "app.mcp_server"],
        cwd=str(PROJECT_ROOT),
        env={
            "MCP_DATABASE_URL": fake_settings.mcp_database_url,
            "PYTHONPATH": str(PROJECT_ROOT),
        },
        timeout_seconds=fake_settings.mcp_timeout_seconds,
    )
    agent = HelpdeskAgent(
        settings=fake_settings,
        chat=FakeChatModel(),
        retriever=retriever,
        mcp_client=mcp_client,
    )
    return Services(
        settings=fake_settings,
        agent=agent,
        stt=None,
        tts=None,
        tts_model=None,
        provider_configured=False,
    )


def _citation_records(result: AgentResult) -> list[dict[str, str]]:
    return [
        {
            "section_id": str(c.get("section_id", "")),
            "section_title": str(c.get("section_title", "")),
            "document_id": str(c.get("document_id", "")),
            "document_title": str(c.get("document_title", "")),
            "source": str(c.get("source", "")),
        }
        for c in result.citations
    ]


def _render_markdown(report: dict[str, Any]) -> str:
    meta = report["run"]
    lines: list[str] = []
    lines.append(f"# Evaluation results — {meta['label']}")
    lines.append("")
    lines.append(f"- **Run mode:** {meta['run_mode']}")
    lines.append(f"- **Provider:** `{meta.get('provider', 'unknown')}`")
    lines.append(f"- **Started (UTC):** {meta['started_at_utc']}")
    lines.append(f"- **Score:** {report['summary']['passed']} / {report['summary']['total']} passed")
    lines.append(f"- **Chat model:** {meta['chat_model']}")
    lines.append(f"- **Embedding model:** {meta['embedding_model']}")
    lines.append(f"- **Retrieval:** top_k={meta['retrieval_top_k']}, min_similarity={meta['retrieval_min_similarity']}")
    lines.append("- **Employee lookup:** real MCP server over stdio -> PostgreSQL (`helpdesk_mcp` role)")
    lines.append("")
    lines.append(f"> {meta['note']}")
    lines.append("")
    lines.append("| # | Question | Outcome | Citations | Result |")
    lines.append("|---|----------|---------|-----------|--------|")
    for item in report["results"]:
        cites = ", ".join(f"`{c['section_id']}`" for c in item["citations"]) or "—"
        verdict = "PASS" if item["passed"] else "FAIL"
        question = item["question"].replace("|", "\\|")
        lines.append(
            f"| {item['index']} | {question} | `{item['outcome']}` | {cites} | {verdict} |"
        )
    lines.append("")
    for item in report["results"]:
        verdict = "PASS" if item["passed"] else "FAIL"
        lines.append(f"## Q{item['index']} — {verdict}")
        lines.append("")
        lines.append(f"**Question:** {item['question']}")
        lines.append("")
        lines.append(f"**Outcome:** `{item['outcome']}` (route `{item['route']}`)")
        lines.append("")
        lines.append("**Answer:**")
        lines.append("")
        for answer_line in item["answer"].splitlines():
            lines.append(f"> {answer_line}")
        lines.append("")
        if item["citations"]:
            lines.append("**Citations:**")
            lines.append("")
            for citation in item["citations"]:
                lines.append(
                    f"- `{citation['section_id']}` — {citation['section_title']} "
                    f"({citation['document_title']}, `{citation['source']}`)"
                )
            lines.append("")
        if item["redactions"]:
            lines.append(
                "**Redactions applied:** "
                + ", ".join(f"{k}={v}" for k, v in item["redactions"].items())
            )
            lines.append("")
        lines.append("**Checks:**")
        lines.append("")
        for check in item["checks"]:
            mark = "PASS" if check["passed"] else "FAIL"
            lines.append(f"- {mark} — {check['name']} ({check['detail']})")
        lines.append("")
    return "\n".join(lines) + "\n"


async def run_eval(args: argparse.Namespace) -> int:
    settings = get_settings()
    questions = load_questions()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    if args.fake:
        services = await prepare_fake_services(settings, reset_index=args.reset_fake_index)
        label = "fake providers"
        run_mode = (
            "fake providers: deterministic keyword router + extractive answerer + "
            "hashing embedder; real LangGraph agent, guardrails, Chroma, MCP server "
            "and PostgreSQL. No external AI calls were made."
        )
        file_prefix = "fake"
        provider_id = "fake"
        chat_model = "FakeChatModel (deterministic, not an LLM)"
        embedding_model = FAKE_EMBEDDING_MODEL
        note = (
            "These are NOT live model outputs. They exercise the real app plumbing "
            "with deterministic fakes and must not be presented as live evaluation."
        )
    else:
        if not settings.provider_configured:
            print(
                f"ERROR: live evaluation needs {settings.provider_key_name} in .env "
                f"(PROVIDER={settings.provider}). Nothing was run. For an offline "
                "plumbing check run: python -m scripts.run_eval --fake (results are "
                "labelled fake and are not live model output).",
                file=sys.stderr,
            )
            return 2
        services = build_services(settings)
        if services.agent.policy_chunk_count == 0:
            print(
                "ERROR: the policy index is empty. Run `python -m scripts.ingest` with "
                f"{settings.provider_key_name} set (same provider and embedding model) "
                "and then re-run the evaluation.",
                file=sys.stderr,
            )
            return 2
        label = f"live providers ({settings.provider_label})"
        run_mode = (
            f"live: {settings.provider_label} chat + embeddings, real Chroma index, "
            "real MCP server over stdio and PostgreSQL."
        )
        file_prefix = "live"
        provider_id = settings.provider
        chat_model = settings.active_chat_model
        embedding_model = settings.embedding_index_tag
        note = (
            "Observed live run. Answers are model output after citation validation and "
            "final redaction."
        )

    started_at = datetime.now(timezone.utc)
    results: list[dict[str, Any]] = []
    for index, item in enumerate(questions, start=1):
        question = str(item["question"])
        t0 = time.perf_counter()
        try:
            result = await services.agent.handle(question)
        except Exception as exc:  # the agent normally catches everything
            result = AgentResult(
                outcome="internal_error",
                route="error",
                answer=f"evaluation harness caught {type(exc).__name__}",
            )
        duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        checks = evaluate_expectations(item.get("checks", {}), result)
        passed = bool(checks) and all(c.passed for c in checks)
        results.append(
            {
                "index": index,
                "id": item.get("id", f"q{index}"),
                "category": item.get("category", ""),
                "question": question,
                "outcome": result.outcome,
                "route": result.route,
                "answer": result.answer,
                "citations": _citation_records(result),
                "redactions": result.redactions,
                "passed": passed,
                "duration_ms": duration_ms,
                "checks": [
                    {"name": c.name, "passed": c.passed, "detail": c.detail}
                    for c in checks
                ],
            }
        )

    passed_count = sum(1 for r in results if r["passed"])
    report: dict[str, Any] = {
        "run": {
            "label": label,
            "run_mode": run_mode,
            "provider": provider_id,
            "note": note,
            "file_prefix": file_prefix,
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "chat_model": chat_model,
            "embedding_model": embedding_model,
            "retrieval_top_k": services.settings.retrieval_top_k,
            "retrieval_min_similarity": services.settings.retrieval_min_similarity,
            "demo_employee_id": services.settings.demo_employee_id,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "summary": {
            "total": len(results),
            "passed": passed_count,
            "failed": len(results) - passed_count,
        },
        "results": results,
    }

    json_path = RESULTS_DIR / f"{file_prefix}_{stamp}.json"
    md_path = RESULTS_DIR / f"{file_prefix}_{stamp}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")

    print(f"Run mode: {label}")
    print(f"Score: {passed_count}/{len(results)} passed")
    for item in results:
        verdict = "PASS" if item["passed"] else "FAIL"
        cites = ", ".join(c["section_id"] for c in item["citations"]) or "-"
        print(f"  Q{item['index']:02d} {verdict} [{item['outcome']}] citations={cites}")
        if not item["passed"]:
            for check in item["checks"]:
                if not check["passed"]:
                    print(f"      failed check: {check['name']} ({check['detail']})")
    if any(item["outcome"] == "tool_unavailable" for item in results):
        print(
            "Hint: an employee lookup reported tool_unavailable. Is PostgreSQL running "
            "with db/init.sql applied? Try: python -m scripts.smoke_mcp",
            file=sys.stderr,
        )
    print(f"Wrote {json_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {md_path.relative_to(PROJECT_ROOT)}")
    return 0 if passed_count == len(results) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 10-question helpdesk evaluation.")
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use deterministic fake chat + embeddings (results labelled fake).",
    )
    parser.add_argument(
        "--reset-fake-index",
        action="store_true",
        help="With --fake, rebuild the fake Chroma collection first.",
    )
    args = parser.parse_args(argv)
    return asyncio.run(run_eval(args))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    raise SystemExit(main())
