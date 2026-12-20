"""Deterministic validation of model-drafted policy answers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from app.schemas import PolicyAnswerDraft

VerdictKind = Literal["ok", "not_found", "unverified"]


@dataclass(frozen=True)
class DraftVerdict:
    kind: VerdictKind
    answer: str = ""
    citations: tuple[dict[str, Any], ...] = ()
    detail: str = ""


def _citation_from_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "section_id": evidence["section_id"],
        "section_title": evidence["section_title"],
        "document_id": evidence["document_id"],
        "document_title": evidence["document_title"],
        "source": evidence["source"],
        "text": evidence["text"],
    }


def validate_policy_draft(
    draft: PolicyAnswerDraft,
    evidence: list[dict[str, Any]],
    *,
    max_answer_chars: int = 1500,
) -> DraftVerdict:
    """Validate a model draft against the evidence that was actually supplied.

    Rules (all enforced in code, not by trusting the model):

    * ``answerable=False`` always becomes a deterministic "not found" outcome;
      no draft text and no citations are used.
    * An answerable draft must have non-empty, bounded text.
    * Every requested citation ID must be one of the retrieved section IDs.
      One unknown ID rejects the whole draft; partial credit is not given.
    * At least one citation is required, and citations are de-duplicated and
      limited to the sections the model actually cited.
    """
    if not draft.answerable:
        return DraftVerdict(kind="not_found", detail="model_not_answerable")

    answer = (draft.answer or "").strip()
    if not answer:
        return DraftVerdict(kind="unverified", detail="empty_answer")
    if len(answer) > max_answer_chars:
        return DraftVerdict(kind="unverified", detail="answer_too_long")

    allowed = {str(item["section_id"]).upper(): item for item in evidence}
    cited: list[str] = []
    for raw in draft.citation_ids:
        section_id = str(raw).strip().strip("[]").upper()
        if not section_id:
            continue
        if section_id not in allowed:
            return DraftVerdict(kind="unverified", detail="unknown_citation")
        if section_id not in cited:
            cited.append(section_id)

    if not cited:
        return DraftVerdict(kind="unverified", detail="missing_citation")

    return DraftVerdict(
        kind="ok",
        answer=answer,
        citations=tuple(_citation_from_evidence(allowed[section_id]) for section_id in cited),
        detail="validated",
    )
