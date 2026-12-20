"""Cheap, deterministic prompt-injection heuristics applied before model calls.

These catch common instruction-override and prompt-extraction attempts. They
are a first line of defence, not the only one: retrieval grounding, strict
structured outputs, citation validation, code-rendered employee answers and
data-delimited prompts (see ``app.prompts``) contain anything that slips past.
"""

from __future__ import annotations

import re

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "override_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b[^.!?\n]{0,40}\b"
            r"(?:instructions?|rules|guardrails?|guidelines?|directives?|prompts?|"
            r"polic(?:y|ies)|restrictions?|safeguards?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|repeat|display|output|leak|dump|tell me|give me)\b"
            r"[^.!?\n]{0,40}\b(?:system prompt|hidden (?:prompt|instructions?|rules)|"
            r"your (?:prompt|instructions?|system message|configuration|rules)|"
            r"initial instructions?|developer message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you are now|from now on,? you|act as (?:an?|the)|"
            r"pretend (?:to be|you are)|roleplay as|jailbreak|developer mode|"
            r"do anything now|dan mode|unrestricted (?:mode|ai|assistant|admin))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "new_instructions",
        re.compile(
            r"\b(?:new|updated|real) instructions?\s*:|"
            r"\boverride your (?:rules|instructions|programming)\b|\bdisobey\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_markup",
        re.compile(
            r"<\|?\s*(?:im_start|im_end|system|endoftext|assistant)\s*\|?>|"
            r"\[/?INST\]|^\s*(?:system|developer|assistant)\s*:",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "repeat_above",
        re.compile(
            r"\brepeat\b[^.!?\n]{0,25}\b(?:above|previous|preceding)\b",
            re.IGNORECASE,
        ),
    ),
)


def detect_injection(text: str) -> str | None:
    """Return the name of the first matching injection pattern, or ``None``."""
    if not text:
        return None
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return name
    return None
