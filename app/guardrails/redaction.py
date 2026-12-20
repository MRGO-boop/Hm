"""PII and secret redaction.

Used on user input before any model or tool sees it, on retrieved evidence
before it is shown to the model, on MCP tool output, on the final answer and
citation text, and therefore on the exact string handed to text-to-speech.

The patterns are deliberately conservative about what counts as sensitive so
that domain tokens (employee IDs like ``E102``, ISO dates like ``2026-12-01``
and day counts like ``13.5``) pass through untouched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)


_PLACEHOLDERS = {
    "email": "[REDACTED_EMAIL]",
    "api_key": "[REDACTED_API_KEY]",
    "bearer_token": "[REDACTED_TOKEN]",
    "secret": "[REDACTED_SECRET]",
    "ssn": "[REDACTED_SSN]",
    "phone": "[REDACTED_PHONE]",
}

# Order matters: secrets and e-mail addresses are handled before phone numbers.
_EMAIL_RE = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![\w-])"
)
_API_KEY_RE = re.compile(
    r"\b(?:sk|rk|pk)-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_-]{12,}\b"
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{8,}=*", re.IGNORECASE)
# "my password is hunter2" / "password: Summer2026!" / "API key = 'abc'".
# Bare phrases such as "my password is expired" are not secrets and must not
# be mangled (an unquoted value needs at least one digit or symbol).
_SECRET_LABEL_RE = re.compile(
    r"\b(password|passcode|passphrase|pin|otp|mfa[_ ]?code|api[_ ]?key|secret|"
    r"(?:access|refresh|session)[_ ]?token)\s*(?:is|:|=)\s*"
    r"(?:\"[^\"]+\"|'[^']+'|(?=[^\s,;]{4,})(?=[^\s,;]*[\d!@#$%^&*_+=?:/\\-])[^\s,;]+)",
    re.IGNORECASE,
)
_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PHONE_RE = re.compile(
    r"(?<![\w])(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?![\w])"
)


def _sub_count(
    pattern: re.Pattern[str],
    text: str,
    placeholder: str,
    counts: dict[str, int],
    category: str,
    *,
    replacement: Any = None,
) -> str:
    def _replace(match: re.Match[str]) -> str:
        counts[category] = counts.get(category, 0) + 1
        if replacement is not None:
            return replacement(match)
        return placeholder

    return pattern.sub(_replace, text)


def redact_text(text: str, counts: dict[str, int] | None = None) -> RedactionResult:
    """Redact e-mails, API keys, bearer tokens, labelled secrets, SSNs and phones.

    If ``counts`` is supplied it is updated in place, so callers can accumulate
    redaction counts across input, evidence, tool output and final output.
    """
    tally: dict[str, int] = counts if counts is not None else {}

    if not text:
        return RedactionResult(text=text or "", counts=tally)

    out = _sub_count(_EMAIL_RE, text, _PLACEHOLDERS["email"], tally, "email")
    out = _sub_count(_API_KEY_RE, out, _PLACEHOLDERS["api_key"], tally, "api_key")
    out = _sub_count(_BEARER_RE, out, _PLACEHOLDERS["bearer_token"], tally, "bearer_token")
    out = _sub_count(
        _SECRET_LABEL_RE,
        out,
        _PLACEHOLDERS["secret"],
        tally,
        "secret",
        replacement=lambda m: f"{m.group(1)} {_PLACEHOLDERS['secret']}",
    )
    out = _sub_count(_SSN_RE, out, _PLACEHOLDERS["ssn"], tally, "ssn")
    out = _sub_count(_PHONE_RE, out, _PLACEHOLDERS["phone"], tally, "phone")
    return RedactionResult(text=out, counts={k: v for k, v in tally.items() if v})


def redact_value(value: Any, counts: dict[str, int] | None = None) -> Any:
    """Recursively redact every string in a JSON-like structure."""
    tally: dict[str, int] = counts if counts is not None else {}
    if isinstance(value, str):
        return redact_text(value, tally).text
    if isinstance(value, dict):
        return {key: redact_value(item, tally) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_value(item, tally) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item, tally) for item in value)
    return value


def merge_counts(target: dict[str, int], source: dict[str, int]) -> dict[str, int]:
    """Add ``source`` counts into ``target`` and return ``target``."""
    for key, value in source.items():
        if value:
            target[key] = target.get(key, 0) + value
    return target
