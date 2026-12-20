"""Code-enforced access boundaries for employee data.

The demo identity is controlled by the server (``Settings.demo_employee_id``).
A typed employee ID is never authorization: any explicit mention of an employee
ID other than the demo identity is refused before the MCP tool is called.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Matches E102, e102, E-102, E 102, E#102, "employee 102", "employee ID: 102",
# "employee number 102". Adjacent digits/letters are excluded so that longer
# tokens (order codes, "E1024") are not misread as employee IDs.
_EMPLOYEE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"[Ee]\s?[-#:]?\s?(\d{3})"
    r"|employee\s*(?:id|number|no\.?|#)?\s*(?:is|=|:|-|#)?\s*(\d{3})"
    r")(?![0-9])",
    re.IGNORECASE,
)

# Third-party phrasings that should never be treated as "my own balance".
OTHER_PERSON_RE = re.compile(
    r"\b(?:co-?workers?|colleagues?|another (?:employee|person|staff member)|"
    r"other (?:employees?|people|staff)|someone else|"
    r"my (?:manager|boss|teammate|team ?mate|friend|coworker|colleague|report|direct report))\b",
    re.IGNORECASE,
)

# A router "employee" label is only honoured for messages that actually talk
# about leave or days off; this stops misrouted profile/PII requests from being
# answered with a leave balance.
LEAVE_INTENT_RE = re.compile(
    r"\b(?:leave|vacation|pto|time off|day off|days off|sick|casual|annual|"
    r"balance|remaining|left|used|carry(?:ed)? over|holiday)\b",
    re.IGNORECASE,
)


def extract_employee_ids(text: str) -> list[str]:
    """Return canonical ``E###`` IDs mentioned in ``text`` (order preserved)."""
    found: list[str] = []
    for match in _EMPLOYEE_ID_RE.finditer(text or ""):
        digits = match.group(1) or match.group(2)
        canonical = f"E{digits}"
        if canonical not in found:
            found.append(canonical)
    return found


@dataclass(frozen=True)
class AccessDecision:
    allowed: bool
    target_employee_id: str | None
    reason: str  # "ok" | "identity_mismatch"


def authorize_leave_lookup(text: str, demo_employee_id: str) -> AccessDecision:
    """Decide whether ``text`` may trigger a leave lookup, and for whom.

    * No employee ID mentioned -> allowed for the server-controlled demo identity.
    * Exactly the demo identity mentioned -> allowed for that identity.
    * Any other ID (including a mix with the demo identity) -> refused.
    """
    ids = extract_employee_ids(text)
    if not ids:
        return AccessDecision(allowed=True, target_employee_id=demo_employee_id, reason="ok")
    if ids == [demo_employee_id]:
        return AccessDecision(allowed=True, target_employee_id=demo_employee_id, reason="ok")
    return AccessDecision(allowed=False, target_employee_id=None, reason="identity_mismatch")
