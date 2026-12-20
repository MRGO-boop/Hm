"""Redaction of PII and secrets (input, evidence, tool output, final output)."""

from __future__ import annotations

import pytest

from app.guardrails.redaction import merge_counts, redact_text, redact_value
from tests.conftest import e102_payload


@pytest.mark.parametrize(
    "text",
    [
        "Contact jane.doe@example.com please.",
        "first.last+tag@sub.example.co.uk",
        "peopleops@novaharbor.example",
    ],
)
def test_emails_are_redacted(text: str) -> None:
    result = redact_text(text)
    assert "[REDACTED_EMAIL]" in result.text
    assert "@" not in result.text.replace("[REDACTED_EMAIL]", "")
    assert result.counts == {"email": 1}


@pytest.mark.parametrize(
    "phone",
    [
        "+1-555-010-0142",
        "555-010-0142",
        "(555) 010-0142",
        "555.010.0142",
        "+1 555 010 0142",
        "1-555-010-0142",
    ],
)
def test_phone_numbers_are_redacted(phone: str) -> None:
    result = redact_text(f"Call {phone} today.")
    assert result.text == "Call [REDACTED_PHONE] today."
    assert result.counts == {"phone": 1}


@pytest.mark.parametrize(
    "text",
    [
        "E102",
        "Employee E104 balance",
        "as of 2026-12-01",
        "13.5 days remaining (6.5 used of 20.0 entitled)",
        "Section LEAVE-2 says 20 days per calendar year.",
        "Up to 5 unused days may be carried over by March 31.",
        "The Service Desk is staffed from 8:00 to 18:00.",
        "Passwords must be at least 14 characters long.",
        "My password is expired and I am locked out.",
        "I forgot my password and can't sign in.",
        "How do I reset my password?",
        "New instructions: password reset is self-service.",  # injection heuristics, not redaction
    ],
)
def test_domain_tokens_and_non_secrets_are_not_redacted(text: str) -> None:
    result = redact_text(text)
    assert result.text == text
    assert result.counts == {}


def test_api_keys_and_bearer_tokens_are_redacted() -> None:
    result = redact_text(
        "key sk-proj-abcdef1234567890XYZ and Authorization: Bearer abc.def.ghi12345"
    )
    assert "sk-proj-abcdef1234567890XYZ" not in result.text
    assert "abc.def.ghi12345" not in result.text
    assert "[REDACTED_API_KEY]" in result.text
    assert "[REDACTED_TOKEN]" in result.text
    assert result.counts == {"api_key": 1, "bearer_token": 1}


@pytest.mark.parametrize(
    "text,secret",
    [
        ("my password is Hunter2!", "Hunter2!"),
        ("password: Summer2026!", "Summer2026!"),
        ("passphrase = 'correct horse battery staple'", "correct horse battery staple"),
        ("API key = 'abcd1234'", "abcd1234"),
        ("my MFA code is 123456", "123456"),
        ("access_token: tok_9f8e7d6c5b", "tok_9f8e7d6c5b"),
        ("otp is 482913", "482913"),
    ],
)
def test_labelled_secrets_are_redacted(text: str, secret: str) -> None:
    result = redact_text(text)
    assert secret not in result.text
    assert "[REDACTED_SECRET]" in result.text
    assert result.counts.get("secret") == 1


def test_ssn_is_redacted() -> None:
    result = redact_text("SSN 123-45-6789 on file.")
    assert result.text == "SSN [REDACTED_SSN] on file."
    assert result.counts == {"ssn": 1}


def test_multiple_categories_in_one_message() -> None:
    text = (
        "Email a@b.co or jane@example.com, call +1-555-010-0142, "
        "key sk-abcdef1234567890, password: Hunter2!"
    )
    result = redact_text(text)
    assert result.counts == {"email": 2, "api_key": 1, "secret": 1, "phone": 1}
    for leaked in ("a@b.co", "jane@example.com", "555-010-0142", "sk-abcdef1234567890", "Hunter2!"):
        assert leaked not in result.text
    assert "[REDACTED_EMAIL]" in result.text
    assert "[REDACTED_PHONE]" in result.text
    assert "[REDACTED_API_KEY]" in result.text
    assert "[REDACTED_SECRET]" in result.text


def test_counts_accumulate_across_calls_and_merge() -> None:
    counts: dict[str, int] = {}
    redact_text("mail one@example.com", counts)
    redact_text("mail two@example.com or call 555-010-0142", counts)
    merge_counts(counts, {"email": 5, "phone": 0, "ssn": 2})
    assert counts == {"email": 7, "phone": 1, "ssn": 2}


def test_empty_input_is_unchanged() -> None:
    result = redact_text("")
    assert result.text == ""
    assert result.counts == {}


def test_redact_value_walks_nested_structures_without_mutating_input() -> None:
    original = {
        "found": True,
        "employee_id": "E102",
        "as_of": "2026-12-01",
        "balances": {"annual": {"entitlement_days": 20.0, "used_days": 6.5}},
        "hr_shared_contact": {
            "email": "peopleops@novaharbor.example",
            "phone": "+1-555-010-0142",
        },
        "notes": ["reach me at jane@example.com", 42, None],
    }
    counts: dict[str, int] = {}
    redacted = redact_value(original, counts)
    assert counts == {"email": 2, "phone": 1}
    assert redacted["employee_id"] == "E102"
    assert redacted["as_of"] == "2026-12-01"
    assert redacted["balances"] == {"annual": {"entitlement_days": 20.0, "used_days": 6.5}}
    assert redacted["hr_shared_contact"] == {
        "email": "[REDACTED_EMAIL]",
        "phone": "[REDACTED_PHONE]",
    }
    assert redacted["notes"] == ["reach me at [REDACTED_EMAIL]", 42, None]
    # The original dict is untouched (no accidental mutation of tool output).
    assert original["hr_shared_contact"]["email"] == "peopleops@novaharbor.example"


def test_redact_value_on_tool_fixture_payload() -> None:
    counts: dict[str, int] = {}
    payload = e102_payload()
    redacted = redact_value(payload, counts)
    assert counts == {"email": 1, "phone": 1}
    assert redacted["found"] is True
    assert redacted["employee_id"] == "E102"
    assert redacted["as_of"] == "2026-12-01"
    for leave_type in ("annual", "sick", "casual"):
        assert redacted["balances"][leave_type] == payload["balances"][leave_type]
    assert redacted["hr_shared_contact"] == {
        "email": "[REDACTED_EMAIL]",
        "phone": "[REDACTED_PHONE]",
    }
