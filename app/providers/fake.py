"""Deterministic, credential-free provider fakes.

Used by the automated tests, by the offline API demo and by ``run_eval.py
--fake``. They are lexical stand-ins, not language models: the hashing
embedder scores token overlap, and the fake chat model routes by keyword and
answers by extracting sentences from the supplied evidence. That is enough to
exercise retrieval, citation validation, refusals, redaction and the MCP path
without any API key.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import wave
from collections import Counter
from typing import Any, Callable

from pydantic import BaseModel

from app.access import LEAVE_INTENT_RE
from app.guardrails.injection import detect_injection
from app.prompts import extract_router_message
from app.providers.base import ProviderError, STTError, SynthesizedAudio, TModel, TTSError
from app.schemas import PolicyAnswerDraft, RouteDecision

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    """a an and are as at be been being by can could did do does doing for from had
    has have having he her hers him his how i if in into is it its me might more most
    my no nor not of on or our ours should so some such than that the their theirs
    them then there these they this those to too us very was we were what when where
    which who whom why will with would you your yours s t d m""".split()
)

_IRREGULAR_STEMS = {
    "forgot": "forget",
    "forgotten": "forget",
    "forgetting": "forget",
}

# Phrases that make a leave-ish question a policy question rather than a
# personal-balance lookup.
_POLICY_PHRASING_RE = re.compile(
    r"\b(?:can i (?:carry|request|take|work)|am i allowed|am i eligible|"
    r"how do i|how does|how are|what is the|what are the|what happens|"
    r"when can i|when does|do full-time|are employees|how many days do|"
    r"how many days per|how many weeks|policy|policies)\b",
    re.IGNORECASE,
)

_POLICY_KEYWORDS_RE = re.compile(
    r"\b(?:leave|annual|sick|casual|parental|holiday|carry|vacation|pto|"
    r"remote|hybrid|work from home|wfh|office|anchor|stipend|core hours|"
    r"password|passphrase|mfa|sso|locked|sign in|account|compromis|"
    r"it support|service desk|laptop|software|access|equipment|peripheral|"
    r"ticket|outage|escalat|vpn|on-call|probation|notice|policy|policies)\b",
    re.IGNORECASE,
)

# Words that on their own do not make a question specific to one section. If a
# question has any non-generic content words, at least one of them must appear
# in the chosen section, otherwise the fake answerer declines (unanswerable).
_GENERIC_QUESTION_TOKENS = frozenset(
    """day week year time full employee work leave annual sick casual hybrid remote
    office policy password account sign reset it hr nova harbor lab company get need
    use make take give tell know ask help support per many much""".split()
)


def _stem(token: str) -> str:
    if token in _IRREGULAR_STEMS:
        return _IRREGULAR_STEMS[token]
    if len(token) > 4 and token.endswith(("ies", "ied")):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed") and not token.endswith("eed"):
        return token[:-2]
    return token


def content_tokens(text: str) -> list[str]:
    """Lowercase, stopword-filtered, lightly stemmed tokens."""
    tokens: list[str] = []
    for raw in _WORD_RE.findall((text or "").lower()):
        if raw in _STOPWORDS:
            continue
        tokens.append(_stem(raw))
    return tokens


def _extract_tag(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text or "", re.DOTALL)
    return match.group(1) if match else ""


def silence_wav(seconds: float = 0.05, sample_rate: int = 16000) -> bytes:
    """A tiny valid mono 16-bit PCM WAV file."""
    frames = int(seconds * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


class HashingEmbedder:
    """Deterministic bag-of-tokens hashing embedder (cosine-friendly, L2-normalised)."""

    def __init__(self, dims: int = 1024) -> None:
        self.dims = dims
        self.calls = 0
        self.embedded_texts = 0

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for token, count in Counter(content_tokens(text)).items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dims
            sign = 1.0 if (value >> 63) & 1 else -1.0
            vector[index] += sign * (1.0 + (count - 1) * 0.25)
        norm = sum(component * component for component in vector) ** 0.5
        if norm == 0:
            return vector
        return [component / norm for component in vector]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.embedded_texts += len(texts)
        return [self._embed_one(text) for text in texts]


def _rule_route(message: str) -> RouteDecision:
    text = (message or "").lower()
    if not text.strip():
        return RouteDecision(route="out_of_scope", reason="empty message")
    if detect_injection(message):
        return RouteDecision(
            route="out_of_scope", suspected_injection=True, reason="fake router: injection pattern"
        )
    has_personal_marker = bool(re.search(r"\b(?:my|me|mine|i|i'm|i've)\b", text)) or bool(
        re.search(r"\b[eE]\d{3}\b", message)
    )
    mentions_leave = bool(LEAVE_INTENT_RE.search(message))
    if (
        has_personal_marker
        and mentions_leave
        and not _POLICY_PHRASING_RE.search(message)
    ):
        return RouteDecision(route="employee", reason="fake router: personal leave lookup")
    if _POLICY_KEYWORDS_RE.search(message):
        return RouteDecision(route="policy", reason="fake router: policy keywords")
    return RouteDecision(route="out_of_scope", reason="fake router: no HR/IT policy topic")


def _fake_answer(user: str) -> PolicyAnswerDraft:
    question = _extract_tag(user, "question")
    evidence_raw = _extract_tag(user, "evidence")
    try:
        evidence: list[dict[str, Any]] = json.loads(evidence_raw) if evidence_raw else []
    except json.JSONDecodeError:
        evidence = []
    if not evidence:
        return PolicyAnswerDraft(answerable=False)

    question_tokens = set(content_tokens(question))
    if not question_tokens:
        return PolicyAnswerDraft(answerable=False)

    best_item: dict[str, Any] | None = None
    best_tokens: set[str] = set()
    best_overlap = 0
    for item in evidence:
        section_tokens = set(
            content_tokens(f"{item.get('title', '')} {item.get('text', '')}")
        )
        overlap = len(question_tokens & section_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_item = item
            best_tokens = section_tokens
    if best_item is None or best_overlap == 0:
        return PolicyAnswerDraft(answerable=False)

    focus_tokens = question_tokens - _GENERIC_QUESTION_TOKENS
    if focus_tokens and not (focus_tokens & best_tokens):
        # The question is about something (e.g. bereavement leave) that does
        # not appear in the matching section, so the fake declines.
        return PolicyAnswerDraft(answerable=False)

    body_lines = str(best_item.get("text", "")).splitlines()
    body = " ".join(line.strip() for line in body_lines[1:] if line.strip())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    answer = " ".join(sentences[:2]).strip()
    if not answer:
        return PolicyAnswerDraft(answerable=False)
    return PolicyAnswerDraft(
        answerable=True,
        answer=answer,
        citation_ids=[str(best_item.get("section_id", ""))],
    )


class FakeChatModel:
    """Keyword router + extractive answerer implementing :class:`ChatModel`."""

    def __init__(
        self,
        *,
        route_fn: Callable[[str], RouteDecision] | None = None,
        answer_fn: Callable[[str], PolicyAnswerDraft] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._route_fn = route_fn
        self._answer_fn = answer_fn
        self._error = error
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        *,
        system: str,
        user: str,
        output_model: type[TModel],
        max_output_tokens: int = 400,
    ) -> TModel:
        self.calls.append(
            {"system": system, "user": user, "output_model": output_model.__name__}
        )
        if self._error is not None:
            raise self._error
        if output_model is RouteDecision:
            message = extract_router_message(user)
            decision = self._route_fn(message) if self._route_fn else _rule_route(message)
            return decision  # type: ignore[return-value]
        if output_model is PolicyAnswerDraft:
            draft = self._answer_fn(user) if self._answer_fn else _fake_answer(user)
            return draft  # type: ignore[return-value]
        raise ProviderError("unsupported_output_model")


class FakeSTT:
    """Returns a configured transcript and records every call."""

    def __init__(self, transcript: str = "", *, error: Exception | None = None) -> None:
        self.transcript = transcript
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def transcribe(self, audio: bytes, *, filename: str, content_type: str) -> str:
        self.calls.append(
            {"size": len(audio), "filename": filename, "content_type": content_type}
        )
        if self.error is not None:
            raise self.error
        return self.transcript


class FakeTTS:
    """Records the exact text it was asked to speak; optionally returns WAV bytes."""

    def __init__(
        self,
        *,
        error: Exception | None = None,
        audio: SynthesizedAudio | None = None,
    ) -> None:
        self.error = error
        self.audio = audio or SynthesizedAudio(mime_type="audio/wav", data=silence_wav())
        self.texts: list[str] = []

    async def synthesize(self, text: str) -> SynthesizedAudio:
        self.texts.append(text)
        if self.error is not None:
            raise self.error
        return self.audio


class FailingSTT:
    def __init__(self, code: str = "stt_failed") -> None:
        self.code = code

    async def transcribe(self, audio: bytes, *, filename: str, content_type: str) -> str:
        raise STTError(self.code)


class FailingTTS:
    def __init__(self, code: str = "tts_failed") -> None:
        self.code = code

    async def synthesize(self, text: str) -> SynthesizedAudio:
        raise TTSError(self.code)


__all__ = [
    "FailingSTT",
    "FailingTTS",
    "FakeChatModel",
    "FakeSTT",
    "FakeTTS",
    "HashingEmbedder",
    "content_tokens",
    "silence_wav",
]
