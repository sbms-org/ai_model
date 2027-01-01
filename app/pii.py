"""Deterministic PII detection and redaction.

Training data is filtered: any review containing PII is dropped. Inference
input is redacted, and sentences containing redaction markers are excluded
from summaries so personal data is never echoed back.
"""

from __future__ import annotations

import re
from typing import List, Tuple

EMAIL_RE = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(
    r"(?i)(?:https?://[^\s<>\"']+|www\.[^\s<>\"']+|[a-z0-9-]+\.(?:com|net|org|io|et)(?:/[^\s<>\"']*)?)"
)
HANDLE_RE = re.compile(r"(?<![\w.])@[A-Za-z0-9_]{2,}")
# Candidate phone-like runs; only redacted when they contain >= 9 digits so
# ordinary dates and short numbers survive.
PHONE_CANDIDATE_RE = re.compile(r"(?<![\w])(?:\+?\d[\d\s().-]{6,}\d)(?![\w])")
# Long digit sequences (card/account/ID numbers).
LONG_DIGITS_RE = re.compile(r"(?<!\d)\d{9,}(?!\d)")

PLACEHOLDERS = {
    "email": "[email]",
    "url": "[url]",
    "handle": "[handle]",
    "phone": "[phone]",
}


def _redact(text: str) -> Tuple[str, List[str]]:
    kinds: List[str] = []

    def replace(kind: str, pattern: "re.Pattern[str]", value: str) -> str:
        def _sub(match: "re.Match[str]") -> str:
            if kind not in kinds:
                kinds.append(kind)
            return PLACEHOLDERS[kind]

        return pattern.sub(_sub, value)

    result = text
    result = replace("email", EMAIL_RE, result)
    result = replace("url", URL_RE, result)
    result = replace("handle", HANDLE_RE, result)

    phone_found = False

    def _phone_sub(match: "re.Match[str]") -> str:
        nonlocal phone_found
        candidate = match.group(0)
        if sum(char.isdigit() for char in candidate) >= 9:
            phone_found = True
            return PLACEHOLDERS["phone"]
        return candidate

    result = PHONE_CANDIDATE_RE.sub(_phone_sub, result)
    if phone_found and "phone" not in kinds:
        kinds.append("phone")

    def _digits_sub(match: "re.Match[str]") -> str:
        nonlocal phone_found
        if not phone_found and "phone" not in kinds:
            kinds.append("phone")
        return PLACEHOLDERS["phone"]

    result = LONG_DIGITS_RE.sub(_digits_sub, result)
    return result, kinds


def detect_pii(text: str) -> List[str]:
    """Return the PII kinds present in `text` in first-seen order."""
    if not text:
        return []
    _, kinds = _redact(text)
    return kinds


def redact_pii(text: str) -> str:
    """Replace PII with neutral placeholder tokens."""
    if not text:
        return ""
    redacted, _ = _redact(text)
    return redacted


def has_pii_placeholder(text: str) -> bool:
    return any(marker in text for marker in PLACEHOLDERS.values())
