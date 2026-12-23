"""PII redaction for reports (--redact).

Masks common personal data in model outputs before they land in a report
file that may be shared or committed: email addresses, Chinese mobile
numbers, Chinese resident ID numbers, and bank-card numbers. A few leading
and trailing characters are kept so cases stay debuggable. This is a
best-effort regex pass, not a compliance guarantee.
"""
from __future__ import annotations

import copy
import re
from dataclasses import replace
from typing import Any

from .core import CaseResult

_EMAIL = re.compile(r"([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_ID_CARD = re.compile(r"(?<!\d)(\d{6})\d{8}(\d{3}[\dXx])(?!\d)")
_BANK_CARD = re.compile(r"(?<!\d)(\d{4})[\d -]{8,14}(\d{4})(?!\d)")
_MOBILE = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")


def redact_text(text: str) -> str:
    """Mask emails, ID numbers, bank cards, and mobile numbers in text."""
    if not text:
        return text
    text = _EMAIL.sub(r"\1***\2", text)
    text = _ID_CARD.sub(r"\1********\2", text)
    text = _BANK_CARD.sub(r"\1 **** **** \2", text)
    text = _MOBILE.sub(r"\1****\2", text)
    return text


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: _redact_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(v) for v in value]
    return value


def redact_results(results: list[CaseResult]) -> list[CaseResult]:
    """Return copies of results with PII masked in output/error/checks."""
    redacted: list[CaseResult] = []
    for r in results:
        checks = [
            replace(c, detail=redact_text(c.detail)) for c in r.checks
        ]
        redacted.append(
            replace(
                r,
                output=redact_text(r.output),
                error=redact_text(r.error),
                checks=checks,
                tool_calls=_redact_value(copy.deepcopy(r.tool_calls)),
            )
        )
    return redacted
