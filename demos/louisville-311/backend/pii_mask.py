"""Mask contact details in 311 free text before the model or the screen sees it.

The source is public data, but its `description` field is whatever a caller
or call-taker typed, and some of it carries phone numbers and email
addresses. Those are replaced at build time, so neither the LLM nor the UI
ever handles them. Names are deliberately NOT guessed at here: a regex for
names masks street names ("Lee", "Taylor Blvd") far more often than people.
Phase 3 extends this (plates, "my name is ..." patterns) with measured rates.
"""

from __future__ import annotations

import re

# 502-555-1212, (502) 555-1212, 502.555.1212, 502 555 1212, +1 502 555 1212.
# The lookarounds stop it eating part of a longer digit run (an SR number).
_PHONE = re.compile(r"(?<![\d-])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?![\d-])")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def mask(text: str | None) -> tuple[str | None, int]:
    """Return (masked text, number of replacements)."""
    if not text:
        return text, 0
    text, n_mail = _EMAIL.subn("[email]", text)
    text, n_phone = _PHONE.subn("[phone]", text)
    return text, n_mail + n_phone
