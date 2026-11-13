"""Mask contact details in 311 free text before the model or the screen sees it.

The source is public data, but its `description` field is whatever a caller
or call-taker typed, and some of it carries phone numbers, email addresses,
licence plates and callers' names. Those are replaced at build time, so
neither the LLM nor the UI ever handles them.

Names are masked only where the text says it is giving one ("my name is",
"resident's name is", "caller's name is"). A general name regex masks street
names ("Lee", "Taylor Blvd") far more often than people, so it is not tried.
Plates likewise only after a plate word ("lic", "license plate", "LP#", "tag").
"""

from __future__ import annotations

import re

# 502-555-1212, (502) 555-1212, 502.555.1212, 502 555 1212, +1 502 555 1212.
# The lookarounds stop it eating part of a longer digit run (an SR number).
_PHONE = re.compile(r"(?<![\d-])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?![\d-])")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# "KY lic ABE343", "license plate # 1AB 234", "LP#099-ABC", "tag: XYZ123". The
# value must contain a digit, so "tag on it" or "lic agent" is left alone.
_PLATE = re.compile(
    r"(?i)\b((?:ky\s*)?(?:lic(?:ense)?(?:\s*plate)?|lp|plate|tag)\s*(?:#|no\.?|number)?\s*:?\s*)"
    r"(?=[A-Z0-9-]*\d)[A-Z0-9]{2,4}[- ]?[A-Z0-9]{1,4}\b")
# "my name is Jane Doe", "Resident's name is John Tucker". Up to three
# capitalised words after the phrase.
_NAME = re.compile(r"(?i)(\b(?:my|his|her|their|caller'?s|resident'?s|citizen'?s|tenant'?s|owner'?s)\s+name\s+is\s+)"
                   r"(?-i:[A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+){0,2})")


def mask(text: str | None) -> tuple[str | None, int]:
    """Return (masked text, number of replacements)."""
    if not text:
        return text, 0
    text, n_mail = _EMAIL.subn("[email]", text)
    text, n_phone = _PHONE.subn("[phone]", text)
    text, n_plate = _PLATE.subn(lambda m: m.group(1) + "[plate]", text)
    text, n_name = _NAME.subn(lambda m: m.group(1) + "[name]", text)
    return text, n_mail + n_phone + n_plate + n_name
