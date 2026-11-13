"""Mask contact details in 311 free text before the model or the screen sees it.

The source is public data, but its `description` field is whatever a caller
or call-taker typed, and some of it carries phone numbers, email addresses,
licence plates and callers' names. Those are replaced at build time, so
neither the LLM nor the UI ever handles them.

Names are masked only where the text says it is giving one ("my name is",
"resident's name is", "caller's name is") or where a call-taker note names
staff ("assign to …", "spoke with …", "forwarded to …"). A general name regex masks street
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
# Staff names in call-taker notes: "assign to Jane Doe", "spoke with John and Mike".
# A capitalised department after the same verbs is kept.
_ORG_WORDS = {"Public", "Works", "Metro", "Parks", "Department", "Division", "MSD", "LMPD", "Police", "Fire",
              "Forestry", "Services", "Enforcement", "Solid", "Waste", "Code", "Animal", "Health", "Team", "Crew",
              "Supervisor", "Inspector", "Planning", "Zoning", "Urban", "APCD", "KYTC", "Louisville", "Engineering",
              "Traffic", "Housing", "Office", "Council", "Councilman", "Councilwoman", "Water", "Company"}
_STAFF = re.compile(r"(?i)(\b(?:assign(?:ed)?\s+to|spoke\s+(?:with|to)|forward(?:ed)?\s+to)\s+)"
                    r"(?-i:[A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?(?:\s+and\s+[A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?)?)")


def mask(text: str | None) -> tuple[str | None, int]:
    """Return (masked text, number of replacements)."""
    if not text:
        return text, 0
    text, n_mail = _EMAIL.subn("[email]", text)
    text, n_phone = _PHONE.subn("[phone]", text)
    text, n_plate = _PLATE.subn(lambda m: m.group(1) + "[plate]", text)
    text, n_name = _NAME.subn(lambda m: m.group(1) + "[name]", text)
    n_staff = 0

    def staff(m):
        nonlocal n_staff
        if set(m.group(0)[len(m.group(1)):].split()) & _ORG_WORDS:
            return m.group(0)  # "forwarded to Public Works" names a department, not a person
        n_staff += 1
        return m.group(1) + "[name]"

    text = _STAFF.sub(staff, text)
    return text, n_mail + n_phone + n_plate + n_name + n_staff
