"""Address keys: one spelling per place, so records from different systems meet.

Used by the build (geocoding the eras that have no coordinates against the
ones that do) and by the agents (locating a visitor's report). One function,
so the two can never disagree about what "the same address" means.
"""

from __future__ import annotations

import re

_SUFFIX = r"(?:AVE|ST|RD|DR|LN|CT|PL|BLVD|PKWY|WAY|CIR|TER|TRL|HWY|PIKE)"


def norm_address(addr: str | None) -> str | None:
    """'2044 MIDLAND AVE 4' and '2044 Midland Ave' -> '2044 MIDLAND AVE'.
    Unit designators and a bare trailing unit number after the street suffix
    are dropped; '&' intersections keep both streets."""
    if not addr:
        return None
    s = re.sub(r"\s+", " ", addr.upper()).strip()
    s = re.sub(r"\s*&\s*", " & ", s)
    s = re.sub(r"\s+(?:APT|UNIT|STE|SUITE|#)\s*\S+$", "", s)
    s = re.sub(rf"(\b{_SUFFIX}\b)\s+\d+[A-Z]?$", r"\1", s)
    return s or None


def split_number(key: str | None) -> tuple[int | None, str | None]:
    """'2044 MIDLAND AVE' -> (2044, 'MIDLAND AVE'); no house number -> (None, key)."""
    if not key:
        return None, None
    m = re.match(r"^(\d+)\s+(.+)$", key)
    return (int(m.group(1)), m.group(2)) if m else (None, key)
