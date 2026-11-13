"""Rules: the priority floor, and triage when the model is not used.

The playbook's default priority, raised by any hazard cue phrase found in the
description (the type's own cues and the global ones). Phrases are escaped and
matched on word boundaries -- a supervisor editing cues in the UI cannot write
a regex, so cannot write a slow one.

Rules alone triage the backlog (tens of thousands of requests), requests with
no usable description, and everything when the model is down. The LLM may
RAISE a priority above the floor; lowering it below the floor sends the
request to review.
"""

from __future__ import annotations

import re
from functools import lru_cache

from backend.dispatch.model import PRIORITY_RANK
from backend.playbooks import PinnedPlaybooks, Playbook


@lru_cache(maxsize=4096)
def _phrase(p: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(p.strip().lower()) + r"(?!\w)")


def matched_cues(desc: str | None, pb: Playbook | None, pins: PinnedPlaybooks) -> dict[str, list[str]]:
    if not desc:
        return {}
    text = desc.lower()
    out: dict[str, list[str]] = {}
    for level in ("P1", "P2"):
        phrases = list(pins.global_cues.get(level, ())) + list((pb.cues.get(level, ()) if pb else ()))
        hits = [p for p in phrases if _phrase(p).search(text)]
        if hits:
            out[level] = hits
    return out


def floor(desc: str | None, pb: Playbook | None, pins: PinnedPlaybooks) -> tuple[str, list[str]]:
    """(priority floor, the cue phrases that set it)."""
    base = pb.default_priority if pb else "P3"
    cues = matched_cues(desc, pb, pins)
    for level in ("P1", "P2"):
        if cues.get(level) and PRIORITY_RANK[level] < PRIORITY_RANK[base]:
            return level, cues[level]
    return base, cues.get("P1", []) + cues.get("P2", [])


def higher(a: str, b: str) -> str:
    return a if PRIORITY_RANK[a] <= PRIORITY_RANK[b] else b
