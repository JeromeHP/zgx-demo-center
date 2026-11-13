"""
Findings: one Span per thing that might be redacted, and the rules for how a
span's status is decided.

The safety floor lives here, not in a prompt, so no model output can talk its
way past it:

  - every detector hit starts as REDACT, unless the policy marks its category
    as a judgement call (REVIEW) or the detector itself was unsure (REVIEW);
  - the agent may raise anything to REDACT, but a KEEP from the agent only
    sticks when the policy already keeps that category -- otherwise it lands in
    REVIEW with the agent's recommendation attached;
  - only a human can turn a REDACT/REVIEW span into KEEP.

Same idea as vehicle-inspection's "only an explicit NONE clears": the model can
add caution, never remove it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable


REDACT, REVIEW, KEEP = "redact", "review", "keep"
_STRENGTH = {KEEP: 0, REVIEW: 1, REDACT: 2}

# Below this, a span found by a single statistical detector goes to a human
# instead of being redacted on the detector's word alone.
LOW_CONFIDENCE = 0.6

# Category precedence when two overlapping spans disagree. The more specific
# identifier wins the label; the extent is always the union (see SpanSet.add).
_PRIORITY = [
    "SSN", "CREDIT_CARD", "NPI", "MRN", "HEALTH_PLAN", "PASSPORT", "DRIVERS_LICENSE",
    "ACCOUNT", "ROUTING", "GOV_ID", "STUDENT_ID", "EMPLOYEE_ID", "CASE_NUMBER", "LICENSE",
    "BADGE", "VEHICLE_ID", "DEVICE_ID", "EMAIL", "URL", "IP", "PHONE", "DOB", "AGE", "DATE",
    "ADDRESS", "ZIP", "PERSON", "LOCATION", "SPECIAL", "SECRET", "RECORD_ID", "ORGANIZATION",
    "STATE", "COUNTRY", "QUASI",
]
_RANK = {c: i for i, c in enumerate(_PRIORITY)}


@dataclass
class Span:
    start: int
    end: int
    text: str
    category: str
    source: str                  # rules | ner | llm | verify | propagation | vision | human
    confidence: float = 1.0
    detail: str = ""             # e.g. the rule or NER label that fired
    id: str = ""
    status: str = REDACT
    decided_by: str = "auto"     # auto | agent | human | policy
    reason: str = ""
    recommendation: str = ""     # what the agent suggested when it sent this to review
    rule: str = ""               # policy citation for this category
    sources: list[dict] = field(default_factory=list)
    boxes: list[dict] = field(default_factory=list)   # [{page, x0, y0, x1, y1}] normalised 0-1
    page: int | None = None
    note: str = ""               # reviewer's note

    def __post_init__(self):
        if not self.sources:
            self.sources = [{"source": self.source, "detail": self.detail, "confidence": round(self.confidence, 3)}]

    @property
    def visual(self) -> bool:
        """A page region with no text offsets (vision findings). A TEXT span
        the agent labels SIGNATURE -- OCR'd scribble -- is still text, and is
        redacted by its offsets like any other."""
        return self.start < 0

    @property
    def source_names(self) -> list[str]:
        return sorted({s["source"] for s in self.sources})

    def to_dict(self) -> dict:
        return {
            "id": self.id, "start": self.start, "end": self.end, "text": self.text,
            "category": self.category, "sources": self.sources, "source_names": self.source_names,
            "confidence": round(self.confidence, 3), "status": self.status, "decided_by": self.decided_by,
            "reason": self.reason, "recommendation": self.recommendation, "rule": self.rule,
            "boxes": self.boxes, "page": self.page, "note": self.note, "visual": self.visual,
        }


def route(span: Span, policy) -> str:
    """Initial status for a freshly detected span. `policy` may be None before
    the agent has picked one, in which case everything is REDACT (fail closed)."""
    if span.visual:
        return REVIEW
    action = policy.action(span.category) if policy else REDACT
    if action == KEEP:
        # A detector hit in a category the policy keeps (e.g. a US state under
        # HIPAA) is kept automatically -- that is the policy's call, not the
        # model's.
        return KEEP
    if action == REVIEW:
        return REVIEW
    if span.source in ("ner",) and len(span.sources) == 1 and span.confidence < LOW_CONFIDENCE:
        return REVIEW
    return REDACT


class SpanSet:
    """All findings for one document. `version` bumps on every change so the
    agent's finish gate can tell whether verify() saw the latest state."""

    def __init__(self, text: str):
        self.text = text
        self._spans: dict[str, Span] = {}
        self._n = 0
        self.version = 0

    # -- reading -------------------------------------------------------------

    def __iter__(self):
        return iter(sorted(self._spans.values(), key=lambda s: (s.start if s.start >= 0 else 10**9, s.id)))

    def __len__(self):
        return len(self._spans)

    def get(self, sid: str) -> Span | None:
        return self._spans.get(sid)

    def with_status(self, *statuses: str) -> list[Span]:
        return [s for s in self if s.status in statuses]

    def redaction_targets(self) -> list[str]:
        """Unique texts to remove from the output, longest first so a short
        match can never clobber part of a longer overlapping one."""
        texts = {s.text for s in self if s.status == REDACT and not s.visual and s.text.strip()}
        return sorted(texts, key=len, reverse=True)

    # -- writing -------------------------------------------------------------

    def _touch(self):
        self.version += 1

    def add(self, span: Span, policy=None) -> tuple[Span, bool]:
        """Add a detection, merging into any overlapping span. Returns
        (stored span, created). A merge never weakens a status."""
        if span.visual or span.start < 0:
            self._n += 1
            span.id = f"s{self._n}"
            span.status = route(span, policy)
            self._spans[span.id] = span
            self._touch()
            return span, True

        overlapping = [s for s in self._spans.values()
                       if not s.visual and s.start < span.end and span.start < s.end]
        if not overlapping:
            self._n += 1
            span.id = f"s{self._n}"
            span.status = route(span, policy)
            if policy:
                span.rule = policy.rule(span.category)
            self._spans[span.id] = span
            self._touch()
            return span, True

        keep = min(overlapping, key=lambda s: int(s.id[1:]))
        before = (keep.start, keep.end, keep.category, keep.status, len(keep.sources))
        for other in [span] + [s for s in overlapping if s is not keep]:
            keep.start = min(keep.start, other.start)
            keep.end = max(keep.end, other.end)
            for src in other.sources:
                if src not in keep.sources:
                    keep.sources.append(src)
            keep.confidence = max(keep.confidence, other.confidence)
            if _RANK.get(other.category, 99) < _RANK.get(keep.category, 99):
                keep.category = other.category
            if other is not span:
                if _STRENGTH[other.status] > _STRENGTH[keep.status]:
                    keep.status = other.status
                del self._spans[other.id]
        keep.text = self.text[keep.start:keep.end]
        # A second independent source can lift a low-confidence REVIEW to
        # REDACT; it never lowers anything.
        if keep.decided_by == "auto":
            fresh = route(keep, policy)
            if _STRENGTH[fresh] > _STRENGTH[keep.status]:
                keep.status = fresh
        if policy:
            keep.rule = policy.rule(keep.category)
        if (keep.start, keep.end, keep.category, keep.status, len(keep.sources)) != before:
            self._touch()
        return keep, False

    def set_status(self, sid: str, status: str, by: str, reason: str = "", note: str = "") -> Span:
        s = self._spans[sid]
        s.status, s.decided_by = status, by
        if reason:
            s.reason = reason
        if note:
            s.note = note
        self._touch()
        return s

    def restamp(self, policy) -> None:
        """Re-route undecided spans after the policy changes (e.g. set_plan
        picked one after the rules already ran)."""
        for s in self._spans.values():
            if s.decided_by == "auto":
                s.status = route(s, policy)
            s.rule = policy.rule(s.category)
        self._touch()


# -- what is hidden ------------------------------------------------------------

def hidden_ranges(spans: SpanSet) -> list[tuple[int, int]]:
    """Merged character ranges that would not be readable in the output
    (REDACT, plus REVIEW, which fails closed)."""
    rs = sorted((s.start, s.end) for s in spans if not s.visual and s.status in (REDACT, REVIEW))
    out: list[list[int]] = []
    for a, b in rs:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def still_covers(now: list[tuple[int, int]], then: list[tuple[int, int]]) -> bool:
    """True if every character hidden `then` is still hidden `now`. Hiding MORE
    text after a verify cannot create a leak, so it does not make the verify
    stale; un-hiding anything does."""
    i = 0
    for a, b in then:
        while i < len(now) and now[i][1] <= a:
            i += 1
        if i >= len(now) or not (now[i][0] <= a and b <= now[i][1]):
            return False
    return True


# -- name propagation ---------------------------------------------------------

_TITLES = {"dr", "mr", "mrs", "ms", "miss", "mx", "sgt", "officer", "det", "lt", "capt", "prof",
           "md", "phd", "rn", "jr", "sr", "ii", "iii", "dds", "do", "esq"}
# Given names that are also ordinary words: propagating them blind would black
# out "will", "grace" and "may" across the document, so they go to a human.
_AMBIGUOUS_GIVEN = {"will", "grace", "may", "june", "april", "hope", "faith", "joy", "mark", "bill",
                    "rose", "dawn", "summer", "art", "pat", "sue", "jack", "frank", "ray", "lee",
                    "dean", "chase", "hunter", "max", "rich", "drew", "page", "gene", "sky", "ivy"}


def name_parts(full: str) -> tuple[list[str], str | None]:
    """('Dr. Rajesh Krishnamurthy') -> (['Rajesh'], 'Krishnamurthy').
    Hyphenated surnames contribute each half too."""
    words = [w.strip(".,;:()'\"") for w in full.split()]
    words = [w for w in words if w and w.lower().rstrip(".") not in _TITLES]
    words = [w for w in words if len(w.rstrip(".")) > 1]          # drop initials
    if len(words) < 2:
        return [], None
    surname = words[-1]
    given = words[:-1]
    return given, surname


def propagation_candidates(spans: SpanSet) -> list[Span]:
    """Standalone mentions of a redacted person's surname or given name that no
    span covers yet -- 'Mrs. Marchetti' two paragraphs after the full name."""
    text = spans.text
    covered = [(s.start, s.end) for s in spans if not s.visual]
    seen: set[tuple[int, int]] = set()
    out: list[Span] = []

    def free(a: int, b: int) -> bool:
        return not any(s < b and a < e for s, e in covered) and (a, b) not in seen

    for p in spans.with_status(REDACT):
        if p.category != "PERSON" or p.visual:
            continue
        given, surname = name_parts(p.text)
        if not surname:
            continue
        parts: list[tuple[str, str]] = []
        for piece in re.split(r"-", surname):
            if len(piece) >= 3:
                parts.append((piece, "surname"))
        if "-" in surname:
            parts.append((surname, "surname"))
        for g in given:
            if len(g) >= 3:
                parts.append((g, "given"))
        for word, kind in parts:
            variants = {word, word.upper()} if len(word) >= 5 else {word}
            for v in variants:
                for m in re.finditer(r"(?<![\w@.])" + re.escape(v) + r"(?![\w@])", text):
                    a, b = m.start(), m.end()
                    if not free(a, b):
                        continue
                    seen.add((a, b))
                    ambiguous = kind == "given" and word.lower() in _AMBIGUOUS_GIVEN
                    sp = Span(a, b, text[a:b], "PERSON", "propagation",
                              confidence=0.8 if ambiguous else 0.95,
                              detail=f"{kind} of {p.text}")
                    if ambiguous:
                        sp.status = REVIEW
                        sp.recommendation = REDACT
                        sp.reason = f"'{word}' is also an ordinary word; confirm it refers to {p.text}"
                    out.append(sp)
    return out


def apply_propagation(spans: SpanSet, policy) -> list[Span]:
    added = []
    for cand in propagation_candidates(spans):
        forced = cand.status if cand.status == REVIEW else None
        stored, created = spans.add(cand, policy)
        if created:
            if forced:
                stored.status = forced
                stored.recommendation, stored.reason = cand.recommendation, cand.reason
            added.append(stored)
    return added


def find_all(text: str, needle: str, *, ignore_case: bool = False) -> Iterable[tuple[int, int]]:
    """Every occurrence of `needle`, as (start, end). Used to pin LLM findings,
    which come back as strings, onto real offsets."""
    if not needle or not needle.strip():
        return []
    flags = re.IGNORECASE if ignore_case else 0
    return [(m.start(), m.end()) for m in re.finditer(re.escape(needle), text, flags)]
