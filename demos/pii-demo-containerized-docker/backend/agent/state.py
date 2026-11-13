"""State of one redaction run. Lives in memory only; see agent/events.py."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field

from backend.agent.events import EventLog
from backend.documents import Document, Output
from backend.spans import REVIEW, SpanSet, hidden_ranges, still_covers


class Cancelled(Exception):
    pass


@dataclass
class RunState:
    doc: Document
    requested_policy: str = "auto"          # "auto" or a policy id
    label_mode: bool = False                # True: "[NAME]" overlays; False: black boxes
    review_mode: str = "pause"              # pause | auto
    scenario_id: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    events: EventLog = field(default_factory=EventLog)
    spans: SpanSet = None
    policy: object = None
    plan: dict = field(default_factory=dict)
    status: str = "queued"                  # queued running review finishing done failed cancelled
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None

    # what the finish gate checks
    rules_done: bool = False
    ner_labels: list[str] | None = None
    ner_note: str = ""
    context_scans: int = 0
    visual_pages_done: set[int] = field(default_factory=set)
    verify_passes: int = 0
    verified_hidden: list | None = None     # hidden ranges the last clean verify saw
    review_rounds: int = 0

    summary: str = ""
    fallback: str = ""
    error: str = ""
    output: Output | None = None
    residual: list[str] = field(default_factory=list)
    report: dict | None = None
    agreement: dict = field(default_factory=lambda: {"agreed": 0, "overridden": 0, "added": 0})
    tokens_before: dict = field(default_factory=dict)
    tokens_after: dict = field(default_factory=dict)
    model_info: dict = field(default_factory=dict)
    cancelled: bool = False
    review_event: asyncio.Event = field(default_factory=asyncio.Event)
    _steps: int = 0

    def __post_init__(self):
        if self.spans is None:
            self.spans = SpanSet(self.doc.text)

    def next_step_id(self) -> str:
        self._steps += 1
        return f"st{self._steps}"

    def check_cancel(self):
        if self.cancelled:
            raise Cancelled()

    @property
    def pending_review(self) -> list:
        return self.spans.with_status(REVIEW)

    @property
    def verified(self) -> bool:
        return self.verified_hidden is not None and still_covers(hidden_ranges(self.spans), self.verified_hidden)

    def mark_verified(self):
        self.verified_hidden = hidden_ranges(self.spans)

    def snapshot(self) -> dict:
        tokens = None
        if self.tokens_before and self.tokens_after:
            tokens = {k: (self.tokens_after.get(k) or 0) - (self.tokens_before.get(k) or 0)
                      for k in ("prompt_tokens", "completion_tokens", "total_tokens", "requests")}
        return {
            "id": self.id, "status": self.status, "scenario_id": self.scenario_id,
            "document": self.doc.summary(), "requested_policy": self.requested_policy,
            "policy": self.policy.to_dict() if self.policy else None, "plan": self.plan,
            "label_mode": self.label_mode, "review_mode": self.review_mode,
            "spans": [s.to_dict() for s in self.spans], "pending_review": len(self.pending_review),
            "summary": self.summary, "fallback": self.fallback, "error": self.error,
            "residual": self.residual, "agreement": self.agreement, "tokens": tokens,
            "elapsed_s": round((self.finished or time.time()) - self.started, 1) if self.started else None,
            "output": {"filename": self.output.filename, "media_type": self.output.media_type} if self.output else None,
            "last_seq": self.events.seq,
        }
