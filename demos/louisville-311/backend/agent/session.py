"""One dispatcher session: a replayed day, or the live backlog.

Lives in memory (like PII's RunState). Holds every work item the session
knows about, the truth only the scorer may read, the event log the browser
streams, and the review queue. Planning state (2C) hangs off `plans`.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import time
import uuid
from dataclasses import dataclass, field

from backend.agent.dedupe import OpenIndex
from backend.agent.events import EventLog
from backend.agent.world import Truth, WorkItem
from backend.playbooks import PinnedPlaybooks


class Cancelled(Exception):
    pass


@dataclass
class Session:
    mode: str                                   # replay | live
    pins: PinnedPlaybooks
    day: dt.date | None = None                  # replay day; live: the as-of date
    sample: int | None = None                   # replay: how many of the day's requests
    hands_free: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    events: EventLog = field(default_factory=EventLog)
    items: dict[str, WorkItem] = field(default_factory=dict)
    arrivals: list[str] = field(default_factory=list)     # replay stream order (refs)
    backlog: list[str] = field(default_factory=list)      # open work known at the start (refs)
    truth: dict[str, Truth] = field(default_factory=dict)  # by ref -- scorer only
    index: OpenIndex = field(default_factory=OpenIndex)
    status: str = "created"                     # created loading running paused triaged planning done cancelled failed
    processed: int = 0
    llm_items: int = 0
    rules_items: int = 0
    batches: list[dict] = field(default_factory=list)
    model_down: str = ""
    score: dict = field(default_factory=dict)
    plans: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)          # per-type close times citizen notes may quote (live only)
    visitors: int = 0
    cancelled: bool = False
    running: asyncio.Event = field(default_factory=asyncio.Event)
    review_timers: dict[str, asyncio.Task] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str = ""

    def __post_init__(self):
        self.running.set()

    def check_cancel(self):
        if self.cancelled:
            raise Cancelled()

    async def wait_running(self):
        await self.running.wait()
        self.check_cancel()

    def by_state(self, state: str) -> list[WorkItem]:
        return [self.items[r] for r in self.arrivals if self.items[r].state == state]

    @property
    def pending_review(self) -> list[WorkItem]:
        return self.by_state("review")

    def snapshot(self) -> dict:
        lanes = {}
        for r in self.arrivals:
            it = self.items[r]
            if it.state != "new":
                lanes.setdefault(it.state, []).append(r)
        return {
            "id": self.id, "mode": self.mode, "day": self.day.isoformat() if self.day else None,
            "sample": self.sample, "hands_free": self.hands_free, "status": self.status,
            "playbook_version": self.pins.version, "arrivals": len(self.arrivals), "processed": self.processed,
            "backlog": len(self.backlog), "llm_items": self.llm_items, "rules_items": self.rules_items,
            "model_down": self.model_down, "score": self.score, "error": self.error,
            "items": [self.items[r].public(hide_type=self.items[r].blind and self.items[r].state == "new")
                      for r in self.arrivals],
            "lanes": {k: len(v) for k, v in lanes.items()},
            "plans": {k: v.summary() if hasattr(v, "summary") else v for k, v in self.plans.items()},
            "elapsed_s": round((self.finished or time.time()) - self.started, 1) if self.started else None,
            "last_seq": self.events.seq,
        }
