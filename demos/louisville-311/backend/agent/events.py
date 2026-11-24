"""
Per-session event log, streamed to the browser over SSE. Copied from
pii-demo-containerized-docker/backend/agent/events.py.

Every event gets a monotonically increasing `seq`, and the full history stays
in memory for the life of the run, so a browser that reconnects (laptop lid,
flaky booth Wi-Fi) sends Last-Event-ID and gets exactly what it missed -- the
same contract as grant-machine/app/events.py, minus the events.jsonl on disk:
sessions live in memory; only supervisor decisions go to runtime/audit.jsonl.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator, Callable

logger = logging.getLogger("louisville-311.events")

KEEPALIVE_S = 15.0
TERMINAL = "session_finished"


class EventLog:
    def __init__(self):
        self.history: list[dict] = []
        self.seq = 0
        self.closed = False
        self._subs: set[asyncio.Queue] = set()
        # Synchronous observers (the booth's recorder). A failing listener is logged and
        # dropped: recording must never break the session it records.
        self.listeners: list[Callable[[dict], None]] = []

    def emit(self, type_: str, **data) -> dict:
        self.seq += 1
        ev = {"seq": self.seq, "ts": round(time.time(), 3), "type": type_, "data": data}
        self.history.append(ev)
        for q in list(self._subs):
            q.put_nowait(ev)
        for fn in list(self.listeners):
            try:
                fn(ev)
            except Exception:  # noqa: BLE001
                logger.exception("event listener failed; detaching it")
                self.listeners.remove(fn)
        if type_ == TERMINAL:
            self.closed = True
        return ev

    async def stream(self, after: int = 0) -> AsyncIterator[dict | None]:
        """History after `after`, then live events. Yields None every
        KEEPALIVE_S of silence so the SSE route can send a comment line and
        proxies don't drop the connection mid-review."""
        q: asyncio.Queue = asyncio.Queue()
        self._subs.add(q)           # subscribe first, so nothing emitted during replay is lost
        try:
            last = after
            for ev in list(self.history):
                if ev["seq"] > last:
                    last = ev["seq"]
                    yield ev
                    if ev["type"] == TERMINAL:
                        return
            if self.closed:
                return
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), KEEPALIVE_S)
                except asyncio.TimeoutError:
                    yield None
                    continue
                if ev["seq"] <= last:
                    continue
                last = ev["seq"]
                yield ev
                if ev["type"] == TERMINAL:
                    return
        finally:
            self._subs.discard(q)
