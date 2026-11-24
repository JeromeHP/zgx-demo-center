"""One model lane, with priorities.

Ollama on the GB10 serves one request at a time: the vehicle demo measured
four concurrent inspections at 1.1x the speed of sequential
(automotive-vehicle-inspection/backend/lane.py:11-15), so parallel calls here
would only reorder the queue. Its answer was one asyncio.Lock. This keeps
the one-at-a-time rule but makes the queue ordered by priority, FIFO within a
level, so a person who clicks something never waits behind a whole replay:

    0  RESEARCH / VISITOR   someone is watching a spinner
    1  PLAN_CLICKED         the plan a supervisor asked for
    2  TRIAGE               the replay or live triage stream
    3  BACKGROUND           "plan all" programs, comms polish

Non-preemptive: a call already running finishes. Cancelling a waiter (task
cancel) removes it from the queue; cancelling the holder releases the slot.

    async with lane.slot(Lane.TRIAGE):
        await chat(...)
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
from contextlib import asynccontextmanager


class Lane:
    RESEARCH = 0
    VISITOR = 0
    PLAN_CLICKED = 1
    TRIAGE = 2
    BACKGROUND = 3

    def __init__(self):
        self._busy = False
        self._heap: list[tuple[int, int, asyncio.Future]] = []
        self._order = itertools.count()
        self.served = 0

    @property
    def waiting(self) -> int:
        return sum(1 for *_, f in self._heap if not f.done())

    @property
    def busy(self) -> bool:
        return self._busy

    async def _acquire(self, priority: int) -> None:
        if not self._busy and not self.waiting:
            self._busy = True
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (priority, next(self._order), fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                # We were handed the slot in the same tick we were cancelled:
                # pass it on rather than leaking it.
                self._release()
            raise

    def _release(self) -> None:
        while self._heap:
            _, _, fut = heapq.heappop(self._heap)
            if not fut.done():
                fut.set_result(True)  # ownership passes straight to the next waiter
                return
        self._busy = False

    @asynccontextmanager
    async def slot(self, priority: int = BACKGROUND):
        await self._acquire(priority)
        try:
            yield
        finally:
            self.served += 1
            self._release()


def gated(chat, lane: "Lane", priority: int):
    """Wrap an OllamaChat-style callable so every call waits for the lane."""
    async def call(*args, **kwargs):
        async with lane.slot(priority):
            return await chat(*args, **kwargs)
    return call
