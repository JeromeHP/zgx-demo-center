"""Louisville 311: the one-model lane serves by priority, FIFO within a level,
and never leaks its slot when a waiter or the holder is cancelled."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

(lane_mod,) = load("backend.lane")
Lane = lane_mod.Lane


def test_priority_then_fifo():
    async def go():
        lane, order = Lane(), []
        gate = asyncio.Event()

        async def holder():
            async with lane.slot(Lane.BACKGROUND):
                await gate.wait()

        async def job(name, pri):
            async with lane.slot(pri):
                order.append(name)

        h = asyncio.create_task(holder())
        await asyncio.sleep(0)
        tasks = [asyncio.create_task(job(n, p)) for n, p in
                 [("bg1", Lane.BACKGROUND), ("triage1", Lane.TRIAGE), ("research", Lane.RESEARCH),
                  ("triage2", Lane.TRIAGE), ("plan", Lane.PLAN_CLICKED)]]
        await asyncio.sleep(0)
        assert lane.busy and lane.waiting == 5
        gate.set()
        await asyncio.gather(h, *tasks)
        assert order == ["research", "plan", "triage1", "triage2", "bg1"]
        assert not lane.busy and lane.waiting == 0
    asyncio.run(go())


def test_cancelled_waiter_and_cancelled_holder_release_the_slot():
    async def go():
        lane = Lane()
        started = asyncio.Event()

        async def hold_forever():
            async with lane.slot(Lane.TRIAGE):
                started.set()
                await asyncio.sleep(3600)

        holder = asyncio.create_task(hold_forever())
        await started.wait()
        waiter = asyncio.create_task(lane._acquire(Lane.RESEARCH))
        await asyncio.sleep(0)
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        holder.cancel()
        await asyncio.gather(holder, return_exceptions=True)
        assert not lane.busy
        async with lane.slot(Lane.RESEARCH):   # would hang if the slot leaked
            pass
    asyncio.run(asyncio.wait_for(go(), 5))


def test_gated_wraps_a_chat_callable():
    async def go():
        lane, seen = Lane(), []

        async def chat(x):
            seen.append(lane.busy)
            return x * 2

        assert await lane_mod.gated(chat, lane, Lane.TRIAGE)(21) == 42
        assert seen == [True] and not lane.busy
    asyncio.run(go())
