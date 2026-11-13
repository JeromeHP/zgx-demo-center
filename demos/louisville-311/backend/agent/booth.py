"""The booth loop: the whole demo, hands-free, on repeat.

For a stand with nobody at the keyboard. Each cycle:
  1. replay a curated day (a sample of its real requests), hands-free:
     review items resolve on their countdown with the fail-safe decisions
  2. plan every crew program; each plan is approved on its own countdown
  3. send the partner packets and write the citizen notes (templates: the
     model's time goes to triage and planning)
  4. hold the finished day on screen, then move to the next day

Every cycle is a real run on the model -- nothing is pre-recorded -- so the
meters move and the numbers are this box's own. A visitor can still report
an issue at any time; it jumps the model queue. Errors are counted, the
cycle is abandoned, and the loop carries on with the next day.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time

from backend.agent import sessions as sessions_mod

logger = logging.getLogger("louisville-311.booth")

HOLD_S = 25.0             # the finished day stays on screen this long
PLAN_TIMEOUT_S = 900.0
TRIAGE_TIMEOUT_S = 900.0


class Booth:
    def __init__(self, mgr: "sessions_mod.SessionManager"):
        self.mgr = mgr
        self.task: asyncio.Task | None = None
        self.sample = 60
        self.cycles = 0
        self.errors: list[dict] = []
        self.started: float | None = None
        self.stage = "off"
        self.day: str | None = None
        self.last_cycle_s: float | None = None

    @property
    def on(self) -> bool:
        return self.task is not None and not self.task.done()

    def status(self) -> dict:
        return {"on": self.on, "stage": self.stage, "day": self.day, "cycles": self.cycles, "sample": self.sample,
                "errors": self.errors[-5:], "error_count": len(self.errors), "last_cycle_s": self.last_cycle_s,
                "running_s": round(time.time() - self.started, 1) if self.started and self.on else None}

    def start(self, sample: int = 60) -> None:
        if self.on:
            return
        self.sample, self.started, self.stage = max(10, min(200, int(sample))), time.time(), "starting"
        self.task = asyncio.create_task(self.run())

    def stop(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
        self.stage = "off"

    async def run(self) -> None:
        days = sessions_mod.REPLAY_DAYS
        try:
            while True:
                d = days[self.cycles % len(days)]
                self.day = d["day"]
                t0 = time.time()
                try:
                    await self.cycle(d["day"])
                    self.last_cycle_s = round(time.time() - t0, 1)
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 -- count it and carry on: the stand must not stop
                    logger.exception("booth cycle failed")
                    self.errors.append({"at": time.strftime("%H:%M:%S"), "day": d["day"], "error": str(e)[:300]})
                    await asyncio.sleep(5)
                self.cycles += 1
        except asyncio.CancelledError:
            self.stage = "off"
            raise

    async def cycle(self, day: str) -> None:
        mgr = self.mgr
        old = mgr.active()
        self.stage = "triage"
        s = mgr.create(mode="replay", day=dt.date.fromisoformat(day), sample=self.sample, hands_free=True)
        if old is not None:
            old.events.emit("booth_next", id=s.id)   # browsers following the booth switch over
            mgr.cancel(old)
        await asyncio.wait_for(asyncio.shield(mgr.tasks[s.id]), TRIAGE_TIMEOUT_S)
        if s.status != "triaged":
            raise RuntimeError(f"triage ended {s.status}: {s.error}")
        self.stage = "planning"
        pids = mgr.plan_all(s)
        deadline = time.time() + PLAN_TIMEOUT_S
        while True:   # each plan approves itself on its hands-free countdown
            states = [s.plans[p].status for p in pids]
            if all(x in ("approved", "failed", "cancelled") for x in states):
                break
            if time.time() > deadline:
                raise TimeoutError(f"plans not approved in {PLAN_TIMEOUT_S:.0f}s: {states}")
            await asyncio.sleep(1)
        failed = [p for p in pids if s.plans[p].status != "approved"]
        if failed:
            raise RuntimeError(f"{len(failed)} plan(s) did not finish: {failed}")
        self.stage = "notes"
        mgr.send_partners(s)
        for p in pids:
            for n in mgr.plan_notes(s, p, limit=3):
                s.events.emit("comms_ready", note=n)
        s.events.emit("booth_cycle", day=day, cycle=self.cycles + 1, plans=len(pids))
        self.stage = "hold"
        await asyncio.sleep(HOLD_S)
