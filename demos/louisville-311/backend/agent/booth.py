"""The booth loop: the whole demo, hands-free, on repeat.

For a stand with nobody at the keyboard. Each cycle:
  1. replay a curated day (a sample of its real requests), hands-free:
     review items resolve on their countdown with the fail-safe decisions
  2. plan every crew program; each plan is approved on its own countdown
  3. send the partner packets and write the citizen notes (templates: the
     model's time goes to triage and planning)
  4. hold the finished day on screen, then move to the next day

A live cycle is a real run on the model -- the meters move and the numbers are
this box's own -- and it is recorded (recording.py). `source` decides what runs:

  live      always the model (if it is down: rules triage and fixed-pipeline
            plans, labelled, as before)
  recorded  play the newest recording of the day, bannered as a recording
  auto      live when the model answers a one-token probe at the start of the
            cycle; otherwise the recording, and live again as soon as it answers

A visitor can still report an issue during a live cycle; it jumps the model
queue. Errors are counted, the cycle is abandoned, and the loop carries on.
Every timing is an environment knob, so a slower box (the AMD run) can be tuned
without a code change.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import time

from backend import llm
from backend.agent import sessions as sessions_mod
from backend.agent.recording import PlaybackSession, Recorder, RecordingStore

logger = logging.getLogger("louisville-311.booth")

HOLD_S = float(os.environ.get("BOOTH_HOLD_S", "25"))                  # the finished day stays on screen
PLAN_TIMEOUT_S = float(os.environ.get("BOOTH_PLAN_TIMEOUT_S", "900"))
TRIAGE_TIMEOUT_S = float(os.environ.get("BOOTH_TRIAGE_TIMEOUT_S", "900"))
DEFAULT_SAMPLE = int(os.environ.get("BOOTH_SAMPLE", "60"))
SOURCES = ("auto", "live", "recorded")


class Booth:
    def __init__(self, mgr: "sessions_mod.SessionManager", recordings: RecordingStore | None = None, probe=None,
                 hardware=None):
        self.mgr = mgr
        self.recordings = recordings
        self.probe = probe or llm.probe_model        # async () -> (ok, reason)
        self.hardware = hardware                     # async () -> dict, for the recording header
        self.task: asyncio.Task | None = None
        self.sample = DEFAULT_SAMPLE
        self.source = "auto"
        self.cycles = 0
        self.errors: list[dict] = []
        self.started: float | None = None
        self.stage = "off"
        self.day: str | None = None
        self.last_cycle_s: float | None = None
        self.playing: str | None = None              # live | recorded, for the cycle on screen
        self.recording: dict | None = None           # header of the recording on screen
        self.probe_note = ""
        self.recorded_cycles = self.live_cycles = 0
        self.last_saved: str | None = None

    @property
    def on(self) -> bool:
        return self.task is not None and not self.task.done()

    def status(self) -> dict:
        return {"on": self.on, "stage": self.stage, "day": self.day, "cycles": self.cycles, "sample": self.sample,
                "source": self.source, "playing": self.playing, "recording": self.recording,
                "probe": self.probe_note, "live_cycles": self.live_cycles, "recorded_cycles": self.recorded_cycles,
                "last_saved": self.last_saved,
                "recordings": self.recordings.available() if self.recordings else [],
                "errors": self.errors[-5:], "error_count": len(self.errors), "last_cycle_s": self.last_cycle_s,
                "running_s": round(time.time() - self.started, 1) if self.started and self.on else None}

    def start(self, sample: int | None = None, source: str | None = None) -> None:
        if source is not None:
            self.set_source(source)
        if self.on:
            return
        self.sample = max(10, min(200, int(sample if sample is not None else DEFAULT_SAMPLE)))
        self.started, self.stage = time.time(), "starting"
        self.task = asyncio.create_task(self.run())

    def set_source(self, source: str) -> None:
        if source not in SOURCES:
            raise ValueError(f"source must be one of {', '.join(SOURCES)}")
        self.source = source      # takes effect at the next cycle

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
                    rec = await self._choose(d["day"])
                    if rec is not None:
                        await self.play(rec)
                    else:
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

    async def _choose(self, day: str):
        """The recording to play for this cycle, or None for a live cycle."""
        if self.source == "live" or self.recordings is None:
            self.probe_note = "" if self.recordings else "no recordings configured"
            return None
        if self.source == "auto":
            self.stage = "probing"
            ok, reason = await self.probe()
            if ok:
                self.probe_note = "model answered"
                return None
            self.probe_note = f"model unreachable ({reason})"
        else:
            self.probe_note = "recorded chosen"
        rec = self.recordings.pick(day) if self.recordings else None
        if rec is None:
            # Nothing to play: a live cycle still runs (rules + fixed pipeline if the model is down).
            self.probe_note += "; no recording available, running live"
        return rec

    def _switch_to(self, s) -> None:
        mgr, old = self.mgr, self.mgr.active()
        mgr.admit(s)
        if old is not None and old is not s:
            old.events.emit("booth_next", id=s.id)   # browsers following the booth switch over
            mgr.cancel(old)

    async def cycle(self, day: str) -> None:
        mgr = self.mgr
        old = mgr.active()
        self.stage, self.playing, self.recording = "triage", "live", None
        s = mgr.create(mode="replay", day=dt.date.fromisoformat(day), sample=self.sample, hands_free=True)
        rec = Recorder(mgr, s)
        try:
            await self._live(s, old, day, rec)
        finally:
            rec.detach()     # a failed cycle must not keep its recorder listening
        self.stage = "hold"
        await asyncio.sleep(HOLD_S)

    async def _live(self, s, old, day: str, rec: Recorder) -> None:
        mgr = self.mgr
        if old is not None:
            old.events.emit("booth_next", id=s.id)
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
        rec.detach()
        self.live_cycles += 1
        if self.recordings and self.worth_recording(s):
            try:
                hw = await self.hardware() if self.hardware else {}
                saved = self.recordings.save(rec, model=llm.MODEL_LABEL, hardware=hw)
                self.last_saved = saved.name if saved else None
            except Exception:  # noqa: BLE001 -- a failed save must not fail the stand
                logger.exception("could not save the booth recording")

    @staticmethod
    def worth_recording(s) -> bool:
        """Only a cycle the model actually ran is worth replaying -- not one triaged by the
        rules or planned by the fixed pipeline because the model was down."""
        return bool(s.llm_items) and not s.model_down and bool(s.plans) \
            and all(getattr(p, "by", "") != "fixed pipeline" for p in s.plans.values())

    async def play(self, rec, speed: float = 1.0) -> None:
        s = PlaybackSession(rec)
        self.stage, self.playing, self.recording = "recorded", "recorded", s.info
        self.day = rec.header.get("day") or self.day      # the day on screen is the recording's
        self._switch_to(s)
        task = asyncio.create_task(self._play(s, speed))
        self.mgr.tasks[s.id] = task
        await asyncio.shield(task)
        self.recorded_cycles += 1
        self.stage = "hold"
        await asyncio.sleep(HOLD_S)

    async def _play(self, s: PlaybackSession, speed: float) -> None:
        try:
            await s.play(speed=speed, booth_cycle=self.cycles + 1)
        except (asyncio.CancelledError, Exception) as e:  # noqa: BLE001
            if s.status not in ("done", "cancelled", "failed"):
                s.status, s.finished = ("cancelled" if isinstance(e, asyncio.CancelledError) else "failed"), time.time()
                s.events.emit("session_finished", status=s.status)
            if not isinstance(e, asyncio.CancelledError) and not s.cancelled:
                raise
