"""Creates and runs dispatcher sessions (one at a time).

Replay day D:
  1. load D's requests (the city's own order) and, if asked, an evenly spaced
     sample of them; load the work that was open when D began (for duplicate
     checks now and for planning in 2C) and score it by the rules
  2. stream the arrivals: info calls and requests with no usable description
     are triaged by the rules on the spot; the rest go to the model in
     batches of 6, blind to the type the city filed
  3. review items wait in the Review lane -- the stream does not stop for
     them, the way a real queue does not. Hands-free gives each one a
     countdown and then applies the fail-safe decision.
Live: the open backlog as of the latest republish, rules-scored, ready to plan.

The source has dates, not times. The replay clock (07:00-19:00 spread over
the day's requests in their recorded order) is SIMULATED and labelled so.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
from collections import OrderedDict

from backend.agent import rules, score, triage
from backend.agent.session import Cancelled, Session
from backend.agent.world import WorkItem
from backend.lane import Lane, gated
from backend.llm import LLMError

logger = logging.getLogger("louisville-311.sessions")

MAX_SESSIONS = 5
REVIEW_COUNTDOWN_S = 12.0     # hands-free: time a person has to take over an item
PACE_S = 0.12                 # rules-only items: a beat apart, so the queue visibly fills
HANDOFF_WINDOW_DAYS = 3       # replay: the simulated work-order queue for hand-off types

# Curated replay days (2025). Volumes are the city's own counts of work requests (info calls excluded).
REPLAY_DAYS = [
    {"day": "2025-03-11", "label": "An ordinary Tuesday", "note": "about the 2025 daily average"},
    {"day": "2025-08-12", "label": "Busiest day of 2025", "note": "1,114 work requests"},
    {"day": "2025-01-15", "label": "January ice storm", "note": "1,002 work requests"},
]


def sample_evenly(refs: list[str], n: int | None) -> list[str]:
    if not n or n >= len(refs):
        return list(refs)
    step = len(refs) / n
    return [refs[int(i * step)] for i in range(n)]


def score_backlog(s: Session, items: list[WorkItem]) -> None:
    """Rules triage for work already open: no model, no events per item."""
    for it in items:
        it.svc = it.svc_filed
        pb = s.pins.get(it.svc)
        if not pb or pb.mode == "info":
            it.state = "info"
            continue
        it.floor, it.cues = rules.floor(it.desc, pb, s.pins)
        it.priority = it.floor
        it.program, it.mode, it.owner = pb.program, pb.mode, (pb.owner[0] if pb.owner else None)
        it.due = it.requested + dt.timedelta(days=pb.sla(it.priority))
        it.state, it.by = "routed", "rules"
        it.reason = f"Open since {it.requested.isoformat()}; playbook {it.floor}" + (
            f" (cues: {', '.join(it.cues)})" if it.cues else "")


class SessionManager:
    def __init__(self, *, world, playbooks, crews, lane: Lane, chat, audit):
        self.world, self.playbooks, self.crews, self.lane, self.audit = world, playbooks, crews, lane, audit
        self.chat = chat                      # OllamaChat-style callable (tests inject a fake)
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.tasks: dict[str, asyncio.Task] = {}

    # -- lifecycle -----------------------------------------------------------------

    def active(self) -> Session | None:
        for s in reversed(self.sessions.values()):
            if s.status not in ("done", "cancelled", "failed"):
                return s
        return None

    def get(self, sid: str) -> Session | None:
        return self.sessions.get(sid)

    def create(self, *, mode: str, day: dt.date | None, sample: int | None, hands_free: bool) -> Session:
        if mode not in ("replay", "live"):
            raise ValueError("mode must be replay or live")
        if mode == "replay" and day is None:
            raise ValueError("a replay needs a day")
        s = Session(mode=mode, pins=self.playbooks.pin(), day=day, sample=sample, hands_free=hands_free)
        self.sessions[s.id] = s
        while len(self.sessions) > MAX_SESSIONS:
            old_id, old = next(iter(self.sessions.items()))
            if old.status in ("done", "cancelled", "failed"):
                self.sessions.pop(old_id)
            else:
                break
        runner = self._run_replay if mode == "replay" else self._run_live
        self.tasks[s.id] = asyncio.create_task(self._guard(s, runner))
        return s

    async def _guard(self, s: Session, runner) -> None:
        s.started = time.time()
        try:
            await runner(s)
        except (Cancelled, asyncio.CancelledError):
            s.status = "cancelled"
        except Exception as e:  # noqa: BLE001 -- the stream must end with an event, never silently
            logger.exception("session %s failed", s.id)
            s.status, s.error = "failed", str(e)
            s.events.emit("run_error", error=str(e))
        if s.status in ("cancelled", "failed"):
            s.finished = time.time()
            self._stop_timers(s)
            s.events.emit("session_finished", status=s.status)

    def cancel(self, s: Session) -> None:
        s.cancelled = True
        s.running.set()
        task = self.tasks.get(s.id)
        if task and not task.done():
            task.cancel()
        elif s.status not in ("cancelled", "failed", "done"):
            s.status, s.finished = "done", time.time()
            self._stop_timers(s)
            s.events.emit("session_finished", status="done")

    def pause(self, s: Session, paused: bool) -> None:
        if paused:
            s.running.clear()
            if s.status == "running":
                s.status = "paused"
        else:
            s.running.set()
            if s.status == "paused":
                s.status = "running"
        s.events.emit("status", status=s.status)

    # -- replay ----------------------------------------------------------------------

    async def _run_replay(self, s: Session) -> None:
        s.status = "loading"
        s.events.emit("status", status="loading", text=f"Loading {s.day.isoformat()}…")
        arrivals = await asyncio.to_thread(self.world.arrivals, s.day)
        if not arrivals:
            raise ValueError(f"no requests on {s.day.isoformat()}")
        for it in arrivals:
            s.items[it.ref] = it
        s.arrivals = sample_evenly([it.ref for it in arrivals], s.sample)
        rid_to_ref = {s.items[r].rid: r for r in s.arrivals}
        truth = await asyncio.to_thread(self.world.truth, list(rid_to_ref))
        s.truth = {rid_to_ref[rid]: t for rid, t in truth.items()}

        pins = s.pins
        res_types = [p.service for p in pins.types.values() if p.close in ("resolution", "appointment")]
        hand_types = [p.service for p in pins.types.values() if p.close == "handoff"]
        backlog = await asyncio.to_thread(self.world.open_at_start, s.day, res_types)
        queue = await asyncio.to_thread(self.world.handoff_queue, s.day, hand_types, HANDOFF_WINDOW_DAYS)
        for it in backlog + queue:
            s.items[it.ref] = it
            s.backlog.append(it.ref)
        score_backlog(s, backlog + queue)
        for it in backlog + queue:
            if it.state != "info":
                s.index.add(it)

        blind = sum(1 for r in s.arrivals if s.items[r].blind)
        s.events.emit("session_started", mode="replay", day=s.day.isoformat(), arrivals=len(s.arrivals),
                      day_total=len(arrivals), backlog=len(backlog), handoff_queue=len(queue), blind=blind,
                      playbook_version=pins.version, clock="simulated")
        s.status = "running"
        s.events.emit("status", status="running")

        chat = gated(self.chat, self.lane, Lane.TRIAGE)
        n = len(s.arrivals)
        pending: list[WorkItem] = []
        for k, ref in enumerate(s.arrivals):
            await s.wait_running()
            it = s.items[ref]
            clock = 7 * 60 + int(k * 12 * 60 / max(1, n))
            s.events.emit("arrival", item=it.public(hide_type=it.blind), clock=f"{clock // 60:02d}:{clock % 60:02d}",
                          k=k + 1, n=n)
            if it.blind and not s.model_down:
                pending.append(it)
                if len(pending) == triage.BATCH:
                    await self._llm_batch(s, pending, chat)
                    pending = []
            else:
                why = ("info call: answered, no work order" if (it.svc_filed or "").startswith("NSR ")
                       else "model unavailable" if s.model_down and it.blind
                       else "no usable description: the filed type stands")
                triage.triage_by_rules(s, it, why)
                s.rules_items += 1
                self._finish(s, it)
                await asyncio.sleep(PACE_S)
        if pending:
            await self._llm_batch(s, pending, chat)
        s.status = "triaged"
        s.score = score.compute(s)
        s.events.emit("triage_finished", score=s.score)
        s.events.emit("status", status="triaged")

    async def _llm_batch(self, s: Session, items: list[WorkItem], chat) -> None:
        s.events.emit("triage_batch", refs=[it.ref for it in items], n=len(items))
        try:
            stats = await triage.triage_batch(s, items, chat)
            s.batches.append(stats)
            s.llm_items += stats["answered"]
            s.rules_items += stats["n"] - stats["answered"]
        except LLMError as e:
            s.model_down = str(e)[:200]
            s.events.emit("fallback", reason=f"Model unavailable -- triaging by the playbook rules: {s.model_down}")
            for it in items:
                triage.triage_by_rules(s, it, "model unavailable")
            s.rules_items += len(items)
        for it in items:
            self._finish(s, it)
        s.score = score.compute(s)
        s.events.emit("score", score=s.score)

    def _finish(self, s: Session, it: WorkItem) -> None:
        if it.state not in ("info",):
            s.index.add(it)
        s.processed += 1
        s.events.emit("triaged", item=it.public())
        if it.state == "review":
            self._review_requested(s, it)

    # -- live --------------------------------------------------------------------------

    async def _run_live(self, s: Session) -> None:
        s.status = "loading"
        s.events.emit("status", status="loading", text="Loading the open backlog…")
        work_types = [p.service for p in s.pins.types.values() if p.mode != "info"]
        backlog = await asyncio.to_thread(self.world.open_now, work_types)
        for it in backlog:
            s.items[it.ref] = it
            s.backlog.append(it.ref)
        score_backlog(s, backlog)
        for it in backlog:
            s.index.add(it)
        s.day = self.world.store.as_of
        s.events.emit("session_started", mode="live", day=s.day.isoformat() if s.day else None, arrivals=0,
                      backlog=len(backlog), playbook_version=s.pins.version, clock="as of the latest republish")
        s.status = "triaged"
        s.events.emit("status", status="triaged")

    # -- review ------------------------------------------------------------------------

    def _review_requested(self, s: Session, it: WorkItem) -> None:
        auto = s.hands_free and triage.hands_free_decision(it, s.pins) is not None
        s.events.emit("review_requested", ref=it.ref, reasons=it.review_reasons,
                      countdown_s=REVIEW_COUNTDOWN_S if auto else None)
        if auto:
            self._start_timer(s, it)

    def _start_timer(self, s: Session, it: WorkItem) -> None:
        async def countdown():
            await asyncio.sleep(REVIEW_COUNTDOWN_S)
            if it.state != "review":
                return
            d = triage.hands_free_decision(it, s.pins)
            if d is None:
                return
            triage.resolve_review(s, it, d, by="hands-free")
            s.events.emit("review_resolved", item=it.public(), by="hands-free", decision=d)
            s.score = score.compute(s)
            s.events.emit("score", score=s.score)
        old = s.review_timers.pop(it.ref, None)
        if old:
            old.cancel()
        s.review_timers[it.ref] = asyncio.create_task(countdown())

    def _stop_timers(self, s: Session) -> None:
        for t in s.review_timers.values():
            t.cancel()
        s.review_timers.clear()

    def set_hands_free(self, s: Session, on: bool) -> None:
        s.hands_free = on
        if on:
            for it in s.pending_review:
                if it.ref not in s.review_timers and triage.hands_free_decision(it, s.pins) is not None:
                    self._start_timer(s, it)
                    s.events.emit("review_requested", ref=it.ref, reasons=it.review_reasons,
                                  countdown_s=REVIEW_COUNTDOWN_S)
        else:
            self._stop_timers(s)
        s.events.emit("hands_free", on=on)

    def review(self, s: Session, decisions: list[dict]) -> list[dict]:
        out = []
        for d in decisions:
            it = s.items.get(d.get("ref", ""))
            if it is None or it.state != "review":
                out.append({"ref": d.get("ref"), "error": "not waiting for review"})
                continue
            t = s.review_timers.pop(it.ref, None)
            if t:
                t.cancel()
            try:
                triage.resolve_review(s, it, d, by="supervisor")
            except ValueError as e:
                out.append({"ref": it.ref, "error": str(e)})
                continue
            self.audit.write("review", session=s.id, ref=it.ref, rid=it.rid, decision=d, result_type=it.svc,
                             priority=it.priority, playbook_version=s.pins.version, by="supervisor")
            s.events.emit("review_resolved", item=it.public(), by="supervisor", decision=d)
            out.append({"ref": it.ref, "state": it.state})
        s.score = score.compute(s)
        s.events.emit("score", score=s.score)
        return out
