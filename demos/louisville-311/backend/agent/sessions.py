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

import h3

from backend.agent import comms, rules, score, triage
from backend.agent.plan import PlanRun, next_workday, partner_packets, pool_for
from backend.agent.planner import Planner, template_briefings
from backend.agent.session import Cancelled, Session
from backend.agent.world import WorkItem
from backend.lane import Lane, gated
from backend.llm import LLMError
from backend.pii_mask import mask

logger = logging.getLogger("louisville-311.sessions")

MAX_SESSIONS = 5
REVIEW_COUNTDOWN_S = 12.0     # hands-free: time a person has to take over an item
APPROVAL_COUNTDOWN_S = 20.0   # hands-free: time before a submitted plan is approved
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
    def __init__(self, *, world, playbooks, crews, lane: Lane, chat, audit, history: dict | None = None):
        self.world, self.playbooks, self.crews, self.lane, self.audit = world, playbooks, crews, lane, audit
        self.history = history  # whole-record close times: quoted in live notes only (a replay must not see the future)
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
        self.admit(s)
        runner = self._run_replay if mode == "replay" else self._run_live
        self.tasks[s.id] = asyncio.create_task(self._guard(s, runner))
        return s

    def admit(self, s: Session) -> None:
        """Hold a session (a new run, or a recorded run being played back), evicting the
        oldest finished ones past MAX_SESSIONS -- and their tasks. Without the second part
        every booth cycle left its session's and plans' finished tasks in `self.tasks`,
        and with them (via results and tracebacks) whatever they referenced."""
        self.sessions[s.id] = s
        while len(self.sessions) > MAX_SESSIONS:
            old_id, old = next(iter(self.sessions.items()))
            if old.status not in ("done", "cancelled", "failed"):
                break
            self.sessions.pop(old_id)
            for key in [old_id, "all-" + old_id, *getattr(old, "plans", {}).keys()]:
                task = self.tasks.pop(key, None)
                if task is not None and not task.done():
                    task.cancel()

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
        s.history = self.history or {}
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


    # -- planning (2C) -------------------------------------------------------------------

    def plan_date(self, s: Session) -> dt.date:
        return next_workday(s.day or self.world.store.as_of)

    def programs(self, s: Session) -> dict:
        """Every crew program with its open work, plus partners and outreach."""
        out = []
        latest = {}
        for p in s.plans.values():
            latest[p.program] = p
        for pid, cfg in self.crews.programs.items():
            pool = pool_for(s.items, pid)
            d = self.plan_date(s)
            out.append({"program": pid, "name": cfg["name"], "crews": cfg["crews"], "crew_label": cfg["crew_label"],
                        "open": len(pool), "p1": sum(1 for it in pool if it.priority == "P1"),
                        "due": sum(1 for it in pool if it.due and it.due <= d),
                        "unlocated": sum(1 for it in pool if it.lat is None),
                        "modes": sorted({it.mode for it in pool if it.mode}),
                        "plan": latest[pid].summary() if pid in latest else None})
        out.sort(key=lambda x: (-x["p1"], -x["due"], -x["open"]))
        outreach = [it.public() for it in s.items.values() if it.program == "outreach" and it.state in ("routed", "review")]
        return {"plan_date": self.plan_date(s).isoformat(), "programs": out,
                "partners": partner_packets(s.items, self.plan_date(s)), "outreach": outreach[:50],
                "outreach_total": len(outreach), "simulated_crews": True}

    def _new_plan(self, s: Session, program: str, extra_crews: int = 0, extra_minutes: int = 0) -> PlanRun:
        if program not in self.crews.programs:
            raise ValueError(f"no crew program {program!r}")
        crews = self.crews.crews_for(program, extra_crews=extra_crews, extra_minutes=extra_minutes)
        plan = PlanRun(program=program, plan_date=self.plan_date(s), pins=s.pins, crews=crews,
                       extra_crews=extra_crews, extra_minutes=extra_minutes)
        plan.load(pool_for(s.items, program), self.crews)
        return plan

    def start_plan(self, s: Session, program: str, *, extra_crews: int = 0, extra_minutes: int = 0,
                   priority: int = Lane.PLAN_CLICKED) -> PlanRun:
        if s.status in ("loading", "running", "paused"):
            raise ValueError("finish triaging the day before planning it")
        plan = self._new_plan(s, program, extra_crews, extra_minutes)
        s.plans[plan.id] = plan
        s.events.emit("plan_started", pid=plan.id, program=program, name=self.crews.program_name(program),
                      plan_date=plan.plan_date.isoformat(), crews=len(plan.crews), pool=len(plan.items))
        self.tasks[plan.id] = asyncio.create_task(self._run_plan(s, plan, priority))
        return plan

    def plan_all(self, s: Session) -> list[str]:
        if s.status in ("loading", "running", "paused"):
            raise ValueError("finish triaging the day before planning it")
        order = [p["program"] for p in self.programs(s)["programs"] if p["open"]]
        plans = []
        for program in order:
            plan = self._new_plan(s, program)
            s.plans[plan.id] = plan
            s.events.emit("plan_started", pid=plan.id, program=program, name=self.crews.program_name(program),
                          plan_date=plan.plan_date.isoformat(), crews=len(plan.crews), pool=len(plan.items), queued=True)
            plans.append(plan)

        async def run_all():
            for plan in plans:
                await self._run_plan(s, plan, Lane.BACKGROUND)
        self.tasks["all-" + s.id] = asyncio.create_task(run_all())
        return [p.id for p in plans]

    async def _run_plan(self, s: Session, plan: PlanRun, priority: int) -> None:
        cfg = self.crews.programs[plan.program]
        planner = Planner(s, plan, gated(self.chat, self.lane, priority), crews_label=cfg["crew_label"],
                          program_name=cfg["name"])
        t0 = time.time()
        try:
            await planner.run()
        except (Cancelled, asyncio.CancelledError):
            plan.status = "cancelled"
            s.events.emit("plan_finished", pid=plan.id, status="cancelled")
            return
        except Exception as e:  # noqa: BLE001
            logger.exception("plan %s failed", plan.id)
            plan.status = "failed"
            s.events.emit("run_error", pid=plan.id, error=str(e))
            return
        plan.seconds = round(time.time() - t0, 1)
        s.events.emit("plan_ready", pid=plan.id, summary=plan.summary(), seconds=plan.seconds)
        self._approval_requested(s, plan)

    def _approval_requested(self, s: Session, plan: PlanRun) -> None:
        s.events.emit("approval_requested", pid=plan.id, countdown_s=APPROVAL_COUNTDOWN_S if s.hands_free else None)
        if s.hands_free:
            async def countdown():
                await asyncio.sleep(APPROVAL_COUNTDOWN_S)
                if plan.status == "awaiting_approval":
                    self.decide_plan(s, plan.id, {"action": "approve"}, by="hands-free")
            s.review_timers["plan-" + plan.id] = asyncio.create_task(countdown())

    def decide_plan(self, s: Session, pid: str, decision: dict, *, by: str = "supervisor") -> dict:
        plan = s.plans.get(pid)
        if plan is None:
            raise ValueError("no such plan")
        if plan.status != "awaiting_approval":
            raise ValueError(f"plan is {plan.status}, not awaiting approval")
        t = s.review_timers.pop("plan-" + pid, None)
        if t:
            t.cancel()
        action = decision.get("action")
        if action == "approve":
            self._apply(s, plan)
            plan.status, plan.decision = "approved", {"action": "approve", "by": by}
        elif action == "override":
            adj = decision.get("adjust") or {}
            self._override(s, plan, adj)
            plan.decision = {"action": "override", "by": by, "adjust": adj}
            s.events.emit("plan_ready", pid=plan.id, summary=plan.summary(), seconds=0, overridden=True)
            self._approval_requested(s, plan)
        elif action == "send_back":
            if plan.sendbacks >= 2:
                raise ValueError("sent back twice already: approve, override or start a new plan")
            plan.sendbacks += 1
            plan.note = str(decision.get("note") or "Please try again.")[:300]
            plan.status, plan.decision = "planning", {"action": "send_back", "by": by, "note": plan.note}
            plan.solved_v = plan.baseline_v = plan.briefing_v = -1
            self.tasks[plan.id] = asyncio.create_task(self._run_plan(s, plan, Lane.PLAN_CLICKED))
        else:
            raise ValueError("action must be approve, override or send_back")
        self.audit.write("plan_decision", session=s.id, pid=pid, program=plan.program,
                         plan_date=plan.plan_date.isoformat(), decision=plan.decision,
                         playbook_version=s.pins.version, metrics=plan.metrics)
        s.events.emit("plan_decided", pid=pid, decision=plan.decision, summary=plan.summary())
        return plan.summary()

    def _override(self, s: Session, plan: PlanRun, adj: dict) -> None:
        """A supervisor's changes: no model -- apply, re-solve, re-compare,
        and regenerate the briefings from the template (labelled)."""
        crews = {c.id for c in plan.crews}
        for d in adj.get("defer", []):
            plan.deferred[d["ref"]] = d.get("reason") or "deferred by the supervisor"
        for lk in adj.get("lock", []):
            if lk.get("crew") in crews:
                plan.locks[lk["ref"]] = lk["crew"]
        for e in adj.get("escalate", []):
            plan.escalated[e["ref"]] = {"to": e.get("to", "duty supervisor"), "reason": e.get("reason", "supervisor")}
        for o in adj.get("overtime", []):
            if o.get("crew") in crews:
                plan.overtime[o["crew"]] = {"minutes": max(0, min(120, int(o.get("minutes", 0)))),
                                            "reason": o.get("reason", "supervisor")}
        for h in adj.get("unsweep", []):
            plan.swept.discard(h)
        for h in adj.get("sweep", []):
            plan.swept.add(h)
        plan.rebuild()
        plan.solve(deterministic=True)
        plan.compare_baseline()
        plan.briefings = template_briefings(plan, self.crews.programs[plan.program]["crew_label"])
        plan.briefing_v = plan.version
        plan.status = "awaiting_approval"

    def _apply(self, s: Session, plan: PlanRun) -> None:
        """Approval commits the plan to the requests themselves."""
        crew_of = {}
        for c in plan.crew_view():
            for st in c["stops"]:
                for r in st["refs"]:
                    crew_of[r] = (c["crew"], st["n"], st["arrive"], len(st["refs"]))
        follow = {f["ref"]: dt.date.fromisoformat(f["date"]) for f in plan.follow_ups}
        by_rule = plan.rule_escalations()   # left off the routes and covered by an escalate rule
        for ref, it in plan.items.items():
            if ref in crew_of:
                it.state = "scheduled"
                it.scheduled_for, it.sweep_n, it.follow_up = plan.plan_date, crew_of[ref][3], follow.get(ref)
                it.reason = (f"{plan.plan_date.isoformat()}: {crew_of[ref][0]} stop {crew_of[ref][1]} "
                             f"at {crew_of[ref][2]} (SIMULATED crew)")
            elif ref in plan.booked_later:
                it.state = "booked"
                it.scheduled_for = dt.date.fromisoformat(plan.booked_later[ref])
                it.reason = f"Appointment booked for {plan.booked_later[ref]}"
            elif ref in plan.escalated:
                it.state = "escalated"
                it.reason = f"Escalated to {plan.escalated[ref]['to']}: {plan.escalated[ref]['reason']}"
            elif ref in by_rule:
                it.state = "escalated"
                it.reason = f"Escalated to {by_rule[ref]['to']}: {by_rule[ref]['reason']}"
            elif ref in plan.deferred:
                it.reason = f"Deferred: {plan.deferred[ref]}"

    def send_partners(self, s: Session) -> dict:
        n = 0
        for it in s.items.values():
            if it.program == "partners" and it.state == "routed":
                it.state = "transferred"
                it.scheduled_for = self.plan_date(s)
                it.reason = f"Packet sent to {it.owner} on {self.plan_date(s).isoformat()}; SLA due {it.due}"
                n += 1
        self.audit.write("partners_sent", session=s.id, requests=n, plan_date=self.plan_date(s).isoformat())
        s.events.emit("partners_sent", requests=n)
        return {"sent": n}

    def whatif(self, s: Session, pid: str, extra_crews: int, extra_minutes: int) -> dict:
        """Re-solve a copy with different crews, holding every decision fixed.
        Deterministic, no model, nothing saved."""
        base = s.plans.get(pid)
        if base is None:
            raise ValueError("no such plan")
        if base.metrics is None:
            raise ValueError("the plan has not been solved yet")
        # Deltas are relative to THIS plan's crews ("+1" = one more than it has).
        total_crews, total_minutes = base.extra_crews + extra_crews, base.extra_minutes + extra_minutes
        clone = self._new_plan(s, base.program, total_crews, total_minutes)
        clone.swept = {h for h in base.swept if h in {x["id"] for x in clone.hotspots}}
        clone.deferred, clone.defer_rules = dict(base.deferred), list(base.defer_rules)
        crew_ids = {c.id for c in clone.crews}
        clone.escalated, clone.escalate_rules = dict(base.escalated), list(base.escalate_rules)
        clone.locks = {j: c for j, c in base.locks.items() if c in crew_ids}
        clone.overtime = {c: v for c, v in base.overtime.items() if c in crew_ids}
        clone.rebuild()
        t0 = time.time()
        clone.solve(deterministic=True)
        clone.compare_baseline()
        return {"current": base.metrics, "current_crews": len(base.crews), "what_if": clone.metrics,
                "what_if_crews": len(clone.crews), "extra_crews": extra_crews, "extra_minutes": extra_minutes,
                "replan_extra_crews": total_crews, "replan_extra_minutes": total_minutes,
                "fifo_what_if": clone.baseline, "seconds": round(time.time() - t0, 2)}


    # -- citizen notes (2D) -------------------------------------------------------------

    def notes(self, s: Session, refs: list[str]) -> list[dict]:
        out = []
        for r in refs:
            it = s.items.get(r)
            if it is None:
                continue
            n = comms.make_note(it, s.pins, s.items, s.history, today=self.plan_date(s))
            it.note = n.to_dict()
            out.append(it.note)
        return out

    async def polish(self, s: Session, refs: list[str], lang: str, *, priority: int = Lane.VISITOR) -> list[dict]:
        pairs = []
        for r in refs[:8]:
            it = s.items.get(r)
            if it is not None:
                pairs.append((comms.make_note(it, s.pins, s.items, s.history, today=self.plan_date(s)), it))
        try:
            notes = await comms.polish(pairs, gated(self.chat, self.lane, priority), lang)
        except LLMError as e:
            return [{**n.to_dict(), "check": f"model unavailable: {str(e)[:120]}"} for n, _ in pairs]
        out = []
        for n in notes:
            out.append(n.to_dict())
            s.events.emit("comms_ready", note=n.to_dict())
        return out

    def plan_notes(self, s: Session, pid: str, limit: int = 8) -> list[dict]:
        """A sample of the citizen notes an approved plan produces: one of each kind first."""
        plan = s.plans.get(pid)
        if plan is None:
            raise ValueError("no such plan")
        by_kind: dict[str, list[str]] = {}
        for ref, it in plan.items.items():
            by_kind.setdefault(comms.kind_of(it), []).append(ref)
        order = ["scheduled", "booked", "escalated", "queue", "transferred", "duplicate"]
        picked: list[str] = []
        while len(picked) < limit and any(by_kind.get(k) for k in order):
            for k in order:
                if by_kind.get(k) and len(picked) < limit:
                    picked.append(by_kind[k].pop(0))
        return self.notes(s, picked)

    # -- a visitor's complaint (2D) --------------------------------------------------------

    async def complaint(self, s: Session, *, description: str, address: str | None = None,
                        lat: float | None = None, lon: float | None = None) -> dict:
        """A booth visitor reports a problem: located against the city's own
        addresses (or a map click), triaged at the front of the model queue,
        checked against real open requests nearby, and answered with a note."""
        desc, _ = mask((description or "").strip()[:800])
        if not desc or len(desc.split()) < 2:
            raise ValueError("describe the problem in a few words")
        loc = await asyncio.to_thread(self.world.locate, address) if address else None
        if loc is None and lat is not None and lon is not None:
            near = await asyncio.to_thread(self.world.district_at, lat, lon)
            loc = {"address": (address or "").upper() or None, "lat": lat, "lon": lon, "district": near["district"],
                   "zip": near["zip"], "h3_9": h3.latlng_to_cell(lat, lon, 9), "how": "map click"}
        s.visitors += 1
        it = WorkItem(ref=f"V{s.visitors:04d}", rid=f"VISIT-{s.visitors:04d}", origin="visitor",
                      requested=s.day or self.world.store.as_of, svc_filed=None, desc=desc,
                      address=(loc or {}).get("address") or ((address or "").upper() or None),
                      zip=(loc or {}).get("zip"), district=(loc or {}).get("district"),
                      lat=(loc or {}).get("lat"), lon=(loc or {}).get("lon"), h3_9=(loc or {}).get("h3_9"))
        s.items[it.ref] = it
        s.arrivals.append(it.ref)
        s.events.emit("arrival", item=it.public(), clock="visitor", k=None, n=None)
        t0 = time.time()
        try:
            await triage.triage_batch(s, [it], gated(self.chat, self.lane, Lane.VISITOR))
        except LLMError as e:
            it.svc = None
            it.state, it.by, it.reason = "review", "rules", "The model is unavailable; a dispatcher will classify it."
            it.review_reasons = [f"model unavailable: {str(e)[:100]}"]
        self._finish(s, it)
        note = self.notes(s, [it.ref])[0]
        s.events.emit("comms_ready", note=note)
        dup = s.items.get(it.duplicate_of or "")
        return {"item": it.public(), "note": note, "located": (loc or {}).get("how") or "not located",
                "duplicate": dup.public() if dup else None, "seconds": round(time.time() - t0, 2)}
