"""One program's plan for one day: the work, the decisions, the schedule.

A PlanRun is what the planner agent edits and the supervisor approves. The
solver drafts it; the agent's job is the exceptions -- which hotspots to
sweep, what to defer and why, which crew must take a job, where to add
overtime, what to escalate -- and then a briefing per crew.

Work for a program is every routed request whose playbook names it, with a
location. Each playbook MODE is scheduled its own way:
  route        a stop on a crew's route
  inspection   a stop, plus a follow-up visit booked follow_up_days later
  appointment  booked into a zone-day slot; only today's slots become stops
  sweep        reports within ~200 m of each other become one stop (the agent
               chooses which hotspots to sweep)
Partner (transfer) programs get a packet per partner instead of routes.

The submit gate (missing()) refuses a plan until it is solved on its latest
version, every P1 is on a route or escalated, every due job left off the
routes has a reason, and the baseline comparison and briefings are current.

Rules (defer_rules, escalate_rules) cover whatever is left off the routes by
type and/or priority, and are evaluated against the CURRENT solution, so a
re-solve that drops a different P1 is still covered. (An escalate_rule that
moved the jobs it matched once, at call time, sent the agent round a
treadmill: every re-solve left a fresh handful of P1s off the routes.)
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections import Counter
from dataclasses import dataclass, field

from backend.agent.world import WorkItem
from backend.crews import CrewBook
from backend.dispatch import appointments, clusters, greedy, solver
from backend.dispatch.model import PRIORITY_RANK, Job, Solution
from backend.playbooks import PinnedPlaybooks

CANDIDATE_CAP = 250
AVG_STOP_OVERHEAD_MIN = 12   # travel + parking per stop, for sizing the candidate pool


def next_workday(d: dt.date) -> dt.date:
    d += dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d


@dataclass
class PlanRun:
    program: str
    plan_date: dt.date
    pins: PinnedPlaybooks
    crews: list                                   # SIMULATED Crew objects, after what-if deltas
    extra_crews: int = 0
    extra_minutes: int = 0
    id: str = field(default_factory=lambda: "p" + uuid.uuid4().hex[:8])
    status: str = "drafting"                      # drafting planning awaiting_approval approved sent_back failed
    by: str = "agent"                             # agent | fixed pipeline
    version: int = 0
    solved_v: int = -1
    baseline_v: int = -1
    briefing_v: int = -1
    items: dict[str, WorkItem] = field(default_factory=dict)   # program pool, by ref
    jobs: dict[str, Job] = field(default_factory=dict)        # all schedulable jobs (after sweeps), by id
    unlocated: list[str] = field(default_factory=list)
    booked_later: dict[str, str] = field(default_factory=dict)  # ref -> ISO date of the appointment slot
    appt_load: dict = field(default_factory=dict)
    hotspots: list[dict] = field(default_factory=list)
    swept: set[str] = field(default_factory=set)              # hotspot ids merged into one stop
    deferred: dict[str, str] = field(default_factory=dict)     # ref -> reason
    defer_rules: list[dict] = field(default_factory=list)      # {type?, priority?, reason}
    escalate_rules: list[dict] = field(default_factory=list)   # {type?, priority?, to, reason}
    escalated: dict[str, dict] = field(default_factory=dict)   # ref -> {to, reason}
    locks: dict[str, str] = field(default_factory=dict)        # job id -> crew id
    overtime: dict[str, dict] = field(default_factory=dict)    # crew id -> {minutes, reason}
    candidates: list[str] = field(default_factory=list)        # job ids offered to the solver
    base_jobs: dict[str, Job] = field(default_factory=dict)    # one job per request, before sweeps
    solution: Solution | None = None
    baseline: dict | None = None
    metrics: dict | None = None
    briefings: dict[str, str] = field(default_factory=dict)    # crew id -> text
    follow_ups: list[dict] = field(default_factory=list)
    summary_text: str = ""
    decision: dict | None = None
    note: str = ""                                 # supervisor's send-back note
    sendbacks: int = 0
    fallback: str = ""
    steps: int = 0
    seconds: float | None = None

    # -- building the work ---------------------------------------------------------------

    def load(self, pool: list[WorkItem], crewbook: CrewBook) -> None:
        self.items = {it.ref: it for it in pool}
        appt, normal = [], []
        for it in pool:
            pb = self.pins.get(it.svc)
            if it.lat is None:
                self.unlocated.append(it.ref)
                continue
            job = Job(id=it.ref, lat=it.lat, lon=it.lon, service_min=pb.service_min if pb else 30,
                      priority=it.priority or (pb.default_priority if pb else "P3"), due=it.due,
                      requested=it.requested, type=it.svc or "")
            (appt if pb and pb.mode == "appointment" else normal).append(job)
        if appt:
            cfg = crewbook.appointments(self.program) or {"slots_per_zone_day": 15, "lead_days": 2}
            depots = list({c.depot.id: c.depot for c in self.crews}.values()) or list(crewbook.depots.values())
            res = appointments.allocate(appt, depots, self.plan_date, cfg)
            self.appt_load = res["load"]
            for j in appt:
                day = res["booked"].get(j.id, (None,))[0]
                if day == self.plan_date:
                    normal.append(j)
                elif day is not None:
                    self.booked_later[j.id] = day.isoformat()
        self.base_jobs = {j.id: j for j in normal}
        sweep_jobs = [j for j in normal if (self.pins.get(j.type) and self.pins.get(j.type).mode == "sweep")]
        self.hotspots = clusters.find(sweep_jobs, min_size=3)
        self.swept = {h["id"] for h in self.hotspots}   # draft: sweep every hotspot
        self.rebuild()

    def rebuild(self) -> None:
        jobs = [j for j in self.base_jobs.values() if j.id not in self.deferred and j.id not in self.escalated]
        for h in self.hotspots:
            if h["id"] in self.swept:
                live = {**h, "members": [m for m in h["members"] if m not in self.deferred and m not in self.escalated]}
                if len(live["members"]) >= 2:
                    jobs = clusters.merge(jobs, live)
        out = {}
        for j in jobs:
            if j.id in self.locks:
                j = Job(**{**j.__dict__, "lock_crew": self.locks[j.id]})
            out[j.id] = j
        self.jobs = out
        self.version += 1

    def program_types(self) -> list[str]:
        """The request types this program's playbooks name (what a rule's `type` may be)."""
        return sorted(pb.service for pb in self.pins.types.values() if pb.program == self.program)

    def refresh_metrics(self) -> None:
        """Re-count after a rule change: rules decide what the gate and the numbers
        count as deferred or escalated, but do not change the routes."""
        if self.solution:
            self.metrics = self._metrics(self.solution)

    def capacity_jobs(self) -> int:
        cap = sum(c.capacity_min for c in self.crews)
        avg = sum(j.service_min for j in self.jobs.values()) / max(1, len(self.jobs)) + AVG_STOP_OVERHEAD_MIN
        return int(cap / max(1, avg))

    def _pick(self, order: str) -> list[Job]:
        k = min(CANDIDATE_CAP, max(20, 3 * self.capacity_jobs()))
        far = dt.date.max
        js = list(self.jobs.values())
        locked = [j for j in js if j.lock_crew]
        rest = [j for j in js if not j.lock_crew]
        if order == "fifo":
            rest.sort(key=lambda j: (j.requested or far, j.id))
        else:
            rest.sort(key=lambda j: (PRIORITY_RANK[j.priority], j.due or far, -j.weight, j.requested or far, j.id))
        return locked + rest[: max(0, k - len(locked))]

    # -- solving -----------------------------------------------------------------------------

    def solve(self, *, deterministic: bool = True, time_limit_s: float = 2.0) -> dict:
        cands = self._pick("priority")
        self.candidates = [j.id for j in cands]
        ot = {c: v["minutes"] for c, v in self.overtime.items()}
        self.solution = solver.solve(cands, self.crews, self.plan_date, time_limit_s=time_limit_s,
                                     deterministic=deterministic, overtime=ot)
        self.solved_v = self.version
        self.metrics = self._metrics(self.solution)
        self._follow_ups()
        return self.metrics

    def _metrics(self, sol: Solution) -> dict:
        m = self.outcome(self.served_refs(), sol)
        m.update({k: v for k, v in sol.metrics(list(self.jobs.values()), self.plan_date).items()
                  if k in ("overtime_min", "seconds", "jobs", "assigned_jobs", "unassigned_jobs")})
        # P1/escalation: escalated work is accounted for, deferred is not.
        by_rule = self.rule_escalations()
        esc = {**by_rule, **self.escalated}
        m["p1_escalated"] = sum(1 for r in esc if self.items.get(r) and self.items[r].priority == "P1")
        m["deferred"] = len(self.deferred) + sum(1 for j in self.unassigned_jobs()
                                                 if self._rule_for(j) and not self._escalation_for(j))
        m["escalated"] = len(esc)
        m["unlocated"] = len(self.unlocated)
        m["booked_later"] = len(self.booked_later)
        m["hotspots_swept"] = sum(1 for h in self.hotspots if h["id"] in self.swept)
        m["crews"] = len(self.crews)
        return m

    def compare_baseline(self) -> dict:
        """First come, first served on the same crews: what no planner looks like.
        No sweeps, no deferrals, no escalations -- the oldest request goes first.
        Both sides are measured on the same per-request pool."""
        base = list(self.base_jobs.values())
        far = dt.date.max
        k = min(CANDIDATE_CAP, max(20, 3 * self.capacity_jobs()))
        fifo_pool = sorted(base, key=lambda j: (j.requested or far, j.id))[:k]
        fifo = greedy.baseline(fifo_pool, self.crews, self.plan_date)
        self.baseline = self.outcome(fifo.assigned_ids(), fifo)
        self.baseline_v = self.version
        return {"plan": self.metrics, "fifo": self.baseline}

    def served_refs(self) -> set[str]:
        if not self.solution:
            return set()
        return {m for jid in self.solution.assigned_ids() for m in (self.jobs[jid].members or (jid,))}

    def outcome(self, served: set[str], sol: Solution) -> dict:
        base = list(self.base_jobs.values())
        due = [j.id for j in base if j.due is not None and j.due <= self.plan_date]
        p1 = [j.id for j in base if j.priority == "P1"]
        stops = sum(len(r.stops) for r in sol.routes)
        travel = sum(r.travel_min for r in sol.routes)
        cap = sum(r.capacity_min for r in sol.routes) or 1
        return {"requests": len(base), "served": len(served & {j.id for j in base}),
                "p1_total": len(p1), "p1_served": len(served & set(p1)),
                "due_total": len(due), "due_served": len(served & set(due)),
                "breaches_left": len(set(due) - served), "stops": stops, "travel_min": travel,
                "travel_per_request": round(travel / max(1, len(served)), 1),
                "utilization": round(sum(r.travel_min + r.work_min for r in sol.routes) / cap, 3),
                "solver": sol.solver}

    def _follow_ups(self) -> None:
        self.follow_ups = []
        if not self.solution:
            return
        for jid in self.solution.assigned_ids():
            for ref in (self.jobs[jid].members or (jid,)):
                it = self.items.get(ref)
                pb = self.pins.get(it.svc) if it else None
                if pb and pb.mode == "inspection" and pb.follow_up_days:
                    self.follow_ups.append({"ref": ref, "type": it.svc,
                                            "date": (self.plan_date + dt.timedelta(days=pb.follow_up_days)).isoformat()})

    def unassigned_jobs(self) -> list[Job]:
        if not self.solution:
            return []
        done = self.solution.assigned_ids()
        return [j for j in self.jobs.values() if j.id not in done]

    @staticmethod
    def _matches(r: dict, j: Job) -> bool:
        return (not r.get("type") or r["type"] == j.type) and (not r.get("priority") or r["priority"] == j.priority)

    def _rule_for(self, j: Job) -> dict | None:
        return next((r for r in self.defer_rules if self._matches(r, j)), None)

    def _escalation_for(self, j: Job) -> dict | None:
        return next((r for r in self.escalate_rules if self._matches(r, j)), None)

    def rule_escalations(self) -> dict[str, dict]:
        """ref -> {to, reason} for every request left off the current routes
        that an escalate_rule covers (explicit escalations are separate)."""
        out = {}
        for j in self.unassigned_jobs():
            r = self._escalation_for(j)
            if r:
                for m in (j.members or (j.id,)):
                    out[m] = {"to": r.get("to") or "duty supervisor", "reason": r["reason"], "rule": True}
        return out

    def covered(self, rule: dict, kind: str) -> int:
        """How many jobs left off the current routes a rule covers: P1s for an
        escalate rule, due work for a defer rule. Reported back to the agent so
        a rule that matches nothing is visible at once."""
        un = [j for j in self.unassigned_jobs() if self._matches(rule, j)]
        if kind == "defer":
            un = [j for j in un if j.due is not None and j.due <= self.plan_date]
        return len(un)

    # -- the gate --------------------------------------------------------------------------------

    def missing(self) -> list[str]:
        need = []
        if self.solved_v != self.version:
            need.append("solve: the plan changed since it was last solved")
            return need
        open_p1 = [j.id for j in self.unassigned_jobs() if j.priority == "P1" and not self._escalation_for(j)]
        if open_p1:
            # The total, not just a sample: listing 8 of 110 made the agent escalate 8 a turn.
            how = ("too many for overtime or locks -- escalate them all at once with escalate_rule "
                   "{priority: P1, reason}" if len(open_p1) > 3 else
                   "add overtime, lock them to a crew, or escalate them with a reason")
            need.append(f"{len(open_p1)} P1 job(s) not on any route and not escalated "
                        f"(first {min(8, len(open_p1))}: {', '.join(open_p1[:8])}) -- {how}")
        due = [j for j in self.unassigned_jobs() if j.due is not None and j.due <= self.plan_date
               and not self._rule_for(j) and not self._escalation_for(j)]
        if due:
            kinds = Counter((j.type, j.priority) for j in due)
            need.append("due or overdue work left off the routes with no reason: "
                        + "; ".join(f"{n} x {t} {p}" for (t, p), n in kinds.most_common(6))
                        + " -- defer by type/priority with a reason, or change the plan")
        for crew_id, r in ((r.crew_id, r) for r in (self.solution.routes if self.solution else [])):
            cap = next(c.capacity_min for c in self.crews if c.id == crew_id) + self.overtime.get(crew_id, {}).get("minutes", 0)
            if r.end_min > cap:
                need.append(f"crew {crew_id} is over its shift")
        if self.baseline_v != self.version:
            need.append("compare_baseline: compare this plan with first-come-first-served")
        if self.briefing_v != self.version:
            need.append("write_briefing: brief the crews on this version of the plan")
        return need

    # -- views ------------------------------------------------------------------------------------

    def crew_view(self) -> list[dict]:
        if not self.solution:
            return []
        out = []
        for r in self.solution.routes:
            crew = next(c for c in self.crews if c.id == r.crew_id)
            stops = []
            for k, st in enumerate(r.stops):
                j = self.jobs[st.job_id]
                refs = list(j.members or (j.id,))
                first = self.items.get(refs[0])
                stops.append({"n": k + 1, "job": j.id, "refs": refs, "type": j.type, "priority": j.priority,
                              "address": first.address if first else None, "lat": j.lat, "lon": j.lon,
                              "arrive": _clock(crew.start_min + st.arrive_min), "minutes": st.depart_min - st.arrive_min,
                              "sweep": len(refs) > 1})
            out.append({"crew": crew.id, "label": crew.label, "depot": {"id": crew.depot.id, "name": crew.depot.name,
                        "lat": crew.depot.lat, "lon": crew.depot.lon}, "simulated": True,
                        "travel_min": r.travel_min, "work_min": r.work_min, "end": _clock(crew.start_min + r.end_min),
                        "capacity_min": r.capacity_min, "overtime_min": self.overtime.get(crew.id, {}).get("minutes", 0),
                        "stops": stops, "briefing": self.briefings.get(crew.id, "")})
        return out

    def summary(self) -> dict:
        return {"id": self.id, "program": self.program, "plan_date": self.plan_date.isoformat(), "status": self.status,
                "by": self.by, "version": self.version, "metrics": self.metrics, "baseline": self.baseline,
                "pool": len(self.items), "jobs": len(self.jobs), "unlocated": len(self.unlocated),
                "booked_later": len(self.booked_later), "hotspots": len(self.hotspots),
                "swept": len(self.swept), "deferred": len(self.deferred), "defer_rules": self.defer_rules,
                "escalate_rules": self.escalate_rules, "escalated": len(self.escalated) + len(self.rule_escalations()), "overtime": self.overtime, "follow_ups": len(self.follow_ups),
                "extra_crews": self.extra_crews, "extra_minutes": self.extra_minutes, "fallback": self.fallback,
                "summary": self.summary_text, "decision": self.decision, "seconds": self.seconds,
                "missing": self.missing() if self.solution else []}

    def detail(self) -> dict:
        d = self.summary()
        d["crews"] = self.crew_view()
        unassigned = self.unassigned_jobs()
        def why(j):
            e = self._escalation_for(j)
            if e:
                return f"escalated to {e.get('to') or 'duty supervisor'}: {e['reason']}"
            return (self._rule_for(j) or {}).get("reason")
        d["unassigned"] = [{"job": j.id, "type": j.type, "priority": j.priority, "due": j.due.isoformat() if j.due else None,
                            "reason": why(j)} for j in
                           sorted(unassigned, key=lambda j: (PRIORITY_RANK[j.priority], j.due or dt.date.max))[:200]]
        d["unassigned_total"] = len(unassigned)
        d["deferred_items"] = [{"ref": r, "reason": why} for r, why in list(self.deferred.items())[:100]]
        d["escalations"] = [{"ref": r, **v} for r, v in {**self.rule_escalations(), **self.escalated}.items()]
        d["hotspot_list"] = [{**{k: h[k] for k in ("id", "type", "n", "lat", "lon")}, "swept": h["id"] in self.swept}
                             for h in self.hotspots[:60]]
        d["follow_up_list"] = self.follow_ups[:200]
        d["appointments"] = {"booked_later": len(self.booked_later), "load": self.appt_load}
        return d


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def pool_for(items: dict[str, WorkItem], program: str) -> list[WorkItem]:
    """The program's open work: routed (incl. reviewed) requests, not duplicates or info."""
    return [it for it in items.values() if it.program == program and it.state == "routed"]


def partner_packets(items: dict[str, WorkItem], plan_date: dt.date) -> list[dict]:
    by: dict[str, dict] = {}
    for it in items.values():
        if it.program != "partners" or it.state not in ("routed", "transferred"):
            continue
        p = by.setdefault(it.owner or "Partner", {"partner": it.owner or "Partner", "requests": 0, "p1": 0, "overdue": 0,
                                                    "types": Counter(), "sent": 0})
        p["requests"] += 1
        p["p1"] += it.priority == "P1"
        p["overdue"] += bool(it.due and it.due < plan_date)
        p["types"][it.svc] += 1
        p["sent"] += it.state == "transferred"
    out = []
    for p in sorted(by.values(), key=lambda x: -x["requests"]):
        p["types"] = dict(p["types"].most_common(6))
        out.append(p)
    return out
