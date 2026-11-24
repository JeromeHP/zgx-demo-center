"""The scheduling vocabulary shared by the solver, the fallback and the agents."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

PRIORITY_RANK = {"P1": 0, "P2": 1, "P3": 2, "P4": 3}
# Drop penalties for leaving a job unassigned, in "minutes of travel" units:
# a P1 is effectively never dropped while it fits; an overdue job counts double.
PENALTY = {"P1": 1_000_000, "P2": 20_000, "P3": 4_000, "P4": 800}


@dataclass(frozen=True)
class Job:
    id: str
    lat: float
    lon: float
    service_min: int
    priority: str
    due: dt.date | None
    requested: dt.date | None
    type: str
    members: tuple[str, ...] = ()   # a sweep stop stands for several requests
    lock_crew: str | None = None

    @property
    def point(self) -> tuple[float, float]:
        return (self.lat, self.lon)

    @property
    def weight(self) -> int:
        return max(1, len(self.members))

    def penalty(self, plan_date: dt.date) -> int:
        p = PENALTY[self.priority] * self.weight
        if self.due is not None and self.due <= plan_date:
            p *= 2
        return p


@dataclass
class Stop:
    job_id: str
    arrive_min: int
    depart_min: int
    travel_min: int


@dataclass
class Route:
    crew_id: str
    stops: list[Stop] = field(default_factory=list)
    travel_min: int = 0
    work_min: int = 0
    end_min: int = 0          # minutes into the shift when the crew is back at the depot
    capacity_min: int = 0
    overtime_min: int = 0     # minutes past capacity_min that were used

    def to_dict(self) -> dict:
        return {"crew_id": self.crew_id, "travel_min": self.travel_min, "work_min": self.work_min,
                "end_min": self.end_min, "capacity_min": self.capacity_min, "overtime_min": self.overtime_min,
                "stops": [s.__dict__ for s in self.stops]}


@dataclass
class Solution:
    routes: list[Route]
    unassigned: list[str]
    solver: str               # "ortools" | "greedy"
    seconds: float
    note: str = ""

    def assigned_ids(self) -> set[str]:
        return {s.job_id for r in self.routes for s in r.stops}

    def crew_of(self) -> dict[str, str]:
        return {s.job_id: r.crew_id for r in self.routes for s in r.stops}

    def metrics(self, jobs: list[Job], plan_date: dt.date) -> dict:
        by_id = {j.id: j for j in jobs}
        done = self.assigned_ids()
        req = lambda ids: sum(by_id[i].weight for i in ids if i in by_id)  # noqa: E731
        p1 = [j.id for j in jobs if j.priority == "P1"]
        due_today = [j.id for j in jobs if j.due is not None and j.due <= plan_date]
        cap = sum(r.capacity_min for r in self.routes) or 1
        used = sum(r.travel_min + r.work_min for r in self.routes)
        return {
            "jobs": len(jobs), "requests": req(by_id), "assigned_jobs": len(done & set(by_id)),
            "assigned_requests": req(done), "unassigned_jobs": len(set(by_id) - done),
            "p1_total": len(p1), "p1_assigned": len(set(p1) & done),
            "due_total": len(due_today), "due_assigned": len(set(due_today) & done),
            "breaches_left": req(set(due_today) - done),
            "travel_min": sum(r.travel_min for r in self.routes),
            "work_min": sum(r.work_min for r in self.routes),
            "overtime_min": sum(r.overtime_min for r in self.routes),
            "utilization": round(used / cap, 3), "solver": self.solver, "seconds": round(self.seconds, 2),
        }

    def to_dict(self) -> dict:
        return {"routes": [r.to_dict() for r in self.routes], "unassigned": list(self.unassigned),
                "solver": self.solver, "seconds": round(self.seconds, 2), "note": self.note}
