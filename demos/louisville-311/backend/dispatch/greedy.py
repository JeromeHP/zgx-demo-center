"""Fallback router, and the first-come-first-served baseline.

Cheapest insertion into crew routes (O(1) delta per position), then 2-opt on
each route. No external dependency, deterministic, well under a second for a
program-day. Used when OR-Tools is unavailable or fails (the Solution says
"greedy"), and -- with `order="fifo"` -- as the baseline every plan is
compared against: the same crews and travel model, but jobs taken strictly
oldest first and given to the first crew with room, ignoring priority, SLA
and hotspots. That is what "no planner" looks like.
"""

from __future__ import annotations

import datetime as dt
import time
from functools import lru_cache

from backend.crews import Crew
from backend.dispatch import travel
from backend.dispatch.model import PRIORITY_RANK, Job, Route, Solution, Stop


@lru_cache(maxsize=200_000)
def _t(a: tuple[float, float], b: tuple[float, float]) -> int:
    return travel.minutes(a, b)


def _order(jobs: list[Job], order: str) -> list[Job]:
    far = dt.date.max
    if order == "fifo":
        return sorted(jobs, key=lambda j: (j.requested or far, j.id))
    return sorted(jobs, key=lambda j: (PRIORITY_RANK[j.priority], j.due or far, -j.weight, j.requested or far, j.id))


def _svc(j: Job) -> int:
    return j.service_min + travel.PARK_MIN


def _travel_of(depot, seq: list[Job]) -> int:
    pts = [depot] + [j.point for j in seq] + [depot]
    return sum(_t(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _two_opt(depot, seq: list[Job]) -> list[Job]:
    """Reverse segments while it shortens the loop (first-improvement)."""
    if len(seq) < 4:
        return seq
    route = list(range(len(seq)))
    improved = True
    while improved:
        improved = False
        p = [depot] + [seq[i].point for i in route] + [depot]
        for i in range(1, len(p) - 2):
            for k in range(i + 1, len(p) - 1):
                delta = (_t(p[i - 1], p[k]) + _t(p[i], p[k + 1])) - (_t(p[i - 1], p[i]) + _t(p[k], p[k + 1]))
                if delta < 0:
                    route[i - 1:k] = reversed(route[i - 1:k])
                    improved = True
                    break
            if improved:
                break
    return [seq[i] for i in route]


def solve(jobs: list[Job], crews: list[Crew], plan_date: dt.date, *, overtime: dict[str, int] | None = None,
          order: str = "priority") -> Solution:
    t0 = time.time()
    overtime = overtime or {}
    seqs: dict[str, list[Job]] = {c.id: [] for c in crews}
    used: dict[str, int] = {c.id: 0 for c in crews}          # travel + service minutes so far
    caps = {c.id: c.capacity_min + int(overtime.get(c.id, 0)) for c in crews}
    depots = {c.id: (c.depot.lat, c.depot.lon) for c in crews}
    unassigned = []
    for job in _order(jobs, order):
        best = None
        for c in crews:
            if job.lock_crew and job.lock_crew != c.id:
                continue
            seq, dep = seqs[c.id], depots[c.id]
            pts = [dep] + [j.point for j in seq] + [dep]
            for pos in range(len(pts) - 1):
                delta = _t(pts[pos], job.point) + _t(job.point, pts[pos + 1]) - _t(pts[pos], pts[pos + 1])
                if used[c.id] + delta + _svc(job) <= caps[c.id] and (best is None or delta < best[0]):
                    best = (delta, c.id, pos)
            if order == "fifo" and best is not None:
                break  # FIFO baseline: first crew with room, no shopping around
        if best is None:
            unassigned.append(job.id)
        else:
            delta, cid, pos = best
            seqs[cid].insert(pos, job)
            used[cid] += delta + _svc(job)

    routes = []
    for c in crews:
        seq = seqs[c.id] if order == "fifo" else _two_opt(depots[c.id], seqs[c.id])
        r = Route(c.id, capacity_min=c.capacity_min)
        clock, here = 0, depots[c.id]
        for j in seq:
            leg = _t(here, j.point)
            clock += leg
            r.stops.append(Stop(j.id, clock, clock + _svc(j), leg))
            r.travel_min += leg
            r.work_min += _svc(j)
            clock += _svc(j)
            here = j.point
        back = _t(here, depots[c.id])
        r.travel_min += back
        r.end_min = clock + back
        r.overtime_min = max(0, r.end_min - c.capacity_min)
        routes.append(r)
    return Solution(routes, unassigned, "fifo" if order == "fifo" else "greedy", time.time() - t0)


def baseline(jobs: list[Job], crews: list[Crew], plan_date: dt.date) -> Solution:
    """First come, first served: what the day looks like without a planner."""
    return solve(jobs, crews, plan_date, order="fifo")
