"""Route a program's SIMULATED crews for one day.

OR-Tools RoutingModel, one vehicle per crew, each starting and ending at its
own depot. The single dimension is shift time: travel plus on-site service
must fit the crew's capacity (plus any overtime the planner granted). Every
job is optional, with a drop penalty that scales with its priority, how many
requests it stands for, and whether it is already due -- so the solver keeps
P1s and overdue work first and drops routine work when the day is full.

Two modes:
  deterministic=True   PATH_CHEAPEST_ARC + GREEDY_DESCENT, one worker. The same
                       input gives the same routes, which is what the what-if
                       comparison and the drafts need.
  deterministic=False  guided local search inside the time limit, for the
                       planner agent's `solve`. Better routes, may vary.

If OR-Tools is missing or fails, greedy.solve (insertion + 2-opt) answers
instead and the Solution says so.
"""

from __future__ import annotations

import datetime as dt
import logging
import time

from backend.crews import Crew
from backend.dispatch import greedy, travel
from backend.dispatch.model import Job, Route, Solution, Stop

logger = logging.getLogger("louisville-311.solver")

try:  # pragma: no cover - availability depends on the image
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    HAVE_ORTOOLS = True
except ImportError:  # pragma: no cover
    HAVE_ORTOOLS = False


def solve(jobs: list[Job], crews: list[Crew], plan_date: dt.date, *, time_limit_s: float = 2.0,
          deterministic: bool = True, overtime: dict[str, int] | None = None,
          use_ortools: bool = True) -> Solution:
    overtime = overtime or {}
    if not crews:
        return Solution([], [j.id for j in jobs], "none", 0.0, "no crews in this program")
    if not jobs:
        return Solution([Route(c.id, capacity_min=c.capacity_min) for c in crews], [], "none", 0.0)
    if use_ortools and HAVE_ORTOOLS:
        try:
            return _ortools(jobs, crews, plan_date, time_limit_s, deterministic, overtime)
        except Exception as e:  # noqa: BLE001 -- never leave the planner with no plan
            logger.warning("OR-Tools failed (%s); using the greedy fallback", e)
            sol = greedy.solve(jobs, crews, plan_date, overtime=overtime)
            sol.note = f"OR-Tools failed ({e}); greedy fallback"
            return sol
    sol = greedy.solve(jobs, crews, plan_date, overtime=overtime)
    sol.note = "OR-Tools unavailable; greedy fallback" if use_ortools else sol.note
    return sol


def _ortools(jobs, crews, plan_date, time_limit_s, deterministic, overtime) -> Solution:
    t0 = time.time()
    n_crews = len(crews)
    # Node layout: one start node per crew (its depot), then the jobs. Ends
    # reuse the start nodes, so each crew returns to its own yard.
    points = [(c.depot.lat, c.depot.lon) for c in crews] + [j.point for j in jobs]
    service = [0] * n_crews + [j.service_min + travel.PARK_MIN for j in jobs]
    tm = travel.matrix(points)

    manager = pywrapcp.RoutingIndexManager(len(points), n_crews, list(range(n_crews)), list(range(n_crews)))
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(i, j):
        a, b = manager.IndexToNode(i), manager.IndexToNode(j)
        return tm[a][b] + service[a]

    def travel_cb(i, j):
        return tm[manager.IndexToNode(i)][manager.IndexToNode(j)]

    t_idx = routing.RegisterTransitCallback(time_cb)
    c_idx = routing.RegisterTransitCallback(travel_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(c_idx)
    caps = [c.capacity_min + int(overtime.get(c.id, 0)) for c in crews]
    routing.AddDimensionWithVehicleCapacity(t_idx, 0, caps, True, "Time")

    crew_index = {c.id: k for k, c in enumerate(crews)}
    for k, j in enumerate(jobs):
        idx = manager.NodeToIndex(n_crews + k)
        routing.AddDisjunction([idx], j.penalty(plan_date))
        if j.lock_crew and j.lock_crew in crew_index:
            routing.SetAllowedVehiclesForIndex([crew_index[j.lock_crew]], idx)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = (routing_enums_pb2.LocalSearchMetaheuristic.GREEDY_DESCENT if deterministic
                                         else routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
    params.time_limit.FromMilliseconds(int(time_limit_s * 1000))
    if hasattr(params, "number_of_workers"):
        params.number_of_workers = 1  # one worker keeps the deterministic mode deterministic
    sol = routing.SolveWithParameters(params)
    if sol is None:
        raise RuntimeError("no solution found")

    dim = routing.GetDimensionOrDie("Time")
    routes, assigned = [], set()
    for v, crew in enumerate(crews):
        r = Route(crew.id, capacity_min=crew.capacity_min)
        idx = routing.Start(v)
        prev_node = manager.IndexToNode(idx)
        while not routing.IsEnd(idx):
            idx = sol.Value(routing.NextVar(idx))
            node = manager.IndexToNode(idx)
            if routing.IsEnd(idx):
                r.travel_min += tm[prev_node][node]
                r.end_min = sol.Value(dim.CumulVar(idx))
                break
            job = jobs[node - n_crews]
            leg = tm[prev_node][node]
            arrive = sol.Value(dim.CumulVar(idx))
            r.stops.append(Stop(job.id, arrive, arrive + service[node], leg))
            r.travel_min += leg
            r.work_min += service[node]
            assigned.add(job.id)
            prev_node = node
        r.overtime_min = max(0, r.end_min - crew.capacity_min)
        routes.append(r)
    unassigned = [j.id for j in jobs if j.id not in assigned]
    return Solution(routes, unassigned, "ortools", time.time() - t0)
