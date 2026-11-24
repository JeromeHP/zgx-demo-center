"""Louisville 311 scheduling: OR-Tools routing, the greedy fallback, the FIFO
baseline, hotspot sweeps and appointment slots. Synthetic jobs; needs h3
(and ortools for the OR-Tools cases) -- run in the demo image."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pytest

pytest.importorskip("h3")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

model, solver, greedy, clusters, appointments, travel, crews_mod = load(
    "backend.dispatch.model", "backend.dispatch.solver", "backend.dispatch.greedy", "backend.dispatch.clusters",
    "backend.dispatch.appointments", "backend.dispatch.travel", "backend.crews")
Job = model.Job
CFG = Path(__file__).resolve().parents[1] / "louisville-311" / "config"
D = dt.date(2026, 11, 12)
needs_ortools = pytest.mark.skipif(not solver.HAVE_ORTOOLS, reason="ortools not installed")


def crews(n=3, minutes=0):
    return crews_mod.CrewBook(CFG / "crews.yaml").crews_for("code_enforcement", extra_crews=n - 8, extra_minutes=minutes)


def jobs(n=60, svc=30, seed=0):
    out = []
    for i in range(n):
        lat = 38.15 + ((i * 37 + seed) % 23) * 0.009
        lon = -85.85 + ((i * 53 + seed) % 29) * 0.010
        pri = ("P1", "P2", "P3", "P4")[i % 4] if i % 9 == 0 else "P3"
        out.append(Job(f"J{i:03d}", lat, lon, svc, pri, D + dt.timedelta(days=i % 5 - 1), D - dt.timedelta(days=60 - i), "Exterior"))
    return out


def _check_capacity(sol, cs, overtime=None):
    caps = {c.id: c.capacity_min + (overtime or {}).get(c.id, 0) for c in cs}
    for r in sol.routes:
        assert r.end_min <= caps[r.crew_id], (r.crew_id, r.end_min, caps[r.crew_id])
        assert r.work_min + r.travel_min == r.end_min


@pytest.mark.parametrize("use_ortools", [pytest.param(True, marks=needs_ortools), False])
def test_routes_respect_shift_capacity_and_return_to_depot(use_ortools):
    cs, js = crews(3), jobs(80)
    sol = solver.solve(js, cs, D, use_ortools=use_ortools, time_limit_s=2)
    _check_capacity(sol, cs)
    assert sol.solver == ("ortools" if use_ortools else "greedy")
    assigned = sol.assigned_ids()
    assert assigned and assigned.isdisjoint(sol.unassigned) and len(assigned) + len(sol.unassigned) == len(js)


@needs_ortools
def test_p1_and_overdue_work_is_kept_when_the_day_is_full():
    cs, js = crews(2), jobs(90)
    sol = solver.solve(js, cs, D, time_limit_s=2)
    m = sol.metrics(js, D)
    assert m["p1_assigned"] == m["p1_total"] > 0
    assert m["unassigned_jobs"] > 0  # the day really is full


@needs_ortools
def test_locked_jobs_go_to_their_crew_and_overtime_extends_capacity():
    cs, js = crews(3), jobs(40)
    js[5] = Job(**{**js[5].__dict__, "lock_crew": cs[2].id})
    sol = solver.solve(js, cs, D, overtime={cs[0].id: 90})
    assert sol.crew_of().get(js[5].id) == cs[2].id
    _check_capacity(sol, cs, {cs[0].id: 90})


@needs_ortools
def test_deterministic_mode_is_repeatable_for_what_if():
    cs, js = crews(3), jobs(70)
    a = solver.solve(js, cs, D, deterministic=True).to_dict()
    b = solver.solve(js, cs, D, deterministic=True).to_dict()
    a.pop("seconds"), b.pop("seconds")
    assert a == b


@needs_ortools
def test_more_crews_never_serve_fewer_requests():
    js = jobs(120)
    few = solver.solve(js, crews(2), D).metrics(js, D)["assigned_requests"]
    more = solver.solve(js, crews(4), D).metrics(js, D)["assigned_requests"]
    assert more > few


def test_planner_beats_fifo_on_p1_and_travel():
    cs, js = crews(2), jobs(90)
    plan = greedy.solve(js, cs, D).metrics(js, D)
    fifo = greedy.baseline(js, cs, D).metrics(js, D)
    assert plan["p1_assigned"] >= fifo["p1_assigned"]
    assert plan["travel_min"] / max(1, plan["assigned_jobs"]) < fifo["travel_min"] / max(1, fifo["assigned_jobs"])


def test_no_crews_or_no_jobs():
    assert solver.solve(jobs(3), [], D).unassigned == ["J000", "J001", "J002"]
    assert solver.solve([], crews(2), D).routes and not solver.solve([], crews(2), D).unassigned


def test_hotspots_merge_into_one_sweep_stop():
    base = (38.2400, -85.7800)
    js = [Job(f"D{i}", base[0] + i * 0.0001, base[1], 30, "P3" if i else "P2", D + dt.timedelta(days=i), D, "Illegal Dumping")
          for i in range(5)] + [Job("FAR", 38.1, -85.6, 30, "P3", D, D, "Illegal Dumping")]
    found = clusters.find(js, min_size=3)
    assert len(found) == 1 and found[0]["n"] == 5
    merged = clusters.merge(js, found[0])
    stop = next(j for j in merged if j.id == found[0]["id"])
    assert len(merged) == 2 and stop.weight == 5 and stop.priority == "P2" and stop.due == D
    assert stop.service_min == 30 + 4 * clusters.EXTRA_PER_REPORT
    assert set(clusters.unpack(stop)) == {f"D{i}" for i in range(5)}


def test_appointments_fill_zone_day_slots_after_the_lead_time():
    cb = crews_mod.CrewBook(CFG / "crews.yaml")
    depots = [cb.depots[d] for d in cb.programs["bulk_dumping"]["depots"]]
    cfg = {"slots_per_zone_day": 2, "lead_days": 2, "days": ["Mon", "Tue", "Wed", "Thu", "Fri"]}
    c = cb.depots["C"]
    js = [Job(f"L{i}", c.lat + i * 1e-4, c.lon, 12, "P3", None, D, "Large Item Appointment") for i in range(5)]
    out = appointments.allocate(js, depots, D, cfg)
    days = sorted(d for d, _ in out["booked"].values())
    # Thu Nov 12 + 2 lead days = Sat -> first slots Mon Nov 16, two per day.
    assert days == [dt.date(2026, 11, 16)] * 2 + [dt.date(2026, 11, 17)] * 2 + [dt.date(2026, 11, 18)]
    assert all(d.weekday() < 5 for d in days) and not out["unbooked"]


def test_travel_model_is_sane():
    downtown, east = (38.2527, -85.7585), (38.2350, -85.6000)
    assert travel.minutes(downtown, downtown) == 0
    assert 15 <= travel.minutes(downtown, east) <= 35   # ~14 km by road at suburban speed


def test_hotspot_ids_are_unique_even_in_one_h3_neighbourhood():
    """Regression: ids built from the H3 cell suffix collided (res-9 cells end
    in padding digits), and a colliding sweep stop silently dropped another
    cluster's requests -- P1s included."""
    js = []
    for c in range(30):
        lat, lon = 38.20 + (c // 6) * 0.01, -85.80 + (c % 6) * 0.01
        js += [Job(f"C{c}-{i}", lat + i * 1e-4, lon, 30, "P1" if c == 7 and i == 0 else "P3", D, D, "Illegal Dumping")
               for i in range(3)]
    found = clusters.find(js, min_size=3)
    assert len(found) == 30 and len({h["id"] for h in found}) == 30
    merged = js
    for h in found:
        merged = clusters.merge(merged, h)
    members = [m for j in merged for m in clusters.unpack(j)]
    assert sorted(members) == sorted(j.id for j in js)            # every request still in the plan
    assert any(j.priority == "P1" for j in merged)
