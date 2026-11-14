"""Mission Continues: the deterministic simulation (spec §13, automated checks).

A fake wall clock drives the sim, so every test is exact and instant.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mission-continues" / "backend"))

from sim import InvalidAction, Mission, StaleRevision, edge_key, leg_s, load_scenario  # noqa: E402

SC = load_scenario()
MILL = edge_key(*next(b for b in SC["bridges"] if b["id"] == SC["disruption"]["bridge"])["edge"])
N_DEADLINE = SC["shelters"]["N"]["deadline_min"]
S_DEADLINE = SC["shelters"]["S"]["deadline_min"]


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clk():
    return FakeClock()


@pytest.fixture
def m(clk):
    return Mission(clock=clk)


def closed(m, clk, wait_s=0.0):
    clk.t += wait_s
    m.close_bridge(m.revision)
    return m


# ── baseline ────────────────────────────────────────────────────────────────

def test_baseline_deliveries_are_on_time_and_inventory_balances(m):
    d = m.deliveries()
    assert d["N"]["vehicle"] == "t1" and d["S"]["vehicle"] == "t2"
    assert d["N"]["eta"] < N_DEADLINE and d["S"]["eta"] < S_DEADLINE
    inv = m.inventory()
    assert inv["depot"] == 4 and inv["on_vehicles"] == {"t1": 4, "t2": 4, "r": 0}
    assert inv["total"] == SC["depot"]["total_kits"] == 12
    assert m.snapshot()["reserve"] == "available"


def test_original_routes_are_the_shortest_and_truck1_crosses_the_bridge(m):
    names = m.vehicles["t1"]["leg"]["names"]
    assert any(edge_key(a, b) == MILL for a, b in zip(names, names[1:]))
    names2 = m.vehicles["t2"]["leg"]["names"]
    assert not any(edge_key(a, b) == MILL for a, b in zip(names2, names2[1:])), "Truck 2 must be unaffected"


def test_the_scene_waits_at_the_decision_point_instead_of_crossing(m, clk):
    clk.t += 3600  # an hour with nobody at the booth
    t1 = m.vehicles["t1"]["leg"]
    assert leg_s(t1, m.sim_now()) == pytest.approx(SC["vehicles"]["t1"]["hold_at"])
    assert m.sim_now() == pytest.approx(m.cap)
    m.close_bridge(m.revision)   # still a valid closure


# ── disruption ──────────────────────────────────────────────────────────────

def test_closure_pauses_the_clock_and_marks_north_late(m, clk):
    closed(m, clk, wait_s=5)
    t = m.sim_now()
    clk.t += 120
    assert m.sim_now() == t, "the clock must stay paused while the visitor decides"
    n = m.deliveries()["N"]
    assert n["late_min"] > 0 and not n["delivered"]


def test_closed_bridge_is_excluded_from_every_candidate_route(m, clk):
    closed(m, clk)
    assert set(m.candidates) == {"detour", "reserve"}
    for c in m.candidates.values():
        for leg in c["legs"].values():
            names = [n for n in leg["names"] if n]
            assert not any(edge_key(a, b) == MILL for a, b in zip(names, names[1:]))


# The tradeoff must hold wherever in the window the visitor closes the bridge.
@pytest.mark.parametrize("wait_s", [0, 5, 10, 20, 30, 600])
def test_detour_is_late_and_reserve_is_on_time_across_the_closure_window(m, clk, wait_s):
    closed(m, clk, wait_s)
    det, res = m.candidates["detour"]["impacts"], m.candidates["reserve"]["impacts"]
    assert det["north_late_min"] > 0.5, "detour must visibly miss North's target"
    assert res["north_late_min"] < -0.5, "reserve must visibly make North's target"
    assert det["reserve_after"] == "available" and res["reserve_after"] == "committed"
    assert det["other_etas"]["S"] < S_DEADLINE and res["other_etas"]["S"] < S_DEADLINE


def test_detour_arrival_equals_route_length_over_speed(m, clk):
    closed(m, clk)
    t = m.sim_now()
    leg = m.candidates["detour"]["legs"]["t1"]
    assert m.candidates["detour"]["impacts"]["north_eta"] == pytest.approx(t + leg["length"] / SC["speed"])
    from sim import leg_locate
    here, _ = leg_locate(m.vehicles["t1"]["leg"], m.vehicles["t1"]["leg"]["s0"])
    assert leg["points"][0] == pytest.approx(here), "the detour must start where Truck 1 stands"


# ── apply: detour ───────────────────────────────────────────────────────────

def test_detour_keeps_load_and_assignment_and_leaves_reserve(m, clk):
    closed(m, clk)
    eta = m.candidates["detour"]["impacts"]["north_eta"]
    m.apply(m.revision, "detour")
    assert m.vehicles["t1"]["assignment"] == "N" and m.vehicles["t1"]["kits"] == 4
    assert m.vehicles["r"]["status"] == "available" and m.depot_kits == 4
    assert m.deliveries()["N"]["eta"] == pytest.approx(eta)


# ── apply: reserve ──────────────────────────────────────────────────────────

def test_reserve_dispatch_loads_depot_stock_and_cancels_truck1(m, clk):
    closed(m, clk)
    eta = m.candidates["reserve"]["impacts"]["north_eta"]
    m.apply(m.revision, "reserve")
    r, t1 = m.vehicles["r"], m.vehicles["t1"]
    assert r["kits"] == 4 and r["kits"] <= r["capacity"] and r["assignment"] == "N" and r["status"] == "committed"
    assert m.depot_kits == 0
    assert t1["assignment"] is None and t1["kits"] == 4 and t1["status"] == "returning"
    assert t1["leg"]["names"][-1] == SC["depot"]["node"]
    d = m.deliveries()
    assert d["N"]["vehicle"] == "r" and d["N"]["eta"] == pytest.approx(eta)


def test_no_duplicate_delivery_and_kits_are_conserved_to_the_end(m, clk):
    closed(m, clk)
    m.apply(m.revision, "reserve")
    for _ in range(40):
        clk.t += 1
        inv = m.inventory()
        assert inv["total"] == 12 and inv["depot"] >= 0
        assert all(k >= 0 for k in inv["on_vehicles"].values())
        assert sum(1 for v in m.vehicles.values() if v["assignment"] == "N") == 1
    d = m.deliveries()
    assert d["N"]["delivered"] and d["S"]["delivered"]
    assert m.inventory()["delivered"] == {"N": 4, "S": 4}
    assert m.inventory()["on_vehicles"]["t1"] == 4


@pytest.mark.parametrize("cand,late", [("detour", True), ("reserve", False)])
def test_completed_outcome_matches_the_projection(m, clk, cand, late):
    closed(m, clk)
    projected = m.candidates[cand]["impacts"]["north_eta"]
    m.apply(m.revision, cand)
    assert not m.deliveries()["N"]["delivered"], "must not claim completion before the sim reaches it"
    clk.t += 60
    n = m.deliveries()["N"]
    assert n["delivered"] and n["eta"] == pytest.approx(projected) and (n["late_min"] > 0) is late


# ── revisions, stale and invalid requests ───────────────────────────────────

def test_repeated_click_is_rejected_as_stale(m, clk):
    rev = m.revision
    m.close_bridge(rev)
    with pytest.raises(StaleRevision):
        m.close_bridge(rev)


def test_apply_with_stale_revision_or_unknown_candidate_is_rejected(m, clk):
    stale = m.revision
    closed(m, clk)
    with pytest.raises(StaleRevision):
        m.apply(stale, "reserve")
    with pytest.raises(InvalidAction):
        m.apply(m.revision, "airlift")
    with pytest.raises(InvalidAction):
        m.apply(m.revision, "__init__")
    assert m.phase == "decision" and m.depot_kits == 4, "a rejected apply must change nothing"


def test_reset_invalidates_everything_from_before_it(m, clk):
    closed(m, clk)
    before = m.revision
    m.reset()
    assert m.revision > before
    with pytest.raises(StaleRevision):
        m.apply(before, "reserve")
    assert m.phase == "underway" and m.depot_kits == 4 and not m.closed
    assert m.vehicles["r"]["status"] == "available"


def test_reset_mid_execution_restores_the_baseline(m, clk):
    closed(m, clk)
    m.apply(m.revision, "reserve")
    clk.t += 3
    m.reset()
    assert m.snapshot()["deliveries"]["N"]["vehicle"] == "t1"
    assert m.sim_now() == pytest.approx(SC["start_min"])


def test_clock_stops_when_the_last_vehicle_arrives(m, clk):
    closed(m, clk)
    m.apply(m.revision, "reserve")
    clk.t += 3600
    last = max(m.deliveries()[s]["eta"] for s in ("N", "S"))
    t1_home = m.vehicles["t1"]["leg"]
    assert m.sim_now() == pytest.approx(max(last, t1_home["depart"] + t1_home["length"] / SC["speed"]))


def test_twenty_cycles_are_identical(clk):
    """Spec §13 asks for 20 walkthrough-and-reset cycles; the sim half is automatable."""
    m = Mission(clock=clk)
    seen = set()
    for i in range(20):
        cand = ("detour", "reserve")[i % 2]
        m.close_bridge(m.revision)
        imp = m.candidates[cand]["impacts"]
        m.apply(m.revision, cand)
        clk.t += 60
        seen.add((cand, round(imp["north_eta"], 6), m.inventory()["total"]))
        m.reset()
    assert len(seen) == 2


def test_snapshot_is_json_serialisable(m, clk):
    import json
    json.dumps(m.snapshot())
    closed(m, clk)
    json.dumps(m.snapshot())
    json.dumps(m.scenario_public())
