"""Mission Continues v2: the fleet simulation and the what-if planner.

A fake wall clock drives the sim, so every test is exact and instant.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mission-continues" / "backend"))

from planner import Planner  # noqa: E402
from sim import INF, InvalidAction, Mission, StaleRevision, edge_key, load_scenario  # noqa: E402

SC = load_scenario()
RATE = SC["pacing"]["rate"]
JAM, BREAK = SC["scheduled"]
MENU = {e["id"]: e for e in SC["menu"]}


class World:
    def __init__(self):
        self.wall = 1000.0
        self.m = Mission(clock=lambda: self.wall)
        self.p = Planner(self.m)

    def at(self, sim_min: float) -> "World":
        self.wall += (sim_min - self.m.sim_now()) / RATE
        return self

    def fire(self, ev: dict) -> "World":
        self.m.apply_event(dict(ev))
        return self


@pytest.fixture
def w():
    return World()


def stop_named(m, name):
    return next(s for s, v in m.stops.items() if v["name"] == name)


# ── baseline ────────────────────────────────────────────────────────────────

def test_baseline_every_delivery_is_on_time_and_cases_balance(w):
    m = w.m
    assert not m.at_risk()
    assert m.cases()["total"] == SC["depot"]["cases"]
    assert all(t["route"][0]["node"] == m.depot and t["route"][-1]["node"] == m.depot
               for t in m.trucks.values() if not t["spare"])
    spare = m.trucks["SP"]
    assert spare["status"] == "standby" and spare["route"][0]["node"] == SC["trucks"]["SP"]["base"]


def test_the_story_needs_its_stops_and_wording():
    names = {s["name"] for s in SC["stops"].values()}
    assert len(names) == 14 and {"Harbor Pharmacy", "Lakeside Grill", "Sunrise Clinic"} <= names
    text = json.dumps(SC).lower()
    assert "shelter" not in text and "commander" not in text and "kits" not in text


def test_a_run_with_no_events_delivers_everything_on_time(w):
    w.at(200)
    k = w.m.kpis()
    assert k["delivered"] == k["on_time"] == 14 and w.m.finished()
    assert w.m.cases()["total"] == SC["depot"]["cases"]


def test_trucks_are_where_their_timeline_says(w):
    m = w.m
    t1 = m.trucks["T1"]
    wp = next(x for x in t1["route"] if x.get("stop"))
    w.at(wp["start"] + 0.5)          # mid-delivery
    assert m.truck_xy(t1, m.sim_now()) == list(m.g.pos[wp["node"]])
    assert not m.stop_status()[wp["stop"]]["delivered"]
    w.at(wp["dep"] + 0.01)
    assert m.stop_status()[wp["stop"]]["delivered"]


# ── the scheduled jam: an automatic fix ─────────────────────────────────────

def test_jam_makes_truck3_late_and_a_reroute_fixes_it_within_policy(w):
    w.at(JAM["at"]).fire(JAM)
    risk = w.m.at_risk()
    assert risk and all(w.m.stop_status()[s]["truck"] == "T3" for s in risk)
    assert all(w.m.stop_status()[s]["late_min"] > 5 for s in risk), "the jam must be worth reacting to"
    plan = w.p.try_reroute("Truck 3")
    assert not plan["impacts"]["misses"] and plan["auto_ok"], plan["needs_approval"]
    w.m.commit(plan, w.m.revision)
    assert not w.m.at_risk()
    route = w.m.trucks["T3"]["route"]
    jammed = {edge_key(*e) for e in JAM["edges"]}
    i0 = next(i for i, x in enumerate(route) if x["t"] >= JAM["at"])
    assert not any(edge_key(a["node"], b["node"]) in jammed for a, b in zip(route[i0:], route[i0 + 1:]))


def test_jams_clear_on_schedule(w):
    w.at(JAM["at"]).fire(JAM)
    w.at(JAM["at"] + JAM["duration"] + 0.1)
    assert w.m.expire_jams() and not w.m.cond.jams


# ── the scheduled breakdown: a human decision ───────────────────────────────

def test_breakdown_strands_its_orders_and_its_cases(w):
    w.at(BREAK["at"]).fire(BREAK)
    m = w.m
    t4 = m.trucks["T4"]
    assert t4["status"] == "broken down" and t4["route"][-1]["dep"] == INF
    stranded = m.at_risk()
    assert {m.stops[s]["name"] for s in stranded} == {"Harbor Pharmacy", "Lakeside Grill", "Sunrise Clinic"}
    assert all(m.stops[s]["truck"] is None for s in stranded)
    assert m.cases()["total"] == SC["depot"]["cases"]


def test_breakdown_offers_a_real_tradeoff_and_neither_side_is_automatic(w):
    w.at(JAM["at"]).fire(JAM)
    w.m.commit(w.p.try_reroute("T3"), w.m.revision)
    w.at(BREAK["at"]).fire(BREAK)
    m, p = w.m, w.p
    spare = p.try_dispatch_spare(m.at_risk())
    assert not spare["impacts"]["misses"] and not spare["impacts"]["unserved"]
    assert not spare["auto_ok"] and "uses the spare truck" in spare["needs_approval"]
    a = p.try_reassign("Harbor Pharmacy", "Truck 2")
    b = p.try_reassign("Sunrise Clinic", "Truck 2", on_plan=a["id"])
    keep = p.try_reassign("Lakeside Grill", "Truck 1", on_plan=b["id"])
    assert keep["impacts"]["misses"] == [stop_named(m, "Lakeside Grill")] and not keep["impacts"]["spare_used"]
    assert not keep["auto_ok"]
    best = p.greedy()
    assert Planner.rank(best) <= Planner.rank(spare)


def test_capacity_is_enforced(w):
    w.at(BREAK["at"]).fire(BREAK)
    with pytest.raises(InvalidAction, match="spare cases"):
        w.p.try_reassign("Lakeside Grill", "Truck 3")


def test_breakdown_mid_delivery_finishes_that_delivery(w):
    t1 = w.m.trucks["T1"]
    wp = next(x for x in t1["route"] if x.get("stop"))
    w.at(wp["start"] + 0.5).fire({"type": "breakdown", "truck": "T1"})
    w.at(wp["dep"] + 0.1)
    assert w.m.stop_status()[wp["stop"]]["delivered"]


# ── closures and orders ─────────────────────────────────────────────────────

def test_a_closed_bridge_holds_trucks_short_of_it_and_rerouting_avoids_it(w):
    w.at(5).fire(MENU["close_central"])
    m = w.m
    blocked = [t for t in m.trucks.values() if any(x.get("blocked") for x in t["route"])]
    assert blocked
    for s in m.at_risk():
        assert m.stop_status()[s]["state"] == "blocked"
    tid = blocked[0]["id"]
    plan = w.p.try_reroute(tid)
    r = plan["trucks"][tid]["route"]
    assert not any(edge_key(a["node"], b["node"]) == edge_key("D3", "E3")
                   for a, b in zip(r, r[1:]) if a["node"] and b["node"])


def test_a_rush_order_waits_unassigned_until_someone_takes_it(w):
    w.at(18).fire(MENU["rush_station"])
    m = w.m
    assert m.at_risk() == ["r1"] and m.stop_status()["r1"]["state"] == "unassigned"
    g = w.p.greedy()
    assert g["auto_ok"], "an easy rush order is the agent's to accept"
    w.m.commit(g, w.m.revision)
    assert not w.m.at_risk()


# ── plans: stale, chained, described ────────────────────────────────────────

def test_a_plan_from_an_older_state_cannot_be_committed(w):
    w.at(JAM["at"]).fire(JAM)
    plan = w.p.try_reroute("T3")
    w.at(JAM["at"] + 1).fire(MENU["close_south"])
    with pytest.raises(StaleRevision):
        w.m.commit(plan, w.m.revision)
    with pytest.raises(InvalidAction, match="out of date"):
        w.p.try_reroute("T2", on_plan=plan["id"])


def test_superseded_moves_drop_out_of_the_description(w):
    w.at(18).fire(MENU["rush_station"])
    a = w.p.try_reassign("Union Station Café", "Truck 2")
    b = w.p.try_dispatch_spare(["Union Station Café"], on_plan=a["id"])
    assert b["actions"] == ["send the spare truck to Union Station Café"]


def test_unknown_names_are_rejected(w):
    with pytest.raises(InvalidAction):
        w.p.try_reroute("Truck 9")
    with pytest.raises(InvalidAction):
        w.p.try_reassign("Nowhere Café", "Truck 1")


def test_reset_restores_the_start_and_invalidates_old_revisions(w):
    w.at(BREAK["at"]).fire(BREAK)
    old = w.m.revision
    w.m.reset()
    assert w.m.revision > old and not w.m.at_risk() and w.m.trucks["T4"]["status"] == "en route"


def test_full_story_with_fixes_conserves_every_case(w):
    for ev in (JAM, BREAK):
        w.at(ev["at"]).fire(ev)
        g = w.p.greedy()
        w.m.commit(g, w.m.revision)
        assert w.m.cases()["total"] == SC["depot"]["cases"]
    w.at(200)
    k = w.m.kpis()
    assert k["delivered"] == 14 and k["on_time"] == 14
    assert w.m.cases()["total"] == SC["depot"]["cases"]


def test_the_simulation_is_deterministic():
    out = []
    for _ in range(2):
        x = World()
        for ev in (JAM, BREAK):
            x.at(ev["at"]).fire(ev)
            g = x.p.greedy()
            out.append((tuple(g["actions"]), g["impacts"]["extra_drive_min"]))
            x.m.commit(g, x.m.revision)
    assert out[:2] == out[2:]


def test_a_truck_that_breaks_down_mid_delivery_is_not_asked_to_be_rescued(w):
    """Regression: Central Bridge closed early, Truck 4 rerouted, then the
    scheduled breakdown caught it serving Market Hall. Market Hall was marked
    stranded although it was about to be delivered, and the agent burned its
    whole step budget trying to move it."""
    w.at(5).fire(MENU["close_central"])
    w.m.commit(w.p.try_reroute("T4"), w.m.revision)
    w.at(BREAK["at"]).fire(BREAK)
    hall = stop_named(w.m, "Market Hall")
    assert hall not in w.m.at_risk()
    w.at(BREAK["at"] + 5)
    assert w.m.stop_status()[hall]["delivered"]


def test_a_delivery_finishing_on_a_broken_truck_counts_as_served_in_plans(w):
    """Regression (device check, 'downtown jam 4'): plans reported Market Hall as
    undelivered although the broken truck was finishing it, and the agent chased it."""
    w.at(4).fire(MENU["jam_downtown"])
    g = w.p.greedy()
    if g:
        w.m.commit(g, w.m.revision)
    w.at(BREAK["at"]).fire(BREAK)
    hall = stop_named(w.m, "Market Hall")
    if hall in w.m.at_risk():
        pytest.skip("Truck 4 had not reached Market Hall in this timing")
    spare = w.p.try_dispatch_spare(w.m.at_risk())
    assert hall not in spare["impacts"]["unserved"]
