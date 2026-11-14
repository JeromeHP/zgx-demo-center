"""Mission Continues — the delivery-fleet simulation.

This module owns every number the visitor sees: routes, arrival times,
delivery windows, cases on each truck, and what any proposed change would
do. The agent (agent.py) decides between options this module evaluated; it
never supplies a time, a route or a count.

Model
-----
* A road graph whose edges have a speed class (ring road, street, downtown).
  Conditions change it: a closed edge is removed, a jam multiplies its travel
  time until it clears.
* Each truck follows a route: a timeline of waypoints (node, arrive, depart).
  Its position at any time is interpolated from that timeline, and the page
  animates the same timeline -- one source for ETAs and motion.
* A delivery is served at max(arrival, window open) and takes service_min.
  It is late if service starts after the window closes.
* When conditions change, every truck keeps its PATH and is re-timed. A truck
  whose path crosses a closed road holds at the last intersection before it.
  Re-planning is the agent's job, not the simulation's.

One simulation clock drives everything. It runs at a scenario-configured rate
and pauses while the agent investigates or waits for a human, so the options
on screen stay true. Every mutation increments `revision`, which never
decreases, not even across a reset; a request carrying an old revision is
rejected.
"""

from __future__ import annotations

import copy
import heapq
import itertools
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Callable

SCENARIO_PATH = Path(__file__).resolve().parents[1] / "scenario" / "city.json"
INF = math.inf


class StaleRevision(Exception):
    """The request was made against a mission state that no longer exists."""


class InvalidAction(Exception):
    """Not valid in the current state, or names something unknown."""


def load_scenario(path: Path = SCENARIO_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def edge_key(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


# ── Road graph and conditions ────────────────────────────────────────────────

class Graph:
    def __init__(self, sc: dict):
        self.pos = {k: (float(v[0]), float(v[1])) for k, v in sc["nodes"].items()}
        self.base_speed = float(sc["speed"])
        self.class_speed = sc["road_classes"]
        self.adj: dict[str, list[tuple[str, float, str]]] = {k: [] for k in self.pos}
        self.cls: dict[str, str] = {}
        for a, b, cls in sc["roads"]:
            d = math.dist(self.pos[a], self.pos[b])
            self.adj[a].append((b, d, cls))
            self.adj[b].append((a, d, cls))
            self.cls[edge_key(a, b)] = cls

    def free_time(self, length: float, cls: str) -> float:
        return length / (self.base_speed * self.class_speed[cls])


class Conditions:
    """Closed edges and jams. Jams expire at `until` (sim minutes)."""

    def __init__(self):
        self.closed: set[str] = set()
        self.jams: dict[str, tuple[float, float]] = {}   # edge -> (factor, until)

    def factor(self, ek: str, t: float) -> float:
        if ek in self.closed:
            return INF
        j = self.jams.get(ek)
        return j[0] if j and t < j[1] else 1.0

    def copy(self) -> "Conditions":
        c = Conditions()
        c.closed, c.jams = set(self.closed), dict(self.jams)
        return c


def edge_time(g: Graph, cond: Conditions, a: str, b: str, length: float, cls: str, t: float) -> float:
    return g.free_time(length, cls) * cond.factor(edge_key(a, b), t)


def shortest(g: Graph, cond: Conditions, src: str, dst: str, t0: float) -> tuple[float, list[str]]:
    """Fastest path by travel time under current conditions (jam factor taken at
    the time each edge is entered). Raises InvalidAction if unreachable."""
    if src == dst:
        return 0.0, [src]
    best = {src: 0.0}
    prev: dict[str, str | None] = {src: None}
    heap = [(0.0, src)]
    done: set[str] = set()
    while heap:
        c, n = heapq.heappop(heap)
        if n in done:
            continue
        done.add(n)
        if n == dst:
            path = [n]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return c, path[::-1]
        for m, d, cls in g.adj[n]:
            w = edge_time(g, cond, n, m, d, cls, t0 + c)
            if w == INF:
                continue
            if c + w < best.get(m, INF):
                best[m], prev[m] = c + w, n
                heapq.heappush(heap, (c + w, m))
    raise InvalidAction(f"{dst} is unreachable from {src}")


def _edge(g: Graph, a: str, b: str) -> tuple[float, str]:
    for m, d, cls in g.adj[a]:
        if m == b:
            return d, cls
    raise KeyError(f"no road {a}-{b}")


# ── Routes ──────────────────────────────────────────────────────────────────
# A route is a list of waypoints: {"node", "t" (arrive), "dep" (depart),
# "stop" (stop id served here, or None)}. dep == INF means the truck holds.

def build_route(g: Graph, cond: Conditions, stops: dict, start_node: str, start_t: float,
                seq: list[str], depot: str, service_min: float) -> list[dict]:
    route = [{"node": start_node, "t": start_t, "dep": start_t, "stop": None}]
    cur, t = start_node, start_t
    for sid in seq + [None]:
        dst = stops[sid]["node"] if sid else depot
        _, path = shortest(g, cond, cur, dst, t)
        for a, b in zip(path, path[1:]):
            d, cls = _edge(g, a, b)
            t += edge_time(g, cond, a, b, d, cls, t)
            route.append({"node": b, "t": t, "dep": t, "stop": None})
        if sid:
            open_, _close = stops[sid]["window"]
            start = max(t, open_)
            if route[-1]["node"] == dst and route[-1]["stop"] is None:
                wp = route[-1]
            else:                       # two stops at one node, or start at the stop
                wp = {"node": dst, "t": t, "dep": t, "stop": None}
                route.append(wp)
            wp["stop"], wp["start"] = sid, start
            wp["dep"] = start + service_min
            t = wp["dep"]
        cur = dst
    return route


def retime(g: Graph, cond: Conditions, route: list[dict], i0: int, service_min: float,
           stops: dict) -> list[dict]:
    """Same path from waypoint i0, new times under current conditions. A closed
    road ahead makes the truck hold at the last intersection before it."""
    out = [dict(w) for w in route[: i0 + 1]]
    t = out[-1]["dep"]
    for j in range(i0 + 1, len(route)):
        w = route[j]
        prev = out[-1]
        d, cls = _edge(g, prev["node"], w["node"])
        dt = edge_time(g, cond, prev["node"], w["node"], d, cls, t)
        if dt == INF:
            prev["dep"] = INF
            prev["blocked"] = edge_key(prev["node"], w["node"])
            # Keep the unreachable remainder visible as "blocked" stops.
            for rest in route[j:]:
                out.append(dict(rest, t=INF, dep=INF, start=INF if rest.get("stop") else rest.get("start")))
            return out
        t += dt
        nw = dict(w, t=t, dep=t)
        if w.get("stop"):
            start = max(t, stops[w["stop"]]["window"][0])
            nw["start"], nw["dep"] = start, start + service_min
        nw.pop("blocked", None)
        out.append(nw)
        t = nw["dep"]
    return out


def position(route: list[dict], t: float) -> tuple[int, float]:
    """(index of the last waypoint reached, fraction along the next edge)."""
    if t <= route[0]["dep"]:
        return 0, 0.0
    for i in range(len(route) - 1):
        a, b = route[i], route[i + 1]
        if t <= a["dep"]:
            return i, 0.0
        if t < b["t"]:
            span = b["t"] - a["dep"]
            return i, (t - a["dep"]) / span if span > 0 and span != INF else 0.0
    return len(route) - 1, 0.0


def anchor(route: list[dict], t: float) -> int:
    """Where a new plan for this truck may start: the waypoint it is at, or the
    next intersection if it is mid-road (no U-turns mid-block)."""
    i, f = position(route, t)
    if f > 0 or (route[i]["dep"] < t and i + 1 < len(route)):
        return i + 1 if i + 1 < len(route) else i
    return i


def travel_minutes(route: list[dict], i0: int = 0) -> float:
    """Driving time from waypoint i0 to the end (waits and service excluded)."""
    tot = 0.0
    for a, b in zip(route[i0:], route[i0 + 1:]):
        if b["t"] == INF:
            return INF
        tot += b["t"] - a["dep"]
    return tot


# ── The mission ─────────────────────────────────────────────────────────────

class Mission:
    def __init__(self, scenario: dict | None = None, clock: Callable[[], float] = time.monotonic):
        self.sc = scenario or load_scenario()
        self.clock = clock
        self.g = Graph(self.sc)
        self.revision = 0
        self.events: deque = deque(maxlen=300)
        self._init_world()

    # ── clock ──
    def sim_now(self) -> float:
        if not self.running:
            return self.sim_anchor
        t = self.sim_anchor + (self.clock() - self.wall_anchor) * self.rate
        return min(t, self.cap) if self.cap is not None else t

    def _set_clock(self, running: bool) -> None:
        self.sim_anchor = self.sim_now()
        self.wall_anchor = self.clock()
        self.running = running

    def pause(self) -> None:
        if self.running:
            self._set_clock(False)

    def resume(self) -> None:
        if not self.running and not self.finished():
            self._set_clock(True)

    def log(self, kind: str, **detail) -> dict:
        e = {"revision": self.revision, "sim": round(self.sim_now(), 3), "kind": kind, **detail}
        self.events.append(e)
        return e

    # ── setup ──
    def _init_world(self) -> None:
        sc = self.sc
        self.revision += 1
        self.cond = Conditions()
        self.service = float(sc["service_min"])
        self.depot = sc["depot"]["node"]
        self.stops = {sid: dict(s, id=sid, truck=None, extra=False) for sid, s in sc["stops"].items()}
        self.trucks: dict[str, dict] = {}
        t0 = float(sc["start_min"])
        cases_out = 0
        for tid, tv in sc["trucks"].items():
            seq = list(tv.get("stops", []))
            for sid in seq:
                self.stops[sid]["truck"] = tid
            # A spare waits, preloaded, at its own yard; delivery trucks load at the depot.
            base = tv.get("base", self.depot)
            load = tv.get("load", 0) if tv.get("spare") else \
                sum(self.stops[s]["cases"] for s in seq) + tv.get("extra_cases", 0)
            depart = t0 + tv.get("depart_offset", 0)
            route = build_route(self.g, self.cond, self.stops, base, depart, seq, base, self.service) \
                if seq else [{"node": base, "t": depart, "dep": INF, "stop": None}]
            self.trucks[tid] = {"id": tid, "label": tv["label"], "capacity": tv["capacity"], "load": load,
                                "base": base,
                                "spare": bool(tv.get("spare")), "status": "standby" if tv.get("spare") else "en route",
                                "seq": seq, "route": route, "planned_travel": travel_minutes(route)}
            cases_out += load
        self.depot_cases = sc["depot"]["cases"] - cases_out
        self.fired: set[int] = set()
        self.sim_anchor, self.wall_anchor = t0, self.clock()
        self.running, self.rate, self.cap = True, sc["pacing"]["rate"], None
        self.log("mission_start")

    def reset(self) -> None:
        self._init_world()   # revision keeps climbing: pre-reset requests go stale

    def _require(self, revision: int) -> None:
        if revision != self.revision:
            raise StaleRevision(f"revision {revision} is stale (current {self.revision})")

    # ── reading ──
    def stop_status(self, t: float | None = None) -> dict[str, dict]:
        """Per stop: truck, forecast service start, lateness, delivered or not."""
        t = self.sim_now() if t is None else t
        out = {}
        for sid, s in self.stops.items():
            st = {"truck": s["truck"], "eta": None, "late_min": None, "delivered": False,
                  "state": "unassigned", "priority": s.get("priority", False)}
            tr = self.trucks.get(s["truck"]) if s["truck"] else None
            if tr:
                wp = next((w for w in tr["route"] if w.get("stop") == sid), None)
                if wp is not None:
                    st["eta"] = wp["start"]
                    if wp["start"] == INF:
                        st["state"] = "blocked"
                    else:
                        st["late_min"] = wp["start"] - s["window"][1]
                        if t >= wp["dep"]:
                            st["delivered"], st["state"] = True, "late" if st["late_min"] > 0 else "done"
                        else:
                            st["state"] = "late" if st["late_min"] > 0 else "on time"
                # A truck that broke down mid-delivery finishes that delivery;
                # only stops it will never reach are stranded.
                if tr["status"] == "broken down" and not st["delivered"] and (wp is None or wp["dep"] == INF):
                    st["state"], st["eta"], st["late_min"] = "stranded", None, None
            out[sid] = st
        return out

    def at_risk(self, t: float | None = None) -> list[str]:
        ss = self.stop_status(t)
        return sorted(sid for sid, s in ss.items()
                      if not s["delivered"] and s["state"] in ("late", "blocked", "stranded", "unassigned"))

    def cases(self, t: float | None = None) -> dict:
        """Where every case is. The total never changes; tests assert it."""
        ss = self.stop_status(t)
        delivered = sum(self.stops[s]["cases"] for s, v in ss.items() if v["delivered"])
        on_trucks = {}
        for tid, tr in self.trucks.items():
            done_here = sum(self.stops[s]["cases"] for s, v in ss.items() if v["delivered"] and v["truck"] == tid)
            on_trucks[tid] = tr["load"] - done_here
        return {"depot": self.depot_cases, "on_trucks": on_trucks, "delivered": delivered,
                "total": self.depot_cases + sum(on_trucks.values()) + delivered}

    def free_cases(self, tid: str) -> int:
        """Cases on this truck not already promised to one of its remaining stops."""
        tr = self.trucks[tid]
        ss = self.stop_status()
        promised = sum(self.stops[s]["cases"] for s in tr["seq"] if not ss[s]["delivered"])
        done = sum(self.stops[s]["cases"] for s, v in ss.items() if v["delivered"] and v["truck"] == tid)
        return tr["load"] - done - promised

    def finished(self) -> bool:
        t = self.sim_now()
        ss = self.stop_status(t)
        if any(not v["delivered"] and v["state"] not in ("stranded", "unassigned", "blocked") for v in ss.values()):
            return False
        return all(tr["route"][-1]["t"] <= t or tr["status"] in ("standby", "broken down")
                   or tr["route"][-1]["t"] == INF for tr in self.trucks.values())

    def kpis(self) -> dict:
        ss = self.stop_status()
        done = [v for v in ss.values() if v["delivered"]]
        on_time = [v for v in done if (v["late_min"] or 0) <= 0]
        late_min = sum(max(0.0, v["late_min"] or 0) for v in done)
        spare = next((tr for tr in self.trucks.values() if tr["spare"]), None)
        return {"total": len(ss), "delivered": len(done), "on_time": len(on_time),
                "late_minutes": round(late_min, 1), "at_risk": len(self.at_risk()),
                "spare": spare["status"] if spare else None}

    # ── events ──
    def apply_event(self, ev: dict, revision: int | None = None) -> dict:
        """Close roads, jam roads, break a truck down, or add an order. Trucks are
        re-timed on their current paths; nobody is re-planned here."""
        if revision is not None:
            self._require(revision)
        t = self.sim_now()
        kind = ev["type"]
        if kind == "close":
            for a, b in ev["edges"]:
                self.cond.closed.add(edge_key(a, b))
        elif kind == "jam":
            for a, b in ev["edges"]:
                self.cond.jams[edge_key(a, b)] = (float(ev["factor"]), t + float(ev["duration"]))
        elif kind == "breakdown":
            tr = self.trucks.get(ev["truck"])
            if not tr or tr["status"] in ("broken down", "standby"):
                raise InvalidAction(f"{ev['truck']} cannot break down now")
            r = tr["route"]
            i, f = position(r, t)
            w = r[i]
            if f > 0:                                          # mid-road: stops where it is
                tr["route"] = r[: i + 1] + [{"node": None, "xy": self.truck_xy(tr, t), "t": t,
                                             "dep": INF, "stop": None}]
            elif w.get("stop") and w["start"] <= t < w["dep"]:  # mid-delivery: finishes it first
                tr["route"] = r[: i + 1] + [{"node": w["node"], "t": w["dep"], "dep": INF, "stop": None}]
            else:                                              # at an intersection, or waiting
                held = {k: v for k, v in w.items() if k != "start"} | {"dep": INF, "stop": None}
                if w.get("stop") and w["dep"] <= t:            # already delivered here
                    held = dict(w)
                    tr["route"] = r[: i + 1] + [{"node": w["node"], "t": w["dep"], "dep": INF, "stop": None}]
                else:
                    tr["route"] = r[:i] + [held]
            ss = self.stop_status(t)
            for sid in tr["seq"]:
                if not ss[sid]["delivered"] and not any(w.get("stop") == sid for w in tr["route"]):
                    self.stops[sid]["truck"] = None
            tr["seq"] = [s for s in tr["seq"] if self.stops[s]["truck"] == tr["id"]]
            tr["status"] = "broken down"
        elif kind == "order":
            sid = ev["stop"]
            if sid in self.stops:
                raise InvalidAction(f"order {sid} already exists")
            o = ev["order"]
            self.stops[sid] = {"id": sid, "name": o["name"], "node": o["node"], "cases": o["cases"],
                               "priority": o.get("priority", False), "truck": None, "extra": True,
                               "window": [t + o["opens_in"], t + o["closes_in"]]}
        else:
            raise InvalidAction(f"unknown event type {kind!r}")
        self._retime_all(t)
        self.revision += 1
        return self.log("event", event=ev.get("id", kind), label=ev.get("label", kind))

    def expire_jams(self) -> bool:
        t = self.sim_now()
        gone = [k for k, (_, until) in self.cond.jams.items() if t >= until]
        for k in gone:
            del self.cond.jams[k]
        if gone:
            self._retime_all(t)
            self.revision += 1
            self.log("jam_cleared", edges=gone)
        return bool(gone)

    def _retime_all(self, t: float) -> None:
        for tr in self.trucks.values():
            if tr["status"] in ("broken down", "standby"):
                continue
            i0 = anchor(tr["route"], t)
            if tr["route"][i0]["node"] is None:
                continue
            tr["route"] = retime(self.g, self.cond, tr["route"], i0, self.service, self.stops)

    def due_scheduled(self) -> list[tuple[int, dict]]:
        t = self.sim_now()
        return [(i, ev) for i, ev in enumerate(self.sc["scheduled"]) if i not in self.fired and t >= ev["at"]]

    # ── geometry for the page ──
    def truck_xy(self, tr: dict, t: float) -> list[float]:
        r = tr["route"]
        i, f = position(r, t)
        a = self._xy(r[i])
        if f == 0 or i + 1 >= len(r):
            return a
        b = self._xy(r[i + 1])
        return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]

    def _xy(self, w: dict) -> list[float]:
        return list(w["xy"]) if w.get("node") is None else list(self.g.pos[w["node"]])

    def wire_route(self, route: list[dict]) -> list[list]:
        """Knots the page interpolates: [t, x, y] at each arrival and departure."""
        out = []
        for w in route:
            x, y = self._xy(w)
            out.append([w["t"], x, y])
            if w["dep"] != w["t"]:
                out.append([w["dep"], x, y])
        return [[None if v == INF else round(v, 4) for v in k] for k in out]

    # ── apply a plan (planner.py builds them) ──
    def commit(self, plan: dict, revision: int) -> None:
        self._require(revision)
        if plan["revision"] != self.revision:
            raise StaleRevision("plan was evaluated against an older mission state")
        trucks, stops, depot_cases = copy.deepcopy(self.trucks), copy.deepcopy(self.stops), self.depot_cases
        for tid, nt in plan["trucks"].items():
            tr = trucks[tid]
            tr["seq"], tr["route"] = list(nt["seq"]), copy.deepcopy(nt["route"])
            tr["planned_travel"] = travel_minutes(tr["route"], 0)   # same basis the planner measures
            if nt.get("load_from_depot"):
                if depot_cases < nt["load_from_depot"] or nt["load_from_depot"] > tr["capacity"]:
                    raise InvalidAction("not enough cases at the depot, or over capacity")
                tr["load"] += nt["load_from_depot"]
                depot_cases -= nt["load_from_depot"]
            if tr["spare"] and tr["seq"]:
                tr["status"] = "committed"
            for sid in tr["seq"]:
                stops[sid]["truck"] = tid
        # Capacity: every truck can still carry what it promised.
        self.trucks, self.stops, self.depot_cases = trucks, stops, depot_cases
        for tid in plan["trucks"]:
            if self.free_cases(tid) < 0:
                raise AssertionError(f"plan overloads {tid}")   # planner must never allow this
        self.revision += 1

