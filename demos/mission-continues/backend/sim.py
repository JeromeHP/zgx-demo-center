"""Mission Continues — the deterministic mission simulation.

This module owns every number the visitor sees: routes, arrival times,
inventory, candidate impacts. The local model (phase 3) only chooses between
candidates this module generated and explains the choice; it never supplies a
time, a route or a count.

One simulation clock drives everything. It advances with wall time while
running, at a scenario-configured rate, and stops while the visitor decides,
so the candidates on screen stay valid however long they read.

Every mutation increments `revision`, which never decreases, not even across a
reset. A request carrying an old revision is rejected, so a double-click, a
second browser, or a response that arrives after a reset cannot change the
mission it was not looking at.
"""

from __future__ import annotations

import copy
import heapq
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Callable

SCENARIO_PATH = Path(__file__).resolve().parents[1] / "scenario" / "town.json"


class StaleRevision(Exception):
    """The request was made against a mission state that no longer exists."""


class InvalidAction(Exception):
    """The request is not valid in the current phase, or names an unknown candidate."""


def load_scenario(path: Path = SCENARIO_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def edge_key(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


# ── Road graph ───────────────────────────────────────────────────────────────

class Graph:
    def __init__(self, nodes: dict, roads: list):
        self.pos = {k: (float(v[0]), float(v[1])) for k, v in nodes.items()}
        self.adj: dict[str, list[tuple[str, float]]] = {k: [] for k in self.pos}
        for a, b in roads:
            d = math.dist(self.pos[a], self.pos[b])
            self.adj[a].append((b, d))
            self.adj[b].append((a, d))

    def shortest(self, starts: dict[str, float], dst: str, closed: set[str]) -> tuple[float, list[str]]:
        """Dijkstra from one or more start nodes (each with an initial cost) to dst.

        Multiple starts let a vehicle stopped mid-road route either way along it.
        Raises InvalidAction if dst is unreachable with `closed` edges removed.
        """
        dist = {n: c for n, c in starts.items()}
        prev: dict[str, str | None] = {n: None for n in starts}
        heap = [(c, n) for n, c in starts.items()]
        heapq.heapify(heap)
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
            for m, w in self.adj[n]:
                if edge_key(n, m) in closed:
                    continue
                nc = c + w
                if nc < dist.get(m, math.inf):
                    dist[m], prev[m] = nc, n
                    heapq.heappush(heap, (nc, m))
        raise InvalidAction(f"{dst} is unreachable")


# ── Legs: a vehicle's route plus where along it it is ─────────────────────────

def make_leg(points: list, names: list, s0: float, depart: float, speed: float,
             hold: float | None = None) -> dict:
    """A polyline the vehicle travels from offset s0, starting at sim time `depart`.

    `names` aligns with `points`: the road-graph node at each vertex, or None
    for a vertex that is a mid-road position. `hold` caps travel (a vehicle
    stopped at a decision point).
    """
    cum = [0.0]
    for a, b in zip(points, points[1:]):
        cum.append(cum[-1] + math.dist(a, b))
    return {"points": [list(map(float, p)) for p in points], "names": names, "cum": cum,
            "length": cum[-1], "s0": float(s0), "depart": float(depart), "speed": float(speed),
            "hold": hold}


def leg_s(leg: dict, t: float) -> float:
    s = leg["s0"] + max(0.0, t - leg["depart"]) * leg["speed"]
    if leg["hold"] is not None:
        s = min(s, leg["hold"])
    return min(s, leg["length"])


def leg_eta(leg: dict) -> float:
    return leg["depart"] + (leg["length"] - leg["s0"]) / leg["speed"]


def leg_locate(leg: dict, s: float) -> tuple[list, int]:
    """Point at offset s, and the index i of the segment points[i-1]→points[i] it lies on."""
    cum, pts = leg["cum"], leg["points"]
    s = max(0.0, min(s, leg["length"]))
    i = 1
    while i < len(cum) - 1 and cum[i] < s:
        i += 1
    seg = (cum[i] - cum[i - 1]) or 1.0
    f = (s - cum[i - 1]) / seg
    a, b = pts[i - 1], pts[i]
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f], i


# ── The mission ──────────────────────────────────────────────────────────────

class Mission:
    def __init__(self, scenario: dict | None = None, clock: Callable[[], float] = time.monotonic):
        self.sc = scenario or load_scenario()
        self.clock = clock
        self.graph = Graph(self.sc["nodes"], self.sc["roads"])
        self.bridges = {b["id"]: b for b in self.sc["bridges"]}
        self.revision = 0
        self.events: deque = deque(maxlen=200)
        self._init_world()

    # ── clock ──
    def sim_now(self) -> float:
        if not self.running:
            return self.sim_anchor
        t = self.sim_anchor + (self.clock() - self.wall_anchor) * self.rate
        return min(t, self.cap) if self.cap is not None else t

    def _set_clock(self, running: bool, rate: float | None = None, cap: float | None = None) -> None:
        self.sim_anchor = self.sim_now()
        self.wall_anchor = self.clock()
        self.running = running
        if rate is not None:
            self.rate = rate
        self.cap = cap

    def _log(self, kind: str, **detail) -> None:
        self.events.append({"revision": self.revision, "sim": round(self.sim_now(), 3),
                            "kind": kind, **detail})

    # ── setup ──
    def _route_nodes(self, src: str, dst: str) -> tuple[list, list]:
        _, path = self.graph.shortest({src: 0.0}, dst, self.closed)
        return [self.graph.pos[n] for n in path], path

    def _init_world(self) -> None:
        sc = self.sc
        self.revision += 1
        self.closed: set[str] = set()
        self.phase = "underway"
        self.candidates: dict[str, dict] = {}
        self.applied: str | None = None
        self.decided_at: float | None = None
        depot = sc["depot"]["node"]
        self.vehicles: dict[str, dict] = {}
        loaded = 0
        for vid, v in sc["vehicles"].items():
            veh = {"id": vid, "label": v["label"], "capacity": v["capacity"], "kits": v["kits"],
                   "assignment": v["assignment"], "reserve": bool(v.get("reserve")),
                   "status": "available" if v.get("reserve") else "en route"}
            if v["assignment"]:
                pts, names = self._route_nodes(depot, sc["shelters"][v["assignment"]]["node"])
                veh["leg"] = make_leg(pts, names, v["progress"], sc["start_min"], sc["speed"],
                                      hold=v.get("hold_at"))
            else:
                veh["leg"] = make_leg([self.graph.pos[depot]], [depot], 0, sc["start_min"], sc["speed"])
            loaded += v["kits"]
            self.vehicles[vid] = veh
        self.depot_kits = sc["depot"]["total_kits"] - loaded
        # The clock: running, and capped at the moment the affected vehicle
        # reaches its hold point -- the scenario's valid decision point. If no
        # one closes the bridge, the scene waits there instead of the truck
        # crossing and the story becoming impossible.
        self.sim_anchor, self.wall_anchor = float(sc["start_min"]), self.clock()
        self.running, self.rate = True, sc["pacing"]["rate_underway"]
        t1 = self.vehicles[sc["disruption"]["affected_vehicle"]]["leg"]
        self.cap = t1["depart"] + (t1["hold"] - t1["s0"]) / t1["speed"] if t1["hold"] is not None else None
        self._check_hold_before_bridge()
        self._log("mission_start")

    def _check_hold_before_bridge(self) -> None:
        """The decision point must be before the affected vehicle reaches the bridge."""
        dis = self.sc["disruption"]
        leg = self.vehicles[dis["affected_vehicle"]]["leg"]
        a, b = self.bridges[dis["bridge"]]["edge"]
        names = leg["names"]
        for i in range(1, len(names)):
            if {names[i - 1], names[i]} == {a, b}:
                if leg["hold"] is None or leg["hold"] >= leg["cum"][i - 1]:
                    raise ValueError("scenario: hold_at must stop the vehicle before the bridge")
                return
        raise ValueError("scenario: the affected vehicle's route does not cross the disruption bridge")

    def reset(self) -> None:
        self._init_world()   # revision keeps climbing: pre-reset requests go stale

    # ── reading ──
    def _require(self, revision: int) -> None:
        if revision != self.revision:
            raise StaleRevision(f"revision {revision} is stale (current {self.revision})")

    def deliveries(self, t: float | None = None) -> dict:
        t = self.sim_now() if t is None else t
        out = {}
        for sid, sh in self.sc["shelters"].items():
            v = next((v for v in self.vehicles.values() if v["assignment"] == sid), None)
            eta = leg_eta(v["leg"]) if v else None
            if v and self.phase == "decision" and v["id"] == self.sc["disruption"]["affected_vehicle"]:
                # Stopped short of a closed bridge: its best case is the detour.
                eta = self.candidates["detour"]["impacts"]["north_eta"] if "detour" in self.candidates else None
            out[sid] = {"vehicle": v["id"] if v else None, "deadline": sh["deadline_min"], "eta": eta,
                        "late_min": (eta - sh["deadline_min"]) if eta is not None else None,
                        "delivered": eta is not None and self.phase != "decision" and t >= eta - 1e-9}
        return out

    def inventory(self, t: float | None = None) -> dict:
        """Where every kit is. The total never changes; tests assert it."""
        d = self.deliveries(t)
        on_vehicles, delivered = {}, {sid: 0 for sid in d}
        for vid, v in self.vehicles.items():
            sid = v["assignment"]
            if sid and d[sid]["delivered"] and d[sid]["vehicle"] == vid:
                delivered[sid] += v["kits"]
            else:
                on_vehicles[vid] = v["kits"]
        total = self.depot_kits + sum(on_vehicles.values()) + sum(delivered.values())
        return {"depot": self.depot_kits, "on_vehicles": on_vehicles, "delivered": delivered, "total": total}

    # ── mutations ──
    def close_bridge(self, revision: int) -> None:
        self._require(revision)
        if self.phase != "underway":
            raise InvalidAction("the bridge is already closed")
        dis = self.sc["disruption"]
        t = self.sim_now()
        self._set_clock(False)          # pause: alternatives stay valid while the visitor decides
        self.closed.add(edge_key(*self.bridges[dis["bridge"]]["edge"]))
        veh = self.vehicles[dis["affected_vehicle"]]
        s = leg_s(veh["leg"], t)
        veh["leg"].update(s0=s, depart=t, hold=s)   # stopped where it stands
        veh["status"] = "holding"
        self.candidates = self._generate_candidates(t)
        self.phase = "decision"
        self.decided_at = t
        self.revision += 1
        self._log("bridge_closed", bridge=dis["bridge"], at=round(t, 3))

    def _generate_candidates(self, t: float) -> dict:
        sc, dis = self.sc, self.sc["disruption"]
        g, speed = self.graph, sc["speed"]
        veh = self.vehicles[dis["affected_vehicle"]]
        sid = veh["assignment"]
        shelter = sc["shelters"][sid]
        depot = sc["depot"]["node"]
        here, i = leg_locate(veh["leg"], veh["leg"]["s0"])
        names = veh["leg"]["names"]
        back, fwd = names[i - 1], names[i]
        seg = veh["leg"]["cum"][i] - veh["leg"]["cum"][i - 1]
        off = veh["leg"]["s0"] - veh["leg"]["cum"][i - 1]
        starts = {back: off}
        if edge_key(back, fwd) not in self.closed:
            starts[fwd] = seg - off

        def from_here(dst: str) -> dict:
            _, path = g.shortest(starts, dst, self.closed)
            return make_leg([here] + [g.pos[n] for n in path], [None] + path, 0, t, speed)

        out: dict[str, dict] = {}
        south = self.deliveries(t)
        other = {k: v["eta"] for k, v in south.items() if k != sid}

        # A — detour: same truck, same load, new route.
        detour = from_here(shelter["node"])
        eta = leg_eta(detour)
        out["detour"] = {
            "id": "detour", "label": f"Detour {veh['label']}",
            "summary": f"{veh['label']} keeps its load and takes the long way round.",
            "legs": {veh["id"]: detour},
            "impacts": {"north_eta": eta, "north_late_min": eta - shelter["deadline_min"],
                        "other_etas": other, "reserve_after": "available",
                        "depot_kits_after": self.depot_kits},
        }

        # B — dispatch the reserve: it loads the depot's stock and goes; the
        # affected truck's assignment is cancelled and it returns with its load.
        res = next(v for v in self.vehicles.values() if v["reserve"])
        need = shelter["needs_kits"]
        if res["status"] == "available" and self.depot_kits >= need and res["capacity"] >= need:
            load = sc["vehicles"][res["id"]].get("load_min", 0)
            pts, path = self._route_nodes(depot, shelter["node"])
            rleg = make_leg(pts, path, 0, t + load, speed)
            eta = leg_eta(rleg)
            out["reserve"] = {
                "id": "reserve", "label": "Dispatch the reserve",
                "summary": f"The reserve loads the depot's {need} kits; {veh['label']} returns with its load.",
                "legs": {res["id"]: rleg, veh["id"]: from_here(depot)},
                "load_kits": need,
                "impacts": {"north_eta": eta, "north_late_min": eta - shelter["deadline_min"],
                            "other_etas": other, "reserve_after": "committed",
                            "depot_kits_after": self.depot_kits - need},
            }
        for c in out.values():
            for leg in c["legs"].values():
                self._assert_open(leg)
        return out

    def _assert_open(self, leg: dict) -> None:
        names = leg["names"]
        for a, b in zip(names, names[1:]):
            if a and b and edge_key(a, b) in self.closed:
                raise AssertionError(f"route uses closed road {a}-{b}")

    def apply(self, revision: int, candidate_id: str) -> None:
        self._require(revision)
        if self.phase != "decision":
            raise InvalidAction("there is no pending decision")
        if candidate_id not in self.candidates:
            raise InvalidAction(f"unknown candidate {candidate_id!r}")
        c = self.candidates[candidate_id]
        dis = self.sc["disruption"]
        affected = dis["affected_vehicle"]
        # Build the new vehicle table first, then swap it in: all or nothing.
        vehicles = copy.deepcopy(self.vehicles)
        depot_kits = self.depot_kits
        for vid, leg in c["legs"].items():
            vehicles[vid]["leg"] = copy.deepcopy(leg)
        if candidate_id == "detour":
            vehicles[affected]["status"] = "en route"
        else:
            res = next(v for v in vehicles.values() if v["reserve"])
            need = c["load_kits"]
            sid = vehicles[affected]["assignment"]
            if depot_kits < need or res["capacity"] < res["kits"] + need:
                raise InvalidAction("reserve dispatch no longer fits inventory or capacity")
            res["kits"] += need
            depot_kits -= need
            res["assignment"], res["status"] = sid, "committed"
            vehicles[affected]["assignment"] = None     # cancelled, not duplicated
            vehicles[affected]["status"] = "returning"  # its kits stay on board
        self.vehicles, self.depot_kits = vehicles, depot_kits
        self.applied, self.phase = candidate_id, "executing"
        # Run until the last vehicle arrives, then stop: the story is told, and a
        # clock still ticking past it would invite questions about nothing.
        end = max(leg_eta(v["leg"]) for v in vehicles.values())
        self._set_clock(True, rate=self.sc["pacing"]["rate_executing"], cap=end)
        self.revision += 1
        self._log("plan_applied", candidate=candidate_id)

    # ── wire format ──
    def snapshot(self) -> dict:
        t = self.sim_now()
        res = next(v for v in self.vehicles.values() if v["reserve"])
        return {
            "revision": self.revision,
            "phase": self.phase,
            "clock": {"sim": t, "running": self.running, "rate": self.rate, "cap": self.cap,
                      "base": self.sc["clock_base"], "decided_at": self.decided_at},
            "closed": sorted(self.closed),
            "closed_bridges": [b["id"] for b in self.sc["bridges"] if edge_key(*b["edge"]) in self.closed],
            "vehicles": {vid: {k: v[k] for k in ("id", "label", "capacity", "kits", "assignment", "status")}
                         | {"leg": _wire_leg(v["leg"])} for vid, v in self.vehicles.items()},
            "deliveries": self.deliveries(t),
            "reserve": res["status"],
            "depot_kits": self.depot_kits,
            "inventory": self.inventory(t),
            "candidates": [
                {k: c[k] for k in ("id", "label", "summary", "impacts")}
                | {"legs": {vid: _wire_leg(leg) for vid, leg in c["legs"].items()}}
                for c in self.candidates.values()
            ],
            "applied": self.applied,
        }

    def scenario_public(self) -> dict:
        """What the frontend needs to draw the map and label things."""
        sc = self.sc
        return {k: sc[k] for k in ("name", "clock_base", "speed", "pacing", "nodes", "roads", "bridges",
                                   "depot", "shelters", "map", "disruption")} | {
            "intents": [{"id": i["id"], "label": i["label"]} for i in sc["intents"]],
            "chips": [{"id": c["id"], "label": c["label"]} for c in sc["chips"]]} | {
            "vehicles": {vid: {k: v.get(k) for k in ("label", "color", "glyph", "capacity", "reserve")}
                         for vid, v in sc["vehicles"].items()}}


def _wire_leg(leg: dict) -> dict:
    return {k: leg[k] for k in ("points", "s0", "depart", "speed", "hold", "length")}
