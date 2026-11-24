"""Mission Continues — the what-if planner.

The agent's tools. Each one builds a candidate plan on a COPY of the fleet,
evaluates it with the simulation's own routing and timing, and returns a plan
id plus its impacts. Nothing here changes the mission; Mission.commit does.

The autonomy policy is also decided here, by the app and not by the model: a
plan may be applied without a human only if it causes no missed delivery
window, leaves no order unserved, does not use the spare truck, and adds at
most `max_extra_drive_min` of driving.
"""

from __future__ import annotations

import copy
import itertools

try:  # noqa: E402
    from sim import INF, InvalidAction, Mission, build_route, anchor, shortest, travel_minutes
except ImportError:  # pragma: no cover
    from backend.sim import INF, InvalidAction, Mission, build_route, anchor, shortest, travel_minutes

PERMUTE_MAX = 6          # brute-force stop orders up to this many stops


def _supersede(acts: list[list], moved: set[str]) -> list[list]:
    """Drop earlier moves of stops a later action moves again, so a plan reads
    as what will happen ("send the spare to X"), not its search history."""
    return [a for a in acts if not a[1] or not set(a[1]) <= moved]


class Planner:
    def __init__(self, m: Mission):
        self.m = m
        self.plans: dict[str, dict] = {}
        self._n = 0              # public plan ids: what the agent and the human see
        self._x = 0              # internal ids for the optimizer's own search
        self._internal = False

    # ── the fleet as a draft: truck -> future stop order ──
    def _draft(self) -> dict:
        m, t = self.m, self.m.sim_now()
        ss = m.stop_status(t)
        d = {}
        for tid, tr in m.trucks.items():
            i0 = anchor(tr["route"], t)
            fixed = [w["stop"] for w in tr["route"][: i0 + 1] if w.get("stop")]
            future = [s for s in tr["seq"] if s not in fixed and not ss[s]["delivered"]]
            d[tid] = {"i0": i0, "fixed": fixed, "future": future, "touched": False, "load_from_depot": 0}
        return d

    def _start(self, tid: str, i0: int, drop: set[str]) -> tuple[list[dict], str, float]:
        """The kept prefix of a truck's route and where/when its new suffix starts."""
        m, t = self.m, self.m.sim_now()
        tr = m.trucks[tid]
        prefix = [dict(w) for w in tr["route"][: i0 + 1]]
        w = prefix[-1]
        if w.get("stop") in drop and w.get("start", INF) > t:      # not started: hand it over
            w["stop"] = None
            w.pop("start", None)
            w["dep"] = w["t"]
        if tr["spare"] and tr["status"] == "standby":
            load = self.m.sc["trucks"][tid].get("load_min", 0)
            return prefix[:1], prefix[0]["node"], t + load
        start_t = w["dep"] if w["dep"] != INF else max(t, w["t"])
        return prefix, w["node"], max(start_t, t) if w["dep"] == INF else start_t

    def _route(self, tid: str, i0: int, seq: list[str], drop: set[str]) -> list[dict]:
        m = self.m
        prefix, node, start_t = self._start(tid, i0, drop)
        suffix = build_route(m.g, m.cond, m.stops, node, start_t, seq, m.trucks[tid]["base"], m.service)
        if m.trucks[tid]["spare"] and m.trucks[tid]["status"] == "standby":
            suffix[0]["t"] = m.sim_now()            # visibly loading at the depot until it leaves
            return suffix
        return prefix[:-1] + [dict(prefix[-1], dep=suffix[0]["dep"])] + suffix[1:]

    def _best_order(self, tid: str, i0: int, stops: list[str], drop: set[str]) -> list[str]:
        if len(stops) <= 1:
            return list(stops)
        if len(stops) <= PERMUTE_MAX:
            orders = itertools.permutations(stops)
        else:   # greedy nearest-deadline fallback for long lists
            orders = [tuple(sorted(stops, key=lambda s: self.m.stops[s]["window"][1]))]
        best, best_key = None, None
        for o in orders:
            try:
                r = self._route(tid, i0, list(o), drop)
            except InvalidAction:
                continue
            k = self._rank_route(r)
            if best_key is None or k < best_key:
                best, best_key = list(o), k
        if best is None:
            raise InvalidAction(f"{self.m.trucks[tid]['label']} cannot reach those stops")
        return best

    def _rank_route(self, route: list[dict]) -> tuple:
        pri = late = 0
        mins = 0.0
        for w in route:
            if w.get("stop"):
                s = self.m.stops[w["stop"]]
                over = w["start"] - s["window"][1]
                if over > 0:
                    late += 1
                    mins += over
                    pri += 1 if s.get("priority") else 0
        return (pri, late, round(mins, 3), route[-1]["t"])

    def _insert(self, tid: str, i0: int, future: list[str], sid: str, drop: set[str]) -> list[str]:
        best, best_key = None, None
        for k in range(len(future) + 1):
            seq = future[:k] + [sid] + future[k:]
            try:
                r = self._route(tid, i0, seq, drop)
            except InvalidAction:
                continue
            key = self._rank_route(r)
            if best_key is None or key < best_key:
                best, best_key = seq, key
        if best is None:
            raise InvalidAction(f"{self.m.trucks[tid]['label']} cannot reach {self.m.stops[sid]['name']}")
        return best

    # ── the tools ──
    def _truck(self, ref: str) -> str:
        m = self.m
        for tid, tr in m.trucks.items():
            if ref in (tid, tr["label"]):
                return tid
        raise InvalidAction(f"unknown truck {ref!r}")

    def _stop(self, ref: str) -> str:
        for sid, s in self.m.stops.items():
            if ref in (sid, s["name"]):
                return sid
        raise InvalidAction(f"unknown stop {ref!r}")

    def _base(self, on_plan: str | None) -> tuple[dict, list]:
        if on_plan:
            p = self.plans.get(on_plan)
            if not p:
                raise InvalidAction(f"unknown plan {on_plan!r}")
            if p["revision"] != self.m.revision:
                raise InvalidAction(f"plan {on_plan} is out of date")
            return copy.deepcopy(p["_draft"]), [list(a) for a in p["_acts"]]
        return self._draft(), []

    def try_reroute(self, truck: str, on_plan: str | None = None) -> dict:
        tid = self._truck(truck)
        d, actions = self._base(on_plan)
        self._usable(tid)
        d[tid]["touched"] = True
        return self._finish(d, actions + [[f"reroute {self.m.trucks[tid]['label']}", []]])

    def try_resequence(self, truck: str, on_plan: str | None = None) -> dict:
        tid = self._truck(truck)
        d, actions = self._base(on_plan)
        self._usable(tid)
        d[tid]["future"] = self._best_order(tid, d[tid]["i0"], d[tid]["future"], set())
        d[tid]["touched"] = True
        return self._finish(d, actions + [[f"re-order {self.m.trucks[tid]['label']}'s stops", []]])

    def try_reassign(self, stop: str, to_truck: str, on_plan: str | None = None) -> dict:
        m = self.m
        sid, tid = self._stop(stop), self._truck(to_truck)
        d, actions = self._base(on_plan)
        self._usable(tid)
        if m.trucks[tid]["spare"]:
            raise InvalidAction("use try_dispatch_spare for the spare truck")
        owner = next((k for k, v in d.items() if sid in v["future"]), None)
        if owner is None and any(sid in v["fixed"] for v in d.values()):
            raise InvalidAction(f"{m.stops[sid]['name']} is already being delivered")
        if owner == tid:
            raise InvalidAction(f"{m.stops[sid]['name']} is already on {m.trucks[tid]['label']}")
        need = m.stops[sid]["cases"]
        free = self._free(tid, d)
        if free < need:
            raise InvalidAction(f"{m.trucks[tid]['label']} has {free} spare cases; "
                                f"{m.stops[sid]['name']} needs {need}")
        if owner:
            d[owner]["future"].remove(sid)
            if m.trucks[owner]["status"] != "broken down":
                d[owner]["touched"] = True
        d[tid]["future"] = self._insert(tid, d[tid]["i0"], d[tid]["future"], sid, set())
        d[tid]["touched"] = True
        return self._finish(d, _supersede(actions, {sid}) + [[f"move {m.stops[sid]['name']} to {m.trucks[tid]['label']}", [sid]]])

    def try_dispatch_spare(self, stops: list[str], on_plan: str | None = None) -> dict:
        m = self.m
        sids = [self._stop(s) for s in stops]
        if not sids:
            raise InvalidAction("name at least one stop for the spare truck")
        spare = next((k for k, tr in m.trucks.items() if tr["spare"]), None)
        if spare is None or m.trucks[spare]["status"] != "standby":
            raise InvalidAction("the spare truck is not available")
        d, actions = self._base(on_plan)
        if d[spare]["future"]:
            raise InvalidAction("the spare truck is already in this plan; build on a plan without it")
        cases = sum(m.stops[s]["cases"] for s in sids)
        on_board = m.trucks[spare]["load"]
        if cases > on_board:
            raise InvalidAction(f"{cases} cases needed; the spare truck carries {on_board}")
        for sid in sids:
            if any(sid in v["fixed"] for v in d.values()):
                raise InvalidAction(f"{m.stops[sid]['name']} is already being delivered")
            for k, v in d.items():
                if sid in v["future"]:
                    v["future"].remove(sid)
                    if m.trucks[k]["status"] != "broken down":
                        v["touched"] = True
        d[spare]["future"] = self._best_order(spare, d[spare]["i0"], sids, set())
        d[spare]["touched"] = True
        names = ", ".join(m.stops[s]["name"] for s in sids)
        return self._finish(d, _supersede(actions, set(sids)) + [[f"send the spare truck to {names}", sids]])

    def _usable(self, tid: str) -> None:
        st = self.m.trucks[tid]["status"]
        if st == "broken down":
            raise InvalidAction(f"{self.m.trucks[tid]['label']} has broken down")

    def _free(self, tid: str, d: dict) -> int:
        m = self.m
        tr = m.trucks[tid]
        ss = m.stop_status()
        delivered = sum(m.stops[s]["cases"] for s, v in ss.items() if v["delivered"] and v["truck"] == tid)
        promised = sum(m.stops[s]["cases"] for s in d[tid]["fixed"] + d[tid]["future"] if not ss[s]["delivered"])
        return tr["load"] + d[tid]["load_from_depot"] - delivered - promised

    # ── evaluation ──
    def _finish(self, d: dict, acts: list[list]) -> dict:
        m = self.m
        trucks = {}
        for tid, v in d.items():
            if not v["touched"]:
                continue
            drop = {s for s in m.trucks[tid]["seq"] if s not in v["fixed"] + v["future"]}
            try:
                route = self._route(tid, v["i0"], v["future"], drop)
            except InvalidAction as e:
                raise InvalidAction(f"{m.trucks[tid]['label']}: {e}")
            fixed = [w["stop"] for w in route if w.get("stop")]
            keep = [s for s in m.trucks[tid]["seq"] if s in v["fixed"] and s in fixed]
            trucks[tid] = {"seq": keep + v["future"], "route": route,
                           "i0": 0 if m.trucks[tid]["spare"] else v["i0"],
                           "load_from_depot": v["load_from_depot"]}
        impacts = self._impacts(trucks)
        if self._internal:
            self._x += 1
            pid = f"x{self._x}"
        else:
            self._n += 1
            pid = f"P{self._n}"
        plan = {"id": pid, "revision": m.revision, "actions": [a[0] for a in acts], "trucks": trucks,
                "impacts": impacts, "_draft": d, "_acts": acts}
        plan["auto_ok"], plan["needs_approval"] = self._policy(impacts)
        self.plans[pid] = plan
        return plan

    def _impacts(self, trucks: dict) -> dict:
        m = self.m
        routes = {tid: tr["route"] for tid, tr in m.trucks.items()} | {tid: v["route"] for tid, v in trucks.items()}
        owner = {}
        for tid, tr in m.trucks.items():
            for s in tr["seq"]:
                owner[s] = tid
        for tid, v in trucks.items():
            for s in v["seq"]:
                owner[s] = tid
        ss = m.stop_status()
        stops, misses, unserved = {}, [], []
        for sid, s in m.stops.items():
            if ss[sid]["delivered"]:
                continue
            tid = owner.get(sid)
            # A broken-down truck still finishes the delivery it was making: its
            # route keeps that stop with a finite departure.
            wp = next((w for w in routes[tid] if w.get("stop") == sid), None) if tid else None
            if wp is not None and tid not in trucks and m.trucks[tid]["status"] == "broken down" \
                    and wp["dep"] == INF:
                wp = None
            if wp is None or wp["start"] == INF:
                unserved.append(sid)
                stops[sid] = {"truck": None, "eta": None, "late_min": None}
                continue
            late = wp["start"] - s["window"][1]
            stops[sid] = {"truck": tid, "eta": wp["start"], "late_min": late}
            if late > 0:
                misses.append(sid)
        extra = 0.0
        for tid, v in trucks.items():
            tr = m.trucks[tid]
            new = travel_minutes(v["route"], 0)
            base = tr["planned_travel"] if not tr["spare"] else 0.0
            extra += new - base
        spare_used = any(m.trucks[tid]["spare"] for tid, v in trucks.items() if v["seq"])
        return {"stops": stops, "misses": misses, "unserved": unserved,
                "priority_misses": [s for s in misses + unserved if m.stops[s].get("priority")],
                "late_minutes": round(sum(stops[s]["late_min"] for s in misses), 2),
                "extra_drive_min": round(extra, 2), "spare_used": spare_used}

    def _policy(self, imp: dict) -> tuple[bool, list[str]]:
        a = self.m.sc["autonomy"]
        why = []
        if imp["misses"]:
            why.append(f"{len(imp['misses'])} delivery would be late" if len(imp["misses"]) == 1
                       else f"{len(imp['misses'])} deliveries would be late")
        if imp["unserved"]:
            why.append("an order would go undelivered")
        if imp["spare_used"]:
            why.append("uses the spare truck")
        if imp["extra_drive_min"] > a["max_extra_drive_min"]:
            why.append(f"adds more than {a['max_extra_drive_min']} min of driving")
        return (not why and a.get("enabled", True)), why

    # ── rank, and the deterministic fallback ──
    @staticmethod
    def rank(p: dict) -> tuple:
        i = p["impacts"]
        return (len(i["priority_misses"]), len(i["unserved"]), len(i["misses"]), i["late_minutes"],
                int(i["spare_used"]), i["extra_drive_min"])

    def try_optimize(self, use_spare: bool) -> dict:
        """The route optimizer as a tool: the best plan it can find with, or
        without, the spare truck. The agent decides which trade-off to back."""
        self._internal = True
        try:
            p = self.greedy(use_spare=use_spare)
        finally:
            self._internal = False
        if p is None:
            raise InvalidAction("nothing needs fixing" if not self.m.at_risk()
                                else "the optimizer found no plan " + ("using" if use_spare else "without") + " the spare")
        self._n += 1
        pub = dict(p, id=f"P{self._n}")
        self.plans[pub["id"]] = pub
        return pub

    def greedy(self, use_spare: bool | None = None) -> dict | None:
        """A deterministic planner: the labelled fallback, the optimizer tool,
        and the yardstick the device check holds the agent to.
        use_spare: None = consider both; True/False = only plans that do/don't."""
        m = self.m
        risk = m.at_risk()
        if not risk:
            return None
        ss = m.stop_status()
        best = None

        def consider(p):
            nonlocal best
            if use_spare is not None and p["impacts"]["spare_used"] != use_spare:
                return
            if best is None or self.rank(p) < self.rank(best):
                best = p

        owners = {ss[s]["truck"] for s in risk if ss[s]["truck"]}
        live = [t for t in owners if m.trucks[t]["status"] not in ("broken down",)]
        base = None
        for tid in live:
            try:
                base = self.try_resequence(tid, on_plan=base["id"] if base else None)
            except InvalidAction:
                continue
        if base:
            consider(base)
        problems = (base["impacts"]["misses"] + base["impacts"]["unserved"]) if base else list(risk)
        cur = base
        for sid in problems:
            opts = []
            for tid, tr in m.trucks.items():
                if tr["spare"] or tr["status"] == "broken down":
                    continue
                try:
                    opts.append(self.try_reassign(sid, tid, on_plan=cur["id"] if cur else None))
                except InvalidAction:
                    pass
            if opts:
                pick = min(opts, key=self.rank)
                if cur is None or self.rank(pick) < self.rank(cur):
                    cur = pick
                    consider(cur)
        left = (cur["impacts"]["misses"] + cur["impacts"]["unserved"]) if cur else list(risk)
        if use_spare and not left:
            left = list(risk)
        if left and use_spare is not False:
            try:
                consider(self.try_dispatch_spare(left, on_plan=cur["id"] if cur else None))
            except InvalidAction:
                pass
            try:
                consider(self.try_dispatch_spare(list(risk)))
            except InvalidAction:
                pass
        return best

    # ── wire format ──
    def public(self, p: dict) -> dict:
        m = self.m
        i = p["impacts"]
        name = lambda s: m.stops[s]["name"]
        return {"id": p["id"], "revision": p["revision"], "actions": p["actions"],
                "misses": [{"stop": name(s), "late_min": round(i["stops"][s]["late_min"], 1),
                            "priority": bool(m.stops[s].get("priority"))} for s in i["misses"]],
                "unserved": [name(s) for s in i["unserved"]],
                "extra_drive_min": i["extra_drive_min"], "spare_used": i["spare_used"],
                "auto_ok": p["auto_ok"], "needs_approval": p["needs_approval"],
                "routes": {tid: m.wire_route(v["route"]) for tid, v in p["trucks"].items()}}
