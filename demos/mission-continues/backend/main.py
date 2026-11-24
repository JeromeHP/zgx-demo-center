"""Mission Continues — FastAPI service on :8099.

One process owns the mission (sim.py), the what-if planner (planner.py) and
the AI dispatcher (agent.py). A watcher loop runs the operation: it fires
scheduled events, notes deliveries, and wakes the agent when the simulation
predicts a problem. The page polls /api/state and /api/feed and renders them;
it never computes a time, route or count of its own.

Every mutating call carries the revision the page was looking at. A stale one
gets 409 plus the current state, so the page simply resyncs.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

# Session token accounting for the shared ZGX chrome (demos/ui/README.md).
try:  # noqa: E402
    from zgx_metrics import TokenLedger
except ImportError:  # pragma: no cover - depends on how the container launches
    # `uvicorn backend.main:app` puts /app on sys.path, not /app/backend.
    from backend.zgx_metrics import TokenLedger

try:  # noqa: E402 -- same two launch styles as above
    from agent import Agent, clock as fmt_clock, minutes
    from netprobe import NetProbe
    from sim import INF, InvalidAction, Mission, StaleRevision
except ImportError:  # pragma: no cover
    from backend.agent import Agent, clock as fmt_clock, minutes
    from backend.netprobe import NetProbe
    from backend.sim import INF, InvalidAction, Mission, StaleRevision

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("mission-continues")

PORT = int(os.environ.get("PORT", 8099))
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", Path(__file__).resolve().parents[1] / "frontend"))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mission-advisor")
MODEL_LABEL = os.environ.get("MODEL_LABEL", "Qwen3.6 35B")
AGENT_TIMEOUT_S = float(os.environ.get("AGENT_TIMEOUT_S", os.environ.get("ADVISOR_TIMEOUT_S", 15)))
BACKGROUND = os.environ.get("MISSION_BACKGROUND", "on") != "off"
MAX_REJECTIONS = 2

LEDGER = TokenLedger()


# ── the operation: what the agent is doing, and the feed ────────────────────

class Ops:
    def __init__(self, m: Mission):
        self.m = m
        self.feed: deque = deque(maxlen=400)
        self.seq = 0
        self.epoch = 0
        self.autonomy = bool(m.sc["autonomy"].get("enabled", True))
        self.restart()

    def restart(self) -> None:
        self.epoch += 1
        self.feed.clear()
        self.state = "watching"          # watching | analysing | awaiting | finished
        self.proposal: dict | None = None
        self.ack: set[str] = set()
        self.rejected: list[str] = []
        self.seen_delivered: set[str] = set()
        self.task: asyncio.Task | None = None
        self.counts = {"auto": 0, "approved": 0, "fallback": 0}
        self.pending_trigger: str | None = None
        self.add({"type": "start", "text": "Shift started. Watching the fleet."})

    def add(self, item: dict) -> dict:
        self.seq += 1
        item = {"id": self.seq, "sim": round(self.m.sim_now(), 3), **item}
        self.feed.append(item)
        return item


app_state: dict = {}


def M() -> Mission:
    return app.state.mission


def O() -> Ops:
    return app.state.ops


def describe(p: dict) -> str:
    return " + ".join(p["actions"])


async def start_episode(trigger: str) -> None:
    m, ops = M(), O()
    m.pause()                                    # the plans being judged stay true
    ops.state = "analysing"
    ops.add({"type": "analysing", "text": trigger})
    ops.task = asyncio.create_task(run_episode(trigger, ops.epoch))


async def run_episode(trigger: str, epoch: int) -> None:
    m, ops = M(), O()
    try:
        out = await app.state.agent.episode(m, trigger, ops.add, rejected=list(ops.rejected), autonomy=ops.autonomy)
    except Exception as e:  # noqa: BLE001
        logger.exception("episode failed")
        out = {"kind": "error", "why": str(e)}
    if epoch != ops.epoch:
        return                                   # reset while thinking: discard
    kind = out["kind"]
    if kind == "applied":
        ops.counts["auto"] += 1
        settle()
    elif kind in ("proposal", "fallback"):
        P = out["planner"]
        ops.proposal = {"source": out["source"], "message": out["message"], "plan": P.public(out["plan"]),
                        "alternatives": [P.public(a) for a in out["alternatives"]],
                        "_plans": {p["id"]: p for p in [out["plan"], *out["alternatives"]]}}
        if kind == "fallback":
            ops.counts["fallback"] += 1
        ops.state = "awaiting"
        ops.add({"type": "proposal", "source": out["source"], "text": out["message"], "plan": ops.proposal["plan"],
                 "alternatives": ops.proposal["alternatives"]})
    elif kind == "cancelled":
        return
    else:
        if kind == "nothing":
            text = ("No other option found; leaving the plan as it is." if ops.rejected else "No change needed.")
        else:
            text = f"The agent could not finish: {out.get('why', kind)}"
        ops.add({"type": "note", "text": text})
        settle()


def settle() -> None:
    """Back to watching: what is still at risk now has been looked at."""
    m, ops = M(), O()
    ops.ack = set(m.at_risk())
    ops.rejected, ops.proposal, ops.state = [], None, "watching"
    m.resume()


async def watcher() -> None:
    """The operation's heartbeat. Cheap and deterministic; the model is only
    woken when the simulation says something needs attention."""
    while True:
        await asyncio.sleep(0.25)
        try:
            await tick()
        except Exception:  # noqa: BLE001
            logger.exception("watcher tick failed")


async def tick() -> None:
    m, ops = M(), O()
    if ops.state in ("analysing", "awaiting", "finished"):
        return
    if m.expire_jams():
        ops.add({"type": "info", "text": "Traffic has cleared."})
    ss = m.stop_status()
    for sid, st in ss.items():
        if st["delivered"] and sid not in ops.seen_delivered:
            ops.seen_delivered.add(sid)
            late = st["late_min"] > 0
            ops.add({"type": "delivered", "stop": m.stops[sid]["name"], "truck": m.trucks[st["truck"]]["label"],
                     "late": late, "text": f"{m.trucks[st['truck']]['label']} delivered to {m.stops[sid]['name']}"
                     + (f", {minutes(st['late_min'])} late" if late else ", on time")})
    trigger, ops.pending_trigger = ops.pending_trigger, None
    scheduled_now = False
    for i, ev in m.due_scheduled():
        m.fired.add(i)
        m.apply_event(ev)
        ops.add({"type": "event", "text": ev["label"], "scheduled": True})
        trigger, scheduled_now = ev["label"], True
        break
    new = set(m.at_risk()) - ops.ack
    if new:
        if not trigger:
            names = ", ".join(sorted(m.stops[s]["name"] for s in new))
            trigger = f"Predicted problem at {names}"
        await start_episode(trigger)
    elif scheduled_now:
        ops.add({"type": "note", "text": "No deliveries affected."})
    elif m.finished():
        ops.state = "finished"
        m.pause()
        k = m.kpis()
        ops.add({"type": "finished", "text": f"All routes complete: {k['on_time']} of {k['total']} on time.",
                 "kpis": k})


@asynccontextmanager
async def lifespan(app: FastAPI):
    tasks = []
    if BACKGROUND:
        tasks += [asyncio.create_task(watcher()), asyncio.create_task(app.state.probe.run()),
                  asyncio.create_task(app.state.agent.warm())]
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        await app.state.agent.aclose()


app = FastAPI(title="Mission Continues", version="2.0.0", lifespan=lifespan)
app.state.mission = Mission()
app.state.ops = Ops(app.state.mission)
app.state.agent = Agent(OLLAMA_URL, OLLAMA_MODEL, timeout_s=AGENT_TIMEOUT_S, ledger=LEDGER)
app.state.probe = NetProbe()
_lock = asyncio.Lock()


def _conflict(e: Exception, status: int) -> JSONResponse:
    return JSONResponse({"error": str(e), "state": snapshot()}, status_code=status)


# ── wire format ─────────────────────────────────────────────────────────────

def snapshot() -> dict:
    m, ops = M(), O()
    t = m.sim_now()
    ss = m.stop_status(t)
    trucks = {}
    for tid, tr in m.trucks.items():
        trucks[tid] = {"label": tr["label"], "status": tr["status"], "spare": tr["spare"],
                       "route": m.wire_route(tr["route"]), "seq": tr["seq"],
                       "free_cases": m.free_cases(tid) if tr["status"] != "broken down" else 0,
                       "xy": m.truck_xy(tr, t)}
    stops = {}
    for sid, s in m.stops.items():
        st = ss[sid]
        stops[sid] = {"name": s["name"], "xy": list(m.g.pos[s["node"]]), "priority": bool(s.get("priority")),
                      "window": [fmt_clock(m, s["window"][0]), fmt_clock(m, s["window"][1])],
                      "close": s["window"][1], "cases": s["cases"], "extra": s.get("extra", False),
                      "truck": st["truck"], "state": st["state"], "delivered": st["delivered"],
                      "eta": None if st["eta"] in (None, INF) else st["eta"],
                      "late_min": st["late_min"]}
    k = m.kpis()
    risk = len(m.at_risk(t))
    left = k["total"] - k["delivered"]
    watching = (f"Watching {sum(1 for tr in m.trucks.values() if not tr['spare'])} trucks · "
                f"{left} {'delivery' if left == 1 else 'deliveries'} left · "
                + ("all on time" if not risk else f"{risk} at risk"))
    prop = None
    if ops.proposal:
        prop = {k2: v for k2, v in ops.proposal.items() if not k2.startswith("_")}
    return {
        "revision": m.revision, "epoch": ops.epoch,
        "clock": {"sim": t, "running": m.running, "rate": m.rate},
        "trucks": trucks, "stops": stops,
        "closed": sorted(m.cond.closed),
        "jams": [{"edge": e, "until": u} for e, (f, u) in m.cond.jams.items() if t < u],
        "kpis": k | {"agent_auto": ops.counts["auto"], "agent_approved": ops.counts["approved"]},
        "agent": {"state": ops.state, "watching": watching, "proposal": prop, "autonomy": ops.autonomy,
                  "rejections": len(ops.rejected)},
    }


# ── routes ──────────────────────────────────────────────────────────────────

class Rev(BaseModel):
    revision: int


class Event(BaseModel):
    revision: int
    id: str
    truck: str | None = None


class Decision(BaseModel):
    revision: int
    plan_id: str
    verdict: str            # approve | reject | keep


class Autonomy(BaseModel):
    enabled: bool


def _page(name: str, title: str) -> HTMLResponse:
    f = FRONTEND_DIR / name
    if f.exists():
        return HTMLResponse(f.read_text(encoding="utf-8"))
    return HTMLResponse(f"<h1>{title}</h1><p>frontend/{name} not found.</p>")


@app.get("/", response_class=HTMLResponse)
async def root():
    return _page("index.html", "Mission Continues")


@app.get("/presenter", response_class=HTMLResponse)
async def presenter_page():
    return _page("presenter.html", "Mission Continues — presenter")


@app.get("/api/health")
async def health():
    m = M()
    return {"service": "mission-continues", "status": "healthy", "revision": m.revision, "agent": O().state}


@app.get("/api/metrics")
async def api_metrics():
    return LEDGER.snapshot()


@app.get("/api/scenario")
async def scenario():
    sc = M().sc
    return {k: sc[k] for k in ("name", "clock_base", "nodes", "roads", "map", "depot", "pacing")} | {
        "trucks": {tid: {"label": tv["label"], "spare": bool(tv.get("spare"))} for tid, tv in sc["trucks"].items()},
        "menu": [{k: e[k] for k in ("id", "label", "type") if k in e} | {"pick": e.get("pick")} for e in sc["menu"]],
        "bridges": sc["map"]["bridges"]}


@app.get("/api/state")
async def state():
    return snapshot()


@app.get("/api/feed")
async def feed(after: int = Query(0)):
    ops = O()
    return {"epoch": ops.epoch, "items": [i for i in ops.feed if i["id"] > after]}


@app.get("/api/status")
async def status():
    return {"ai": await app.state.agent.status() | {"label": MODEL_LABEL}, "network": app.state.probe.state}


@app.get("/api/presenter")
async def presenter():
    last = app.state.agent.last
    if last:
        last = {k: v for k, v in last.items() if not k.startswith("_")}
    return {"ai": await app.state.agent.status() | {"label": MODEL_LABEL, "timeout_s": AGENT_TIMEOUT_S},
            "network": app.state.probe.state, "metrics": LEDGER.snapshot(), "last_episode": last,
            "agent": {"state": O().state, "autonomy": O().autonomy, "counts": O().counts},
            "events": list(M().events)[-25:]}


@app.post("/api/event")
async def event(body: Event):
    async with _lock:
        m, ops = M(), O()
        try:
            m._require(body.revision)
            if ops.state != "watching":
                raise InvalidAction("the dispatcher is busy; try again in a moment")
            ev = next((e for e in m.sc["menu"] if e["id"] == body.id), None)
            if ev is None:
                raise InvalidAction(f"unknown event {body.id!r}")
            ev = dict(ev)
            if ev.get("pick") == "truck":
                if body.truck not in m.trucks or m.trucks[body.truck]["spare"]:
                    raise InvalidAction("pick a delivery truck")
                ev["truck"] = body.truck
                ev["label"] = f"{m.trucks[body.truck]['label']} has broken down"
            m.apply_event(ev)
        except (StaleRevision, InvalidAction) as e:
            return _conflict(e, 409)
        ops.add({"type": "event", "text": ev["label"], "scheduled": False})
        if set(m.at_risk()) - ops.ack:
            ops.pending_trigger = ev["label"]
        else:
            ops.add({"type": "note", "text": "No deliveries affected."})
        return snapshot()


@app.post("/api/decision")
async def decision(body: Decision):
    async with _lock:
        m, ops = M(), O()
        try:
            m._require(body.revision)
            if ops.state != "awaiting" or not ops.proposal:
                raise InvalidAction("there is no proposal waiting")
            plans = ops.proposal["_plans"]
            if body.plan_id not in plans:
                raise InvalidAction(f"unknown plan {body.plan_id!r}")
            if body.verdict not in ("approve", "reject", "keep"):
                raise InvalidAction(f"unknown verdict {body.verdict!r}")
            p = plans[body.plan_id]
            if body.verdict == "approve":
                m.commit(p, m.revision)
        except (StaleRevision, InvalidAction) as e:
            return _conflict(e, 409)
        if body.verdict == "approve":
            ops.counts["approved"] += 1
            ops.add({"type": "decision", "verdict": "approve", "text": f"Approved: {describe(p)}."})
            settle()
        elif body.verdict == "keep":
            ops.add({"type": "decision", "verdict": "keep", "text": "Left as is. Watching."})
            settle()
        else:
            ops.rejected.append(describe(p))
            ops.add({"type": "decision", "verdict": "reject", "text": f"Rejected: {describe(p)}."})
            if len(ops.rejected) > MAX_REJECTIONS:
                ops.add({"type": "note", "text": "Leaving the plan as it is."})
                settle()
            else:
                ops.proposal = None
                await start_episode(f"The dispatcher rejected that plan; find a different option. "
                                    f"Rejected: {'; '.join(ops.rejected)}")
        return snapshot()


@app.post("/api/autonomy")
async def autonomy(body: Autonomy):
    O().autonomy = body.enabled
    O().add({"type": "info", "text": "Automatic fixes switched " + ("on." if body.enabled else
                                                                      "off: every change needs your approval.")})
    return snapshot()


@app.post("/api/reset")
async def reset():
    async with _lock:
        ops = O()
        if ops.task and not ops.task.done():
            ops.task.cancel()
        M().reset()
        ops.restart()
        return snapshot()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
