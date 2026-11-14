"""Mission Continues — FastAPI service on :8099.

One process owns the authoritative mission (backend/sim.py). The page renders
what this returns and animates between snapshots using the clock fields; it
never computes a time, route or count of its own.

Every mutating call carries the revision the page was looking at. A stale one
gets 409 plus the current state, so the page simply resyncs.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

# Session token accounting for the shared ZGX chrome (demos/ui/README.md).
try:  # noqa: E402
    from zgx_metrics import TokenLedger
except ImportError:  # pragma: no cover - depends on how the container launches
    # `uvicorn backend.main:app` puts /app on sys.path, not /app/backend.
    from backend.zgx_metrics import TokenLedger

try:  # noqa: E402 -- same two launch styles as above
    from advisor import Advisor
    from netprobe import NetProbe
    from sim import InvalidAction, Mission, StaleRevision
except ImportError:  # pragma: no cover
    from backend.advisor import Advisor
    from backend.netprobe import NetProbe
    from backend.sim import InvalidAction, Mission, StaleRevision

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("mission-continues")

PORT = int(os.environ.get("PORT", 8099))
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", Path(__file__).resolve().parents[1] / "frontend"))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mission-advisor")
MODEL_LABEL = os.environ.get("MODEL_LABEL", "Qwen3.6 35B")
ADVISOR_TIMEOUT_S = float(os.environ.get("ADVISOR_TIMEOUT_S", 8))

LEDGER = TokenLedger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    tasks = []
    if os.environ.get("MISSION_BACKGROUND", "on") != "off":   # tests turn this off
        tasks.append(asyncio.create_task(app.state.probe.run()))
        tasks.append(asyncio.create_task(app.state.advisor.warm()))
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        await app.state.advisor.aclose()


app = FastAPI(title="Mission Continues", version="0.3.0", lifespan=lifespan)
app.state.mission = Mission()
app.state.advisor = Advisor(OLLAMA_URL, OLLAMA_MODEL, timeout_s=ADVISOR_TIMEOUT_S, ledger=LEDGER)
app.state.probe = NetProbe()
# One mission, several possible viewers (booth screen, presenter laptop):
# mutations are serialised so two clicks cannot interleave. Inference is NOT
# under this lock -- the map and the other buttons stay responsive while the
# model thinks, and a reset during inference makes its answer stale.
_lock = asyncio.Lock()


class Rev(BaseModel):
    revision: int


class Apply(BaseModel):
    revision: int
    candidate: str


class Recommend(BaseModel):
    revision: int
    intent: str
    chips: list[str] = []


def _mission() -> Mission:
    return app.state.mission


def _conflict(e: Exception, status: int) -> JSONResponse:
    return JSONResponse({"error": str(e), "state": _mission().snapshot()}, status_code=status)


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
    m = _mission()
    # Healthy once the app is up: a cold or missing model degrades to the
    # labelled fallback rather than failing the demo. /api/status says which.
    return {"service": "mission-continues", "status": "healthy", "phase": m.phase, "revision": m.revision}


@app.get("/api/metrics")
async def api_metrics():
    """Session token totals for the shared chrome."""
    return LEDGER.snapshot()


@app.get("/api/status")
async def status():
    return {"ai": await app.state.advisor.status() | {"label": MODEL_LABEL},
            "network": app.state.probe.state}


@app.get("/api/scenario")
async def scenario():
    return _mission().scenario_public()


@app.get("/api/state")
async def state():
    return _mission().snapshot()


@app.get("/api/events")
async def events():
    return list(_mission().events)


@app.get("/api/presenter")
async def presenter():
    m = _mission()
    return {"ai": await app.state.advisor.status() | {"label": MODEL_LABEL, "timeout_s": ADVISOR_TIMEOUT_S},
            "network": app.state.probe.state, "metrics": LEDGER.snapshot(),
            "last_advice": app.state.advisor.last, "events": list(m.events)[-25:],
            "mission": {"revision": m.revision, "phase": m.phase, "applied": m.applied}}


@app.post("/api/close_bridge")
async def close_bridge(body: Rev):
    async with _lock:
        try:
            _mission().close_bridge(body.revision)
        except (StaleRevision, InvalidAction) as e:
            return _conflict(e, 409)
        # The visitor reads the consequence and compares the cards before
        # picking an intent -- time enough to reload a model another demo
        # evicted (/ollama_release), so the recommendation is not the cold call.
        # One token: near-free when the model is already resident.
        if os.environ.get("MISSION_BACKGROUND", "on") != "off":
            asyncio.create_task(app.state.advisor.warm())
        return _mission().snapshot()


@app.post("/api/recommend")
async def recommend(body: Recommend):
    m = _mission()
    if body.revision != m.revision:
        return _conflict(StaleRevision(f"revision {body.revision} is stale (current {m.revision})"), 409)
    try:
        result = await app.state.advisor.recommend(m, body.intent, body.chips)
    except StaleRevision as e:
        return _conflict(e, 409)
    except InvalidAction as e:
        return _conflict(e, 422)
    m._log("recommendation", source=result["source"], candidate=result["candidate"], intent=body.intent,
           chips=result["chips"], latency_ms=result.get("latency_ms"), validation=result["validation"])
    return result


@app.post("/api/apply")
async def apply(body: Apply):
    async with _lock:
        try:
            _mission().apply(body.revision, body.candidate)
        except StaleRevision as e:
            return _conflict(e, 409)
        except InvalidAction as e:
            return _conflict(e, 422)
        return _mission().snapshot()


@app.post("/api/reset")
async def reset():
    async with _lock:
        _mission().reset()
        app.state.advisor.cache.clear()
        logger.info("mission reset -> revision %d", _mission().revision)
        return _mission().snapshot()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
