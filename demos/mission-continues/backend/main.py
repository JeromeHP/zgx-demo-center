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
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

try:  # noqa: E402 -- `python backend/main.py` vs `uvicorn backend.main:app`
    from sim import InvalidAction, Mission, StaleRevision
except ImportError:  # pragma: no cover
    from backend.sim import InvalidAction, Mission, StaleRevision

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("mission-continues")

PORT = int(os.environ.get("PORT", 8099))
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", Path(__file__).resolve().parents[1] / "frontend"))

app = FastAPI(title="Mission Continues", version="0.2.0")
app.state.mission = Mission()
# One mission, several possible viewers (booth screen, presenter laptop):
# mutations are serialised so two clicks cannot interleave.
_lock = asyncio.Lock()


class Rev(BaseModel):
    revision: int


class Apply(BaseModel):
    revision: int
    candidate: str


def _mission() -> Mission:
    return app.state.mission


def _conflict(e: Exception, status: int) -> JSONResponse:
    return JSONResponse({"error": str(e), "state": _mission().snapshot()}, status_code=status)


@app.get("/", response_class=HTMLResponse)
async def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return HTMLResponse(index.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Mission Continues</h1><p>frontend/index.html not found.</p>")


@app.get("/api/health")
async def health():
    m = _mission()
    return {"service": "mission-continues", "status": "healthy", "phase": m.phase, "revision": m.revision}


@app.get("/api/scenario")
async def scenario():
    return _mission().scenario_public()


@app.get("/api/state")
async def state():
    return _mission().snapshot()


@app.get("/api/events")
async def events():
    return list(_mission().events)


@app.post("/api/close_bridge")
async def close_bridge(body: Rev):
    async with _lock:
        try:
            _mission().close_bridge(body.revision)
        except StaleRevision as e:
            return _conflict(e, 409)
        except InvalidAction as e:
            return _conflict(e, 409)
        return _mission().snapshot()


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
        logger.info("mission reset -> revision %d", _mission().revision)
        return _mission().snapshot()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
