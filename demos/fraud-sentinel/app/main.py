"""Fraud Sentinel — FastAPI app with SSE triage loop.

Endpoints:
- GET /api/health
- GET /api/config/public
- POST /api/runs (start a run; one active at a time)
- GET /api/runs/{run_id}/state
- POST /api/runs/{run_id}/action  (tool action: get_patterns/open_pattern/set_privacy/approve/block/false_positive/finish)
- GET /api/runs/{run_id}/events (SSE)
- POST /api/runs/{run_id}/cancel
- POST /api/reset
"""

from __future__ import annotations

import json
import queue
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .settings import Settings, REPO_ROOT, SettingsError
from .orchestrator import (
    RunState,
    save_state,
    load_state,
    build_patterns,
    open_cluster,
    BUS,
    transactions,
)
from .privacy import PrivacyLayer
from .llm_client import LLMClient

settings: Settings | None = None
llm: LLMClient | None = None
_active_run_id: str | None = None
_run_lock = threading.Lock()


def _new_run_id() -> str:
    return f"run_{uuid.uuid4().hex[:12]}"


def _emit(bus_event: dict[str, Any]) -> None:
    pass  # BUS.emit used directly with run_id


class RunManager:
    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self, run_id: str) -> None:
        global _active_run_id
        with _run_lock:
            _active_run_id = run_id
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, args=(run_id,), daemon=True)
        self._thread.start()

    def _run_loop(self, run_id: str) -> None:
        state = load_state(run_id) or RunState(run_id=run_id)
        save_state(state)
        BUS.emit(run_id, "run_started", {"run_id": run_id})
        privacy = PrivacyLayer(run_id)

        # Auto-generate patterns at start
        patterns = build_patterns()
        state.patterns = patterns
        state.steps += 1
        save_state(state)
        BUS.emit(run_id, "patterns", {"patterns": patterns})

        # Wait for actions via the action endpoint; the loop just keeps state alive
        # and emits a final run_finished when finish is called.
        while not self._stop.is_set():
            # reload state to pick up actions applied by the endpoint
            current = load_state(run_id)
            if current and current.status != "running":
                state.status = current.status
                state.finished_at = current.finished_at
                state.summary = current.summary
                save_state(state)
                BUS.emit(run_id, "run_finished", {"status": state.status, "summary": state.summary})
                break
            self._stop.wait(0.5)

    def cancel(self, run_id: str) -> None:
        self._stop.set()
        current = load_state(run_id)
        if current:
            current.status = "cancelled"
            current.finished_at = _now()
            save_state(current)
        BUS.emit(run_id, "run_finished", {"status": "cancelled"})

    def apply_action(self, run_id: str, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        state = load_state(run_id)
        if not state:
            raise HTTPException(status_code=404, detail="run not found")
        privacy = PrivacyLayer(run_id)
        result: dict[str, Any] = {}

        if action == "get_patterns":
            patterns = build_patterns()
            state.patterns = patterns
            state.steps += 1
            save_state(state)
            result = {"patterns": patterns}
            BUS.emit(run_id, "patterns", {"patterns": patterns})

        elif action == "open_pattern":
            cluster_id = payload.get("cluster_id")
            detail = open_cluster(cluster_id, llm)
            if not detail:
                raise HTTPException(status_code=404, detail="cluster not found")
            state.open_cluster = cluster_id
            state.steps += 1
            save_state(state)
            result = {"cluster": detail}
            BUS.emit(run_id, "cluster_opened", {"cluster": detail})

        elif action == "set_privacy":
            view = payload.get("view", "investigator")
            state.privacy_view = view
            actor = payload.get("actor", "investigator")
            privacy.toggle_privacy(actor, f"view:{view}", f"switched to {view} view")
            state.steps += 1
            save_state(state)
            result = {"privacy_view": view}
            BUS.emit(run_id, "privacy_changed", {"view": view})

        elif action == "reveal_txn":
            txn_id = payload.get("txn_id")
            actor = payload.get("actor", "reviewer")
            privacy.reveal(txn_id, actor, "reviewer requested full detail")
            if txn_id not in state.revealed_txns:
                state.revealed_txns.append(txn_id)
            state.steps += 1
            save_state(state)
            result = {"txn_id": txn_id, "revealed": True}
            BUS.emit(run_id, "txn_revealed", {"txn_id": txn_id})

        elif action in ("approve", "block", "false_positive"):
            cluster_id = payload.get("cluster_id")
            actor = payload.get("actor", "investigator")
            detail = payload.get("detail", "")
            getattr(privacy, action)(actor, cluster_id, detail)
            state.decisions[cluster_id] = action
            state.steps += 1
            save_state(state)
            result = {"cluster_id": cluster_id, "decision": action}
            BUS.emit(run_id, "decision", {"cluster_id": cluster_id, "decision": action})

        elif action == "finish":
            state.status = "completed"
            state.finished_at = _now()
            decided = len(state.decisions)
            state.summary = (
                f"Reviewed {len(state.patterns)} pattern clusters; "
                f"{decided} decision(s) recorded; privacy view: {state.privacy_view}."
            )
            save_state(state)
            BUS.emit(run_id, "run_finished", {"status": "completed", "summary": state.summary})
            result = {"status": "completed", "summary": state.summary}
        else:
            raise HTTPException(status_code=400, detail=f"unknown action {action}")

        return result

    def get_state(self, run_id: str) -> RunState | None:
        return load_state(run_id)


manager = RunManager()


# ── app ─────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    global settings, llm
    try:
        settings = Settings.load()
    except SettingsError as exc:
        settings = None
    if settings is not None:
        try:
            llm = LLMClient(settings)
        except Exception:
            llm = None
    yield


app = FastAPI(lifespan=lifespan, title="Fraud Sentinel", version="0.1.0")

WEB_DIR = REPO_ROOT / "web"
INDEX_HTML = WEB_DIR / "index.html"


@app.get("/")
async def index() -> PlainTextResponse:
    return PlainTextResponse(INDEX_HTML.read_text(encoding="utf-8"), media_type="text/html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    llm_status = "unknown" if settings is None else "ok"
    return {
        "status": "ok",
        "llm": llm_status,
        "model": settings.llm.model if settings else None,
        "active_run": _active_run_id,
    }


@app.get("/api/config/public")
async def config_public() -> dict[str, Any]:
    if not settings:
        raise HTTPException(status_code=500, detail="settings not loaded")
    return {
        "device_label": settings.demo.device_label,
        "port": settings.server.port,
        "model": settings.llm.model,
        "thinking_control": settings.llm.thinking_control,
    }


@app.post("/api/runs")
async def create_run() -> dict[str, Any]:
    global _active_run_id
    with _run_lock:
        if _active_run_id is not None:
            st = load_state(_active_run_id)
            if st and st.status == "running":
                raise HTTPException(status_code=409, detail=f"run {_active_run_id} already active")
            # Previous run finished/cancelled — free the slot.
            _active_run_id = None
        run_id = _new_run_id()
        state = RunState(run_id=run_id)
        save_state(state)
        _active_run_id = run_id
    manager.start(run_id)
    return {"run_id": run_id, "status": "running"}


@app.get("/api/runs/{run_id}/state")
async def get_run_state(run_id: str) -> dict[str, Any]:
    state = manager.get_state(run_id)
    if not state:
        raise HTTPException(status_code=404, detail="run not found")
    return state.to_dict()


@app.post("/api/runs/{run_id}/action")
async def run_action(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    action = payload.get("action")
    if not action:
        raise HTTPException(status_code=400, detail="action required")
    return manager.apply_action(run_id, action, payload)


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str) -> StreamingResponse:
    if load_state(run_id) is None:
        raise HTTPException(status_code=404, detail="run not found")
    q, ready = BUS.subscribe(run_id)

    def event_stream() -> Any:
        # Send buffered history first, then block on live events.
        idx = 0
        while True:
            if idx < len(q):
                ev = q[idx]
                idx += 1
                yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
                if ev["type"] == "run_finished":
                    return
                continue
            # Wait for the next event.
            ready.wait(2.0)
            ready.clear()
            # After wake, loop will re-read q.
            if load_state(run_id) is None:
                yield "event: error\ndata: {\"error\":\"run not found\"}\n\n"
                return

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict[str, Any]:
    manager.cancel(run_id)
    return {"status": "cancelled"}


@app.post("/api/reset")
async def reset() -> dict[str, Any]:
    global _active_run_id
    with _run_lock:
        manager.cancel(_active_run_id) if _active_run_id else None
        _active_run_id = None
    return {"status": "reset"}


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def main() -> None:
    """Entry point for `python -m app.main` (start_demo_8091.sh) and `python -m app`."""
    import uvicorn

    cfg = Settings.load()
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port)


if __name__ == "__main__":
    main()
