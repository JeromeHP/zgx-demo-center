"""Fraud Sentinel — FastAPI app.

Endpoints:
- GET  /                                  the control room (web/index.html)
- GET  /api/health                        liveness + the active run id (a reloaded page re-attaches to it)
- GET  /api/config/public                 device label, model, alert-line settings
- GET  /api/metrics                       session token totals for the shared ZGX chrome
- POST /api/runs                          start a run (one active at a time)
- GET  /api/runs/{run_id}/state           run state (decisions, threshold, privacy view)
- GET  /api/runs/{run_id}/clusters/{cid}  one cluster's detail, privacy applied
- GET  /api/runs/{run_id}/audit           this run's privacy / decision log
- POST /api/runs/{run_id}/action          get_patterns | open_pattern | set_privacy | reveal_txn |
                                          approve | block | false_positive | finish
- GET  /api/runs/{run_id}/events          SSE: patterns, ai_start/ai_delta/ai_done, decision, threshold, ...
- POST /api/runs/{run_id}/cancel
- POST /api/reset                         cancel the active run (the page then starts a fresh one)
"""

from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

from .settings import Settings, REPO_ROOT, SettingsError
from .orchestrator import (
    BUS,
    THRESHOLD_MAX,
    THRESHOLD_START,
    THRESHOLD_STEP,
    RunState,
    build_patterns,
    cluster_detail,
    find_cluster,
    load_state,
    save_state,
    stream_brief,
    update_state,
)
from .privacy import PrivacyLayer
from .llm_client import LLMClient

# The shared token ledger lives at the kit root (demos/zgx_metrics.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from zgx_metrics import TokenLedger  # noqa: E402
except ImportError:  # running outside the kit: keep working, meter stays hidden
    TokenLedger = None  # type: ignore[assignment,misc]

LEDGER = TokenLedger() if TokenLedger else None

settings: Settings | None = None
llm: LLMClient | None = None
_active_run_id: str | None = None
_run_lock = threading.Lock()

DECISIONS = ("approve", "block", "false_positive")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _model_name() -> str:
    return settings.llm.model if settings else "unknown"


def _record_usage(usage: dict | None, text: str, wall_s: float) -> None:
    if LEDGER is not None:
        LEDGER.record({"usage": usage} if usage else None, fallback_text=text, wall_s=wall_s)


def _require(run_id: str) -> RunState:
    state = load_state(run_id)
    if state is None:
        raise HTTPException(status_code=404, detail="run not found")
    return state


def _actor(payload: dict[str, Any], default: str) -> str:
    return str(payload.get("actor") or default).strip()[:60] or default


# ── actions ─────────────────────────────────────────────────────────────


def apply_action(run_id: str, action: str, payload: dict[str, Any]) -> dict[str, Any]:
    state = _require(run_id)
    if state.status != "running" and action != "finish":
        raise HTTPException(status_code=409, detail=f"run is {state.status}")
    privacy = PrivacyLayer(run_id)

    if action == "get_patterns":
        patterns = build_patterns()
        update_state(run_id, lambda s: setattr(s, "patterns", patterns))
        BUS.emit(run_id, "patterns", {"patterns": patterns})
        return {"patterns": patterns}

    if action == "open_pattern":
        cid = payload.get("cluster_id")
        if find_cluster(cid) is None:
            raise HTTPException(status_code=404, detail="cluster not found")
        state, _ = update_state(run_id, lambda s: setattr(s, "open_cluster", cid))
        BUS.emit(run_id, "cluster_opened", {"cluster_id": cid})
        if cid not in state.briefs:
            threading.Thread(
                target=stream_brief, args=(run_id, cid, llm, _model_name(), _record_usage), daemon=True
            ).start()
        return {"cluster": cluster_detail(state, cid)}

    if action == "set_privacy":
        view = payload.get("view")
        if view not in ("investigator", "audit"):
            raise HTTPException(status_code=400, detail="view must be investigator or audit")
        actor = str(payload.get("actor") or "").strip()[:60]
        if view == "audit" and not actor:
            raise HTTPException(status_code=403, detail="the audit view needs a named reviewer")

        def _set(s: RunState) -> None:
            s.privacy_view = view
            s.reviewer = actor if view == "audit" else None

        state, _ = update_state(run_id, _set)
        privacy.toggle_privacy(actor or "investigator", f"view:{view}",
                               "reviewer unlocked the audit view" if view == "audit" else "returned to investigator view")
        BUS.emit(run_id, "privacy_changed", {"view": view, "reviewer": state.reviewer})
        return {"privacy_view": view, "reviewer": state.reviewer}

    if action == "reveal_txn":
        txn_id = str(payload.get("txn_id") or "")
        if state.privacy_view != "audit" or not state.reviewer:
            raise HTTPException(status_code=403, detail="reveal needs the audit view and a named reviewer")
        cid = state.open_cluster
        c = find_cluster(cid) if cid else None
        if c is None or txn_id not in c.member_txns:
            raise HTTPException(status_code=404, detail="transaction is not in the open cluster")
        reason = str(payload.get("reason") or "full detail requested for review")[:200]

        def _reveal(s: RunState) -> None:
            if txn_id not in s.revealed_txns:
                s.revealed_txns.append(txn_id)

        state, _ = update_state(run_id, _reveal)
        privacy.reveal(txn_id, state.reviewer, reason)
        BUS.emit(run_id, "txn_revealed", {"txn_id": txn_id, "reviewer": state.reviewer})
        return {"cluster": cluster_detail(state, cid)}

    if action in DECISIONS:
        cid = payload.get("cluster_id")
        if find_cluster(cid) is None:
            raise HTTPException(status_code=404, detail="cluster not found")
        actor = _actor(payload, "investigator")
        old = state.threshold

        def _decide(s: RunState) -> None:
            s.decisions[cid] = action
            if action == "false_positive":
                s.threshold = round(min(THRESHOLD_MAX, s.threshold + THRESHOLD_STEP), 2)

        state, _ = update_state(run_id, _decide)
        getattr(privacy, action)(actor, cid, str(payload.get("detail") or ""))
        BUS.emit(run_id, "decision", {"cluster_id": cid, "decision": action})
        if state.threshold != old:
            privacy.threshold(actor, "alert_line", f"{old:.2f} → {state.threshold:.2f} after false positive on {cid}")
            BUS.emit(run_id, "threshold", {"old": old, "new": state.threshold, "cluster_id": cid})
        return {"cluster_id": cid, "decision": action, "threshold": state.threshold}

    if action == "finish":
        def _finish(s: RunState) -> None:
            s.status = "completed"
            s.finished_at = _now()
            s.summary = (f"Reviewed {len(s.patterns)} clusters; {len(s.decisions)} decision(s); "
                         f"alert line {s.threshold:.2f}.")

        state, _ = update_state(run_id, _finish)
        BUS.emit(run_id, "run_finished", {"status": "completed", "summary": state.summary})
        return {"status": "completed", "summary": state.summary}

    raise HTTPException(status_code=400, detail=f"unknown action {action}")


def _cancel(run_id: str) -> None:
    try:
        def _c(s: RunState) -> None:
            if s.status == "running":
                s.status = "cancelled"
                s.finished_at = _now()

        update_state(run_id, _c)
    except KeyError:
        return
    BUS.emit(run_id, "run_finished", {"status": "cancelled"})


# ── app ─────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    global settings, llm
    try:
        settings = Settings.load()
    except SettingsError:
        settings = None
    if settings is not None:
        try:
            llm = LLMClient(settings)
        except Exception:  # noqa: BLE001 - the demo still runs; briefs are labelled rules-only
            llm = None
    yield


app = FastAPI(lifespan=lifespan, title="Fraud Sentinel", version="0.2.0")

INDEX_HTML = REPO_ROOT / "web" / "index.html"


@app.get("/")
async def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "llm": "configured" if llm is not None else "unavailable",
        "model": _model_name() if settings else None,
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
        "threshold_start": THRESHOLD_START,
        "threshold_step": THRESHOLD_STEP,
        "synthetic": True,
    }


@app.get("/api/metrics")
async def api_metrics() -> dict[str, Any]:
    """Session token totals for the shared Demo Center chrome — real counts from Ollama."""
    if LEDGER is None:
        raise HTTPException(status_code=404, detail="token ledger unavailable")
    return LEDGER.snapshot()


@app.post("/api/runs")
async def create_run() -> dict[str, Any]:
    global _active_run_id
    with _run_lock:
        if _active_run_id is not None:
            st = load_state(_active_run_id)
            if st and st.status == "running":
                raise HTTPException(status_code=409, detail=f"run {_active_run_id} already active")
            _active_run_id = None
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        state = RunState(run_id=run_id, patterns=build_patterns())
        save_state(state)
        _active_run_id = run_id
    BUS.emit(run_id, "run_started", {"run_id": run_id})
    BUS.emit(run_id, "patterns", {"patterns": state.patterns})
    return {"run_id": run_id, "status": "running"}


@app.get("/api/runs/{run_id}/state")
async def get_run_state(run_id: str) -> dict[str, Any]:
    return _require(run_id).to_dict()


@app.get("/api/runs/{run_id}/clusters/{cluster_id}")
async def get_cluster(run_id: str, cluster_id: str) -> dict[str, Any]:
    detail = cluster_detail(_require(run_id), cluster_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="cluster not found")
    return detail


@app.get("/api/runs/{run_id}/audit")
async def get_audit(run_id: str) -> dict[str, Any]:
    _require(run_id)
    return {"records": PrivacyLayer(run_id).records()}


@app.post("/api/runs/{run_id}/action")
def run_action(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    action = payload.get("action")
    if not action:
        raise HTTPException(status_code=400, detail="action required")
    return apply_action(run_id, action, payload)


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str) -> StreamingResponse:
    _require(run_id)
    q, ready = BUS.subscribe(run_id)

    def event_stream():
        idx = 0
        last = time.monotonic()
        try:
            while True:
                while idx < len(q):
                    ev = q[idx]
                    idx += 1
                    last = time.monotonic()
                    yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
                    if ev["type"] == "run_finished":
                        return
                ready.wait(1.0)
                ready.clear()
                if time.monotonic() - last > 15:
                    last = time.monotonic()
                    yield ": ping\n\n"   # keeps proxies open; a dead client ends the generator here
        finally:
            BUS.unsubscribe(run_id, q)

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict[str, Any]:
    _require(run_id)
    _cancel(run_id)
    return {"status": "cancelled"}


@app.post("/api/reset")
async def reset() -> dict[str, Any]:
    global _active_run_id
    with _run_lock:
        if _active_run_id:
            _cancel(_active_run_id)
        _active_run_id = None
    return {"status": "reset"}


def main() -> None:
    """Entry point for `python -m app.main` (start_demo_8091.sh) and `python -m app`."""
    cfg = Settings.load()
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port)


if __name__ == "__main__":
    main()
