"""HTTP API for the agentic layer: playbooks, crews, sessions, plans.

Kept out of main.py, which holds the Phase 1 map and research routes.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.playbooks import EDITABLE, PlaybookError

router = APIRouter(prefix="/api")

HANDOFF_NOTE = "fix time not in city data: the 311 record closes when the job is handed to the department"


def _history_view(pb, hist: dict | None) -> dict:
    h = hist or {}
    if pb.close in ("resolution", "appointment"):
        return {"p50_days": h.get("p50"), "p80_days": h.get("p80"), "requests": h.get("n"), "open": h.get("open")}
    if pb.close == "handoff":
        return {"note": HANDOFF_NOTE, "same_day_share": h.get("same_day"), "requests": h.get("n"), "open": h.get("open")}
    return {"note": "info calls are answered, not worked", "requests": h.get("n"), "open": h.get("open")}


@router.get("/playbooks")
async def playbooks(request: Request):
    app = request.app
    pins = app.state.playbooks.pin()
    hist = getattr(app.state, "history", {}) or {}
    crews = app.state.crews
    types = []
    for pb in pins.types.values():
        d = pb.to_dict()
        d["history"] = _history_view(pb, hist.get(pb.service))
        d["program_name"] = crews.program_name(pb.program)
        types.append(d)
    return {"version": pins.version, "rubric": dict(pins.rubric),
            "global_cues": {k: list(v) for k, v in pins.global_cues.items()},
            "editable": list(EDITABLE), "editing_enabled": app.state.playbooks.overrides_path is not None,
            "note": "Demo defaults, not Louisville Metro policy.", "types": types,
            "history": app.state.playbooks.history(20)}


@router.put("/playbooks/{service:path}")
async def edit_playbook(service: str, request: Request):
    body = await request.json()
    fields = body.get("fields") or {}
    try:
        pb = request.app.state.playbooks.update(service, fields, note=str(body.get("note", "")))
    except PlaybookError as e:
        raise HTTPException(400, str(e))
    version = request.app.state.playbooks.version
    request.app.state.audit.write("playbook_edit", service=service, fields=fields, version=version, by="supervisor")
    _notify(request, "playbook_changed", service=service, version=version)
    return {"version": version, "playbook": pb.to_dict()}


@router.delete("/playbooks/{service:path}/override")
async def reset_playbook(service: str, request: Request):
    try:
        pb = request.app.state.playbooks.reset(service)
    except PlaybookError as e:
        raise HTTPException(400, str(e))
    version = request.app.state.playbooks.version
    request.app.state.audit.write("playbook_reset", service=service, version=version, by="supervisor")
    _notify(request, "playbook_changed", service=service, version=version)
    return {"version": version, "playbook": pb.to_dict()}


@router.get("/crews")
async def crews(request: Request):
    return request.app.state.crews.summary()


@router.get("/audit")
async def audit(request: Request, n: int = 50):
    return {"entries": request.app.state.audit.tail(min(max(n, 1), 500))}


def _notify(request: Request, type_: str, **data) -> None:
    """Tell a live session that the rules changed (it keeps its pinned version)."""
    mgr = getattr(request.app.state, "sessions", None)
    s = mgr.active() if mgr else None
    if s is not None:
        s.events.emit(type_, **data, note="takes effect on the next run; this session keeps its pinned version")
