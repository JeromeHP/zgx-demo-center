"""HTTP API for the agentic layer: playbooks, crews, sessions, plans.

Kept out of main.py, which holds the Phase 1 map and research routes.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.agent import sessions as sessions_mod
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


# -- sessions ---------------------------------------------------------------------------

def _mgr(request: Request) -> sessions_mod.SessionManager:
    mgr = getattr(request.app.state, "sessions", None)
    if mgr is None:
        raise HTTPException(503, "311 data not installed -- run Install from the Demo Center")
    return mgr


RECORDED = "this is a recorded run being played back: nothing in it can be changed"


def _session(request: Request, sid: str, *, act: bool = False):
    """The session; `act=True` for anything that would change it, which a recorded run
    (agent/recording.py) refuses."""
    s = _mgr(request).get(sid)
    if s is None:
        raise HTTPException(404, "no such session")
    if act and getattr(s, "recorded", False):
        raise HTTPException(409, RECORDED)
    return s


def _snap(s, key: str, missing: str):
    """A recorded run's snapshot of `key` at its current position."""
    v = s.snap(key)
    if v is None:
        raise HTTPException(404, missing)
    return v


@router.get("/replay_days")
async def replay_days(request: Request):
    store = request.app.state.store
    return {"days": sessions_mod.REPLAY_DAYS, "live_as_of": store.as_of.isoformat() if store and store.as_of else None,
            "clock_note": "The city's data has dates, not times: the replay clock is simulated."}


@router.post("/sessions")
async def create_session(request: Request):
    body = await request.json()
    mgr = _mgr(request)
    active = mgr.active()
    if active is not None:
        if not body.get("replace"):
            raise HTTPException(409, f"session {active.id} is still active; end it or pass replace=true")
        mgr.cancel(active)
    mode = body.get("mode", "replay")
    day = None
    if mode == "replay":
        try:
            day = dt.date.fromisoformat(str(body.get("day", "")))
        except ValueError:
            raise HTTPException(400, "day must be YYYY-MM-DD")
    sample = body.get("sample")
    sample = int(sample) if sample not in (None, "", "all", 0) else None
    try:
        s = mgr.create(mode=mode, day=day, sample=sample, hands_free=bool(body.get("hands_free")))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"id": s.id, "status": s.status}


@router.get("/sessions/active")
async def active_session(request: Request):
    s = _mgr(request).active()
    return {"id": s.id if s else None}


@router.get("/sessions/{sid}/state")
async def session_state(request: Request, sid: str):
    return _session(request, sid).snapshot()


@router.get("/sessions/{sid}/events")
async def session_events(request: Request, sid: str, after: int = 0):
    """SSE with replay, copied from pii main.py: `id:` on every event so the
    browser's auto-reconnect sends Last-Event-ID and gets exactly what it missed."""
    s = _session(request, sid)
    try:
        after = max(after, int(request.headers.get("last-event-id", "0") or 0))
    except ValueError:
        pass

    async def gen():
        yield "retry: 2000\n\n"
        async for ev in s.events.stream(after):
            if ev is None:
                yield ": keepalive\n\n"
                continue
            yield f"id: {ev['seq']}\nevent: {ev['type']}\ndata: {json.dumps(ev, default=str)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/sessions/{sid}/control")
async def session_control(request: Request, sid: str):
    body = await request.json()
    s, mgr = _session(request, sid, act=body.get("action") != "end"), _mgr(request)
    action = body.get("action")
    if action in ("pause", "resume"):
        mgr.pause(s, action == "pause")
    elif action == "hands_free":
        mgr.set_hands_free(s, bool(body.get("on")))
    elif action == "end":
        mgr.cancel(s)
    else:
        raise HTTPException(400, "action must be pause, resume, hands_free or end")
    return {"status": s.status, "hands_free": s.hands_free}


@router.post("/sessions/{sid}/review")
async def session_review(request: Request, sid: str):
    body = await request.json()
    s = _session(request, sid, act=True)
    decisions = body.get("decisions") or []
    if not isinstance(decisions, list) or not decisions:
        raise HTTPException(400, "decisions: a non-empty list of {ref, action, type?, priority?, duplicate?}")
    return {"results": _mgr(request).review(s, decisions)}


@router.get("/sessions/{sid}/score")
async def session_score(request: Request, sid: str):
    s = _session(request, sid)
    if getattr(s, "recorded", False):
        return s.snap("score") or {}
    return s.score


# -- planning ---------------------------------------------------------------------------

@router.get("/sessions/{sid}/programs")
async def session_programs(request: Request, sid: str):
    s = _session(request, sid)
    if getattr(s, "recorded", False):
        return _snap(s, "programs", "the recorded run has not reached planning yet")
    return _mgr(request).programs(s)


@router.post("/sessions/{sid}/plans")
async def start_plan(request: Request, sid: str):
    body = await request.json()
    s, mgr = _session(request, sid, act=True), _mgr(request)
    try:
        if body.get("program") == "all":
            return {"plans": mgr.plan_all(s)}
        plan = mgr.start_plan(s, str(body.get("program", "")), extra_crews=int(body.get("extra_crews", 0)),
                              extra_minutes=int(body.get("extra_minutes", 0)))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"plans": [plan.id]}


@router.get("/sessions/{sid}/plans/{pid}")
async def plan_detail(request: Request, sid: str, pid: str):
    s = _session(request, sid)
    if getattr(s, "recorded", False):
        return _snap(s, f"plan:{pid}", "no such plan at this point of the recorded run")
    plan = s.plans.get(pid)
    if plan is None:
        raise HTTPException(404, "no such plan")
    return plan.detail()


@router.post("/sessions/{sid}/plans/{pid}/decision")
async def plan_decision(request: Request, sid: str, pid: str):
    body = await request.json()
    try:
        return _mgr(request).decide_plan(_session(request, sid, act=True), pid, body)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/sessions/{sid}/plans/{pid}/whatif")
async def plan_whatif(request: Request, sid: str, pid: str):
    body = await request.json()
    try:
        extra_crews = max(-10, min(10, int(body.get("extra_crews", 0))))
        extra_minutes = max(-240, min(240, int(body.get("extra_minutes", 0))))
        return _mgr(request).whatif(_session(request, sid, act=True), pid, extra_crews, extra_minutes)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/sessions/{sid}/partners/send")
async def partners_send(request: Request, sid: str):
    return _mgr(request).send_partners(_session(request, sid, act=True))


# -- citizen side (2D) ----------------------------------------------------------------

@router.get("/addresses")
async def addresses(request: Request, q: str = ""):
    world = request.app.state.world
    if world is None:
        return {"addresses": []}
    return {"addresses": await asyncio.to_thread(world.suggest_addresses, q)}


@router.post("/sessions/{sid}/complaints")
async def complaint(request: Request, sid: str):
    body = await request.json()
    s = _session(request, sid, act=True)
    if s.status in ("done", "cancelled", "failed"):
        raise HTTPException(400, "this session has ended; start a new one")
    try:
        lat = float(body["lat"]) if body.get("lat") is not None else None
        lon = float(body["lon"]) if body.get("lon") is not None else None
        return await _mgr(request).complaint(s, description=str(body.get("description", "")),
                                             address=body.get("address") or None, lat=lat, lon=lon)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))


@router.post("/sessions/{sid}/notes")
async def notes(request: Request, sid: str):
    """Citizen notes for some requests: templates, or (polish/lang) a checked model rewrite."""
    body = await request.json()
    s, mgr = _session(request, sid, act=True), _mgr(request)
    refs = [str(r) for r in (body.get("refs") or [])][:20]
    lang = body.get("lang", "en")
    if body.get("polish") or lang != "en":
        try:
            return {"notes": await mgr.polish(s, refs, lang)}
        except ValueError as e:
            raise HTTPException(400, str(e))
    return {"notes": mgr.notes(s, refs)}


@router.get("/sessions/{sid}/plans/{pid}/notes")
async def plan_notes(request: Request, sid: str, pid: str, limit: int = 8):
    s = _session(request, sid)
    if getattr(s, "recorded", False):
        return {"notes": (s.snap(f"notes:{pid}") or [])[:min(max(limit, 1), 20)]}
    try:
        return {"notes": _mgr(request).plan_notes(_session(request, sid), pid, min(max(limit, 1), 20))}
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.get("/booth")
async def booth_status(request: Request):
    b = getattr(request.app.state, "booth", None)
    return b.status() if b else {"on": False}


@router.post("/booth")
async def booth_control(request: Request):
    body = await request.json()
    b = getattr(request.app.state, "booth", None)
    if b is None:
        raise HTTPException(503, "311 data not installed")
    try:
        if body.get("action") == "start":
            b.start(int(body["sample"]) if body.get("sample") else None, body.get("source"))
        elif body.get("action") == "stop":
            b.stop()
        elif body.get("action") == "source":
            b.set_source(str(body.get("source", "")))
        else:
            raise HTTPException(400, "action must be start, stop or source")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return b.status()
