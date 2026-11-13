"""
PII Redaction Agent -- FastAPI backend.

One model, one agent: qwen3.6:35b (host Ollama) drives a tool loop over rules,
a GLiNER2 PII detector (CPU, in this container), OCR, and its own contextual
and adversarial passes, then pauses for a human on anything uncertain. See
README.md for the presenter's view and agent/orchestrator.py for the loop.

Documents never touch disk unless the presenter saves one to My documents
(library.py, opt-in per file): uploads, findings, outputs and reports live in
memory for the last MAX_RUNS runs and are gone when the container stops.

Serves the API at the root and the frontend at /app/ on :8000 (shared with
maritime and pharmacy; the launcher runs one at a time).
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import OrderedDict
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import categories, documents, library, samples
from backend.agent.orchestrator import Agent
from backend.agent.state import RunState
from backend.agent.tools import add_human_span, apply_human_decisions
from backend.detectors.ner import NerDetector
from backend.llm import OllamaChat
from backend.policies import POLICIES
from backend.report import to_csv

# Session token accounting for the shared ZGX chrome (demos/ui/README.md).
try:  # noqa: E402
    from zgx_metrics import TokenLedger
except ImportError:  # pragma: no cover - depends on how the container launches
    # Two launch styles in this suite put a different directory on sys.path:
    #   python3 backend/main.py      -> /app/backend  (plain import works)
    #   uvicorn backend.main:app     -> /app          (backend is a package)
    # pii and ballistics use the second and crash-looped on ModuleNotFoundError
    # until this fallback existed. Covering both is cheaper than making every
    # demo agree on a launch style.
    from backend.zgx_metrics import TokenLedger

SERVICE = "pii-agent"     # the compose healthcheck greps for this; :8000 is shared
MAX_RUNS = 10

LEDGER = TokenLedger()
CHAT = OllamaChat(ledger=LEDGER)
NER = NerDetector()
RUNS: "OrderedDict[str, RunState]" = OrderedDict()
TASKS: dict[str, asyncio.Task] = {}
MODEL_INFO: dict = {"name": CHAT.model}

app = FastAPI(title="PII Redaction Agent")


@app.on_event("startup")
async def _startup():
    # Both loads happen while the launcher shows "starting", not on the first click.
    async def warm():
        await CHAT.warm()
        h = await CHAT.health()
        MODEL_INFO.update({"name": CHAT.model, "digest": h.get("model_digest"),
                           "context_length": h.get("context_length")})
    asyncio.create_task(warm())
    if NER.available():
        asyncio.create_task(asyncio.to_thread(_safe_load_ner))


def _safe_load_ner():
    try:
        NER.load()
    except Exception:
        pass   # NER.error carries the reason to /api/health and the timeline


def _active() -> RunState | None:
    for rid, t in TASKS.items():
        if not t.done():
            return RUNS.get(rid)
    return None


def _run(run_id: str) -> RunState:
    st = RUNS.get(run_id)
    if st is None:
        raise HTTPException(404, "No such run (runs are kept in memory only, and only the last ten).")
    return st


# -- status -----------------------------------------------------------------

@app.get("/api/metrics")
async def api_metrics():
    """Session token totals for the shared chrome."""
    return LEDGER.snapshot()


@app.get("/api/health")
async def health():
    o = await CHAT.health()
    active = _active()
    return {"service": SERVICE, "status": "ok" if o.get("ollama_reachable") and o.get("model_present") else "degraded",
            "model": CHAT.model, "ollama": o, "detector": NER.status(), "ocr": documents.ocr_available(),
            "active_run": active.id if active else None}


@app.get("/api/scenarios")
async def list_scenarios():
    return {"scenarios": samples.scenarios()}


@app.get("/api/policies")
async def list_policies():
    return {"policies": [{**p.to_dict(), "guidance": p.guidance} for p in POLICIES.values()],
            "categories": categories.as_table()}


@app.get("/api/samples/{scenario_id}/file")
async def sample_file(scenario_id: str):
    sc = samples.get(scenario_id)
    if not sc:
        raise HTTPException(404, "No such scenario")
    return Response(samples.read(sc), media_type=_media(sc["file"]),
                    headers={"Content-Disposition": f'inline; filename="{os.path.basename(sc["file"])}"'})


def _media(name: str) -> str:
    return {".pdf": "application/pdf", ".docx": documents.DOCX_MIME, ".png": "image/png", ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg", ".txt": "text/plain; charset=utf-8"}.get(os.path.splitext(name)[1].lower(),
                                                                             "application/octet-stream")


# -- My documents ---------------------------------------------------------------

@app.get("/api/library")
async def library_list():
    return {"available": library.available(), "files": library.list_files(),
            "max_mb": documents.MAX_UPLOAD_BYTES // (1024 * 1024)}


@app.post("/api/library")
async def library_add(files: list[UploadFile] = File(...)):
    saved, errors = [], []
    for f in files:
        try:
            saved.append(library.save(f.filename or "document", await f.read()))
        except library.LibraryError as e:
            errors.append(str(e))
    if not saved and errors:
        raise HTTPException(400, " ".join(errors))
    return {"saved": saved, "errors": errors}


@app.delete("/api/library/{name}")
async def library_remove(name: str):
    try:
        library.delete(name)
    except library.LibraryError as e:
        raise HTTPException(404, str(e))
    return {"deleted": name}


@app.get("/api/library/{name}/file")
async def library_file(name: str):
    try:
        data = library.read(name)
    except library.LibraryError as e:
        raise HTTPException(404, str(e))
    # filename* so a non-ASCII name (Bergstraße.pdf) survives the latin-1 header
    return Response(data, media_type=_media(name),
                    headers={"Content-Disposition": f"inline; filename*=UTF-8''{quote(name)}"})


# -- runs ---------------------------------------------------------------------

@app.post("/api/runs")
async def start_run(scenario_id: str | None = Form(None), library_file: str | None = Form(None),
                    policy: str = Form("auto"), label_mode: str = Form("box"), review_mode: str = Form("pause"),
                    file: UploadFile | None = File(None)):
    if _active():
        raise HTTPException(409, "A run is already in progress. Wait for it, or cancel it.")
    if policy != "auto" and policy not in POLICIES:
        raise HTTPException(400, f"Unknown policy {policy!r}")
    if review_mode not in ("pause", "auto"):
        raise HTTPException(400, "review_mode must be 'pause' or 'auto'")
    if file is not None and file.filename:
        name, data = file.filename, await file.read()
    elif library_file:
        try:
            name, data = library_file, library.read(library_file)
        except library.LibraryError as e:
            raise HTTPException(404, str(e))
    elif scenario_id:
        sc = samples.get(scenario_id)
        if not sc:
            raise HTTPException(404, "No such scenario")
        name, data = os.path.basename(sc["file"]), samples.read(sc)
    else:
        raise HTTPException(400, "Choose a scenario or upload a file.")
    try:
        doc = await asyncio.to_thread(documents.load, name, data)
    except documents.DocumentError as e:
        raise HTTPException(422, str(e))

    st = RunState(doc=doc, requested_policy=policy, label_mode=(label_mode == "label"),
                  review_mode=review_mode,
                  scenario_id=scenario_id if not (file and file.filename) and not library_file else None)
    RUNS[st.id] = st
    while len(RUNS) > MAX_RUNS:
        old_id, old = RUNS.popitem(last=False)
        old.doc.close()
        TASKS.pop(old_id, None)
    TASKS[st.id] = asyncio.create_task(Agent(st, CHAT, NER, LEDGER, MODEL_INFO).run())
    return {"run_id": st.id}


@app.get("/api/runs/{run_id}/state")
async def run_state(run_id: str):
    st = _run(run_id)
    return {**st.snapshot(), "text": st.doc.text}


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str, request: Request, after: int = 0):
    st = _run(run_id)
    try:
        after = max(after, int(request.headers.get("last-event-id", "0")))
    except ValueError:
        pass

    async def gen():
        yield "retry: 2000\n\n"
        async for ev in st.events.stream(after):
            if await request.is_disconnected():
                return
            if ev is None:
                yield ": keepalive\n\n"
                continue
            yield f"id: {ev['seq']}\nevent: {ev['type']}\ndata: {json.dumps(ev, default=str)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class ReviewIn(BaseModel):
    decisions: list[dict]


@app.post("/api/runs/{run_id}/review")
async def review(run_id: str, body: ReviewIn):
    st = _run(run_id)
    errors = apply_human_decisions(st, body.decisions)
    st.events.emit("spans", spans=[s.to_dict() for s in st.spans], version=st.spans.version,
                   pending_review=len(st.pending_review))
    st.review_event.set()
    return {"pending": len(st.pending_review), "errors": errors}


class SpanIn(BaseModel):
    start: int
    end: int
    category: str = "QUASI"


@app.post("/api/runs/{run_id}/spans")
async def add_span(run_id: str, body: SpanIn):
    st = _run(run_id)
    if st.status not in ("running", "review"):
        raise HTTPException(409, "Findings can be added while the run is active.")
    try:
        sp = add_human_span(st, body.start, body.end, body.category)
    except ValueError as e:
        raise HTTPException(400, str(e))
    st.events.emit("spans", spans=[s.to_dict() for s in st.spans], version=st.spans.version,
                   pending_review=len(st.pending_review))
    return sp.to_dict()


@app.post("/api/runs/{run_id}/cancel")
async def cancel(run_id: str):
    st = _run(run_id)
    st.cancelled = True
    st.review_event.set()
    t = TASKS.get(run_id)
    if t and not t.done():
        t.cancel()
    return {"cancelled": True}


def _output(st: RunState):
    if st.output is None:
        raise HTTPException(409, "No output yet")
    return st.output


@app.get("/api/runs/{run_id}/document")
async def download(run_id: str):
    out = _output(_run(run_id))
    return Response(out.data, media_type=out.media_type,
                    headers={"Content-Disposition": f'attachment; filename="{out.filename}"'})


@app.get("/api/runs/{run_id}/output_text")
async def output_text(run_id: str):
    st = _run(run_id)
    out = _output(st)
    text = await asyncio.to_thread(documents.output_text, st.doc, out)
    return {"text": text, "residual": len(st.residual)}


@app.get("/api/runs/{run_id}/report.json")
async def report_json(run_id: str):
    st = _run(run_id)
    if st.report is None:
        raise HTTPException(409, "No report yet")
    return JSONResponse(st.report, headers={"Content-Disposition": f'attachment; filename="audit_{st.id}.json"'})


@app.get("/api/runs/{run_id}/report.csv")
async def report_csv(run_id: str):
    st = _run(run_id)
    if st.report is None:
        raise HTTPException(409, "No report yet")
    return Response(to_csv(st.report), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="audit_{st.id}.csv"'})


@app.get("/api/runs/{run_id}/pages/{page}.png")
async def page_png(run_id: str, page: int, redacted: int = 0):
    st = _run(run_id)
    if not st.doc.has_pages or not (0 <= page < len(st.doc.pages)):
        raise HTTPException(404, "No such page")
    if redacted:
        out = _output(st)
        pdf = out.pdf if st.doc.kind == "image" else out.data
        png = await asyncio.to_thread(documents.render_png, pdf, page, 1.5)
    else:
        png = await asyncio.to_thread(documents.page_png, st.doc, page, 1.5)
    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/")
async def root():
    return RedirectResponse("/app/")


# Frontend, served under /app/ (zgx-demo-center convention -- API routes above
# stay at root, matching frontend/app.js's absolute fetch() paths).
FRONTEND_DIR = os.environ.get("FRONTEND_DIR", "/app/frontend")
if not os.path.isdir(FRONTEND_DIR):
    _local_frontend = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend"))
    if os.path.isdir(_local_frontend):
        FRONTEND_DIR = _local_frontend


# The frontend changes without the page URL changing, and these files were
# served with no cache headers, so browsers kept app.js/app.css on a heuristic
# cache: a fix shipped, the launcher re-fetched index.html (it adds ?v=), and
# the browser still ran the old script. Seen live: a label fix that never
# reached the presenter. So index.html names its assets by modification time,
# and everything under /app/ is revalidated on every load (a cheap 304).
def _versioned_index() -> str:
    html = open(os.path.join(FRONTEND_DIR, "index.html"), encoding="utf-8").read()
    for asset in ("app.css", "app.js"):
        path = os.path.join(FRONTEND_DIR, asset)
        if os.path.isfile(path):
            v = int(os.path.getmtime(path))
            html = html.replace(f'"{asset}"', f'"{asset}?v={v}"')
    return html


class _RevalidatedStatic(StaticFiles):
    """StaticFiles that tells the browser to revalidate. Done here rather than
    as HTTP middleware, which would also wrap the SSE event streams."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


@app.get("/app/", response_class=HTMLResponse)
@app.get("/app/index.html", response_class=HTMLResponse)
async def index_page():
    return HTMLResponse(_versioned_index(), headers={"Cache-Control": "no-cache"})


if os.path.isdir(FRONTEND_DIR):
    app.mount("/app", _RevalidatedStatic(directory=FRONTEND_DIR, html=True), name="frontend")
