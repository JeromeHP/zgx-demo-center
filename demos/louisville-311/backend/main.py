"""
Louisville 311 Service Desk
Powered by HP ZGX Nano AI Station

Louisville Metro's 311 service requests on an interactive map, with a research
chatbot that answers plain-language questions by writing SQL on a local LLM.

  - DuckDB holds the record in memory; the map asks for H3 hex bins when
    zoomed out and individual requests when zoomed in (store.py).
  - A question goes to qwen3.6:35b on host Ollama -- the same resident copy
    PII and Grant Machine use -- comes back as SQL plus a map filter, is
    checked by sqlguard, runs, and is summarized from the result table alone
    (research.py). Deep mode (deep.py) gives the model tools instead -- SQL,
    full-text search, charts, the map -- for up to 8 turns, and checks every
    number in its briefing against what the tools returned.
  - The basemap is a PMTiles extract served from this container, so the demo
    needs no internet once installed.

Ported from wildfire-atlas (see README.md, "What came from Wildfire").
Later phases add the dispatcher's triage agents, crew planning, the citizen
assistant and the live 2026 feed (PROGRESS.md).

Demo Center port: 8100 (RUNBOOK.md port map).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend import deep, llm, research
from backend.agent.world import World
from backend.agent.booth import Booth
from backend.agent.recording import RecordingStore
from backend.agent.sessions import SessionManager
from backend.api_agents import router as agents_router
from backend.audit import Audit
from backend.crews import CrewBook
from backend.insights import Insights
from backend.lane import Lane, gated
from backend.llm import LEDGER, MODEL_LABEL, OLLAMA_MODEL, OllamaChat, chat_with_retry, ollama_chat
from backend.playbooks import PlaybookBook
from backend.sources import HISTORICAL, LIVE_SOURCES
from backend.sqlguard import SQLRejected, district_filter_note, guard_select, guard_where, stray_district_filter
from backend.store import Filters, QueryTimeout, Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("louisville-311")

# 0.0.0.0, not the tailnet IP: the install API's readiness probe hits
# 127.0.0.1, and tools/lockdown-tailnet.sh filters at the network layer instead.
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", 8100))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/app/data"))
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", "/app/frontend"))
CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "/app/config"))
# The one writable place (docker-compose mounts ./runtime). If it is missing or
# read-only, the demo still runs; playbook edits and the audit log are off.
RUNTIME_DIR = Path(os.environ.get("RUNTIME_DIR", "/app/runtime"))
PARQUET = DATA_DIR / "requests.parquet"
# The Demo Center's install API: its /sysinfo names the hardware a booth recording ran on.
INSTALL_API = os.environ.get("INSTALL_API_URL", "http://localhost:8086").rstrip("/")
SERVICE_MARKER = "louisville-311"


def _status_as_of() -> dict[str, dt.date] | None:
    """Per layer, the day the city last edited it (MANIFEST.json, from the
    FeatureServer's editingInfo) -- what each layer's OPEN/CLOSED is true as of."""
    try:
        fetched = json.loads((DATA_DIR / "MANIFEST.json").read_text())["requests"]["fetched"]
        out = {}
        for layer, m in fetched.items():
            stamp = m.get("source_last_edit") or m.get("fetched_at")
            if stamp:
                out[layer] = dt.datetime.fromisoformat(stamp).date()
        return out or None
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _agent_layers() -> list[str] | None:
    """The layers the agents work (sources.yaml `agents: true`), as built."""
    try:
        return json.loads((DATA_DIR / "MANIFEST.json").read_text())["requests"].get("agent_layers") or None
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _load_store() -> Store | None:
    if not PARQUET.exists():
        logger.error("%s missing -- run Install (scripts/fetch_data.sh)", PARQUET)
        return None
    store = Store(PARQUET, as_of=_status_as_of(), agent_layers=_agent_layers())
    logger.info("Loaded %d requests (%s to %s, status as of %s) in %.1fs; text search: %s over %d descriptions "
                "(%.1fs)", store.rows, *store.date_range, store.as_of, store.load_s, store.text_engine, store.text_rows,
                store.text_index_s)
    return store


async def _hardware(http: httpx.AsyncClient) -> dict:
    """What this box is, as the Demo Center reports it -- never guessed (HARDWARE_PROFILES.md)."""
    try:
        r = await http.get(f"{INSTALL_API}/sysinfo", timeout=3.0)
        d = r.json()
        return {k: d.get(k) or "unknown" for k in ("device_label", "accelerator", "profile", "arch")}
    except Exception:  # noqa: BLE001
        return {"device_label": "unknown", "accelerator": "unknown", "profile": "unknown", "arch": "unknown"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    host_ip = os.environ.get("HOST_IP", "")
    print("\n" + "=" * 66 + "\n  Louisville 311 Service Desk\n"
          f"  {MODEL_LABEL} | Ollama | DuckDB\n" + "=" * 66
          + f"\n\n  ➡  http://{host_ip or 'localhost'}:{PORT}\n" + "=" * 66 + "\n")
    app.state.store = await asyncio.to_thread(_load_store)
    app.state.http = httpx.AsyncClient(timeout=llm.INFERENCE_TIMEOUT)
    app.state.lane = Lane()
    app.state.deep_chat = OllamaChat(ledger=LEDGER)   # research deep mode's tool-calling client
    writable = RUNTIME_DIR.is_dir() and os.access(RUNTIME_DIR, os.W_OK)
    if not writable:
        logger.warning("%s is not writable: playbook edits and the audit log are disabled", RUNTIME_DIR)
    app.state.playbooks = PlaybookBook(CONFIG_DIR / "playbooks.yaml",
                                       RUNTIME_DIR / "playbook_overrides.json" if writable else None)
    app.state.crews = CrewBook(CONFIG_DIR / "crews.yaml")
    app.state.audit = Audit(RUNTIME_DIR / "audit.jsonl" if writable else None)
    app.state.world = World(app.state.store) if app.state.store else None
    app.state.insights = Insights(app.state.store) if app.state.store else None
    app.state.history = await asyncio.to_thread(app.state.world.history_stats) if app.state.world else {}
    app.state.sessions = SessionManager(
        world=app.state.world, playbooks=app.state.playbooks, crews=app.state.crews, lane=app.state.lane,
        chat=OllamaChat(ledger=LEDGER), audit=app.state.audit, history=app.state.history) if app.state.world else None
    app.state.booth = Booth(
        app.state.sessions,
        recordings=RecordingStore(RUNTIME_DIR / "recordings" if writable else None, CONFIG_DIR / "recordings"),
        hardware=lambda: _hardware(app.state.http)) if app.state.sessions else None
    try:
        yield
    finally:
        await app.state.http.aclose()


app = FastAPI(title="Louisville 311 Service Desk", version="0.2.0", lifespan=lifespan)
app.include_router(agents_router)

# Basemap PMTiles and the glyph/sprite assets. StaticFiles answers HTTP Range
# requests, which is how the PMTiles client reads the archive.
for mount, sub in (("/tiles", "tiles"), ("/assets", "assets")):
    if (DATA_DIR / sub).is_dir():
        app.mount(mount, StaticFiles(directory=DATA_DIR / sub), name=sub)
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.middleware("http")
async def _revalidate_static(request: Request, call_next):
    """The page's ES modules must not be served stale from a browser's heuristic cache after
    an update (a new app.js importing an old module breaks the page). no-cache still lets the
    browser keep them: it revalidates by ETag and gets a 304."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _store(request: Request) -> Store:
    store = request.app.state.store
    if store is None:
        raise HTTPException(503, "311 data not installed -- run Install from the Demo Center")
    return store


def _csv(v: str | None) -> list[str]:
    return [x for x in (v or "").split(",") if x]


def _date(v: str | None, name: str) -> dt.date | None:
    if not v:
        return None
    try:
        return dt.date.fromisoformat(v)
    except ValueError:
        raise HTTPException(400, f"{name} must be YYYY-MM-DD")


def _filters(date_from, date_to, service, group, district, status, where) -> Filters:
    try:
        districts = [int(d) for d in _csv(district)]
    except ValueError:
        raise HTTPException(400, "district must be comma-separated numbers")
    if status and status not in ("OPEN", "CLOSED"):
        raise HTTPException(400, "status must be OPEN or CLOSED")
    f = Filters(date_from=_date(date_from, "date_from"), date_to=_date(date_to, "date_to"),
                services=_csv(service), groups=_csv(group), districts=districts,
                status=status or None, where=where or "")
    try:
        f.sql()  # validates `where` once, up front, for a clean 400
    except SQLRejected as e:
        raise HTTPException(400, f"map filter rejected: {e}")
    return f


# -- pages and service --------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return HTMLResponse(index.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Louisville 311 Service Desk</h1><p>index.html not found.</p>")


@app.get("/api/metrics")
async def api_metrics():
    """Session token totals for the shared chrome."""
    return LEDGER.snapshot()


@app.get("/api/health")
async def health(request: Request):
    """Ready = data loaded AND the model pulled in Ollama. Either missing is a
    demo that will fail on first use, so it reports degraded, not healthy."""
    store = request.app.state.store
    model_ok, error = await llm.model_registered(request.app.state.http)
    if store is None:
        error = "311 data not installed (data/requests.parquet)"
    return {
        # Marker the container healthcheck greps for.
        "service": SERVICE_MARKER,
        "status": "healthy" if (model_ok and store is not None) else "degraded",
        "requests_loaded": store.rows if store else 0,
        "model": MODEL_LABEL, "ollama_model": OLLAMA_MODEL, "error": error,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


@app.get("/api/summary")
async def summary(request: Request):
    return await asyncio.to_thread(_store(request).summary)


@app.get("/api/sources")
async def sources():
    manifest = DATA_DIR / "MANIFEST.json"
    return {
        "historical": HISTORICAL.__dict__,
        "live": [s.info.__dict__ for s in LIVE_SOURCES],
        "manifest": json.loads(manifest.read_text()) if manifest.exists() else None,
        "basemap": (DATA_DIR / "tiles" / "basemap.pmtiles").exists(),
    }


# -- map ------------------------------------------------------------------------

@app.get("/api/map")
async def map_requests(request: Request, zoom: float = 10.0, bbox: str | None = None,
                       date_from: str | None = None, date_to: str | None = None,
                       service: str | None = None, group: str | None = None,
                       district: str | None = None, status: str | None = None, where: str | None = None):
    store = _store(request)
    f = _filters(date_from, date_to, service, group, district, status, where)
    box = None
    if bbox:
        try:
            box = tuple(float(x) for x in bbox.split(","))
            assert len(box) == 4
        except (ValueError, AssertionError):
            raise HTTPException(400, "bbox must be west,south,east,north")
    try:
        return await asyncio.to_thread(store.map, f, box, zoom)
    except QueryTimeout as e:
        raise HTTPException(504, str(e))


@app.get("/api/timeline")
async def timeline(request: Request, service: str | None = None, group: str | None = None,
                   district: str | None = None, status: str | None = None, where: str | None = None):
    f = _filters(None, None, service, group, district, status, where)
    return await asyncio.to_thread(_store(request).timeline, f)


@app.get("/api/request/{rid}")
async def request_detail(request: Request, rid: str):
    row = await asyncio.to_thread(_store(request).request, rid)
    if row is None:
        raise HTTPException(404, "no such request")
    return row


# -- research (quick mode) -------------------------------------------------------

def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def answer(store: Store, question: str, chat) -> AsyncIterator[str]:
    """The /api/research/ask pipeline as an SSE generator. `chat(messages,
    options, on_token=None)` is the model; injected so tests can fake it.
    Ported from wildfire-atlas main.answer() unchanged in shape: plan, one
    repair round, result, streamed summary."""
    yield _sse("status", {"stage": "plan", "text": f"Writing SQL with {MODEL_LABEL}…"})
    messages = research.plan_messages(question, store)
    plan = sql = map_where = None
    cols = rows = None
    ms = 0.0
    last_error = ""
    for attempt in range(2):  # one repair round
        try:
            reply = await chat_with_retry(chat, messages, {"json": True, "num_predict": 700})
        except Exception as e:  # noqa: BLE001 -- model unreachable: say so, never hang the UI
            logger.error("plan call failed: %s", e)
            yield _sse("error", {"text": f"The model did not answer ({OLLAMA_MODEL}): {e}"})
            return
        try:
            plan = research.parse_plan(reply["text"])
            sql = guard_select(plan["sql"])
            if attempt == 0 and (stray := stray_district_filter(sql)):
                raise SQLRejected(district_filter_note(stray))   # the repair round runs whatever comes back
            map_where = guard_where(plan["map_where"]) if plan["map_where"] else ""
            cols, rows, ms = await asyncio.to_thread(store.run, sql)
            break
        except Exception as e:  # noqa: BLE001 -- parse, guard, timeout, DuckDB: all repairable
            last_error = str(e).splitlines()[0][:300]
            logger.info("ask attempt %d failed: %s", attempt + 1, last_error)
            messages = messages + [{"role": "assistant", "content": reply["text"]},
                                   {"role": "user", "content": research.REPAIR_PROMPT.format(error=last_error)}]
            if attempt == 0:
                yield _sse("status", {"stage": "repair", "text": f"Fixing the query: {last_error}"})
    if rows is None:
        yield _sse("error", {"text": f"Could not answer that one: {last_error}"})
        return

    data_rows = research.jsonable_rows(rows)
    yield _sse("result", {"title": plan["title"], "sql": sql, "map_where": map_where,
                          "columns": cols, "rows": data_rows, "ms": round(ms, 1)})
    yield _sse("status", {"stage": "summary", "text": "Writing the briefing…"})

    queue: asyncio.Queue = asyncio.Queue()

    async def on_token(piece):
        await queue.put(piece)

    async def run_summary():
        try:
            await chat(research.summary_messages(question, sql, cols, data_rows, store), {"num_predict": 450},
                       on_token=on_token)
        finally:
            await queue.put(None)

    task = asyncio.create_task(run_summary())
    while (piece := await queue.get()) is not None:
        yield _sse("token", {"text": piece})
    try:
        await task
    except Exception as e:  # noqa: BLE001
        yield _sse("error", {"text": f"summary failed: {e}"})
        return
    yield _sse("done", {})


@app.post("/api/research/ask")
async def research_ask(request: Request):
    body = await request.json()
    question = str(body.get("question", "")).strip()[:500]
    if not question:
        raise HTTPException(400, "question is required")
    store = _store(request)
    http = request.app.state.http

    lane = request.app.state.lane

    async def chat(messages, options, on_token=None):
        # Research jumps the queue (a person is watching a spinner), but still
        # waits for the call in flight: one model, one call at a time.
        async with lane.slot(Lane.RESEARCH):
            return await ollama_chat(http, messages, dict(options), on_token)

    return StreamingResponse(answer(store, question, chat), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# -- leadership insights -----------------------------------------------------------

def _insights(request: Request) -> Insights:
    _store(request)
    return request.app.state.insights


@app.get("/api/insights/aging")
async def insights_aging(request: Request):
    return await asyncio.to_thread(_insights(request).aging)


@app.get("/api/insights/hotspots")
async def insights_hotspots(request: Request, group: str | None = None):
    ins = _insights(request)
    if group and group not in research.GROUP_NAMES:
        raise HTTPException(400, f"group must be one of: {', '.join(research.GROUP_NAMES)}")
    return await asyncio.to_thread(ins.hotspots, group or None)


@app.get("/api/insights/equity")
async def insights_equity(request: Request):
    return await asyncio.to_thread(_insights(request).equity)


INSIGHTS_BRIEF_PROMPT = """You are briefing the director of Louisville Metro 311. These figures were computed by SQL
from the city's 311 record; they are the ONLY facts you may use:

{context}

Write a briefing of 5-7 sentences: what needs attention first, and why. Describe what the figures show; do not
explain causes or say what a figure "reflects", "indicates" or "is driven by" unless the text above says so --
where the cause is unknown, say it is unknown. Use ONLY numbers that appear above,
written as they appear (you may add thousands separators) -- no new arithmetic, percentages or totals. Say where a
measure has limits when it matters: open status is recorded only for requests filed from 2022; hand-off types
close when passed on, not when fixed, so a hand-off type open for years is a request never closed in the 311
system, not a repair still waiting; a long tail of very old open requests is partly a records problem (work done
but never closed) -- itself worth fixing; more requests means more demand reported, not necessarily more problems.
No headings, no bullet points, no markdown."""


async def insights_brief_stream(ins: Insights, chat) -> AsyncIterator[str]:
    """The leadership briefing: one streamed call over the three insights, then the same
    number check deep research uses (deep.ground) against the insight results."""
    try:
        context = await asyncio.to_thread(ins.brief_context)
        known: set[float] = set()
        for res in await asyncio.to_thread(ins.numbers):
            deep._collect(res, known)
    except Exception as e:  # noqa: BLE001
        yield _sse("error", {"text": f"insights failed: {e}"})
        return
    yield _sse("status", {"text": f"Writing the briefing with {MODEL_LABEL}…"})
    queue: asyncio.Queue = asyncio.Queue()
    parts: list[str] = []

    async def on_token(piece):
        parts.append(piece)
        await queue.put(piece)

    async def run():
        try:
            await chat([{"role": "user", "content": INSIGHTS_BRIEF_PROMPT.format(context=context)}],
                       {"num_predict": 600}, on_token=on_token)
        finally:
            await queue.put(None)

    task = asyncio.create_task(run())
    while (piece := await queue.get()) is not None:
        yield _sse("token", {"text": piece})
    try:
        await task
    except Exception as e:  # noqa: BLE001
        yield _sse("error", {"text": f"The model did not answer ({OLLAMA_MODEL}): {e}"})
        return
    yield _sse("grounding", deep.ground("".join(parts), known))
    yield _sse("done", {})


@app.post("/api/insights/brief")
async def insights_brief(request: Request):
    ins = _insights(request)
    http, lane = request.app.state.http, request.app.state.lane

    async def chat(messages, options, on_token=None):
        async with lane.slot(Lane.RESEARCH):
            return await ollama_chat(http, messages, dict(options), on_token)

    return StreamingResponse(insights_brief_stream(ins, chat), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# -- research (deep mode) ----------------------------------------------------------

@app.post("/api/research/deep")
async def research_deep(request: Request):
    """Deep mode: the agent loop in deep.py (tools over the sealed store, up to
    DEEP_MAX_TURNS model calls), then a streamed briefing whose numbers are
    checked against the tool results. Every call takes the research lane slot,
    one at a time, so a replay's triage can run between turns."""
    body = await request.json()
    question = str(body.get("question", "")).strip()[:500]
    if not question:
        raise HTTPException(400, "question is required")
    store = _store(request)
    chat = gated(request.app.state.deep_chat, request.app.state.lane, Lane.RESEARCH)
    return StreamingResponse(deep.answer(store, question, chat), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.exception_handler(SQLRejected)
async def _rejected(_req, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
