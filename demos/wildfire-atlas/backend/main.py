"""
Wildfire History Atlas
Powered by HP ZGX Nano AI Station

2.3 million US wildfires (USFS FPA-FOD, 1992-2020) on an interactive map,
with plain-language questions answered by a local LLM that writes the SQL.

  - DuckDB holds the record in memory; the map asks for H3 hex bins when
    zoomed out and individual fires when zoomed in.
  - A question goes to qwen3.6:35b on host Ollama (registered as
    `fire-analyst`, 8k context -- Modelfile.fire), comes back as SQL plus a
    map filter, is checked by sqlguard, runs, and is summarized from the
    result table alone.
  - The basemap is a PMTiles extract served from this container, so the
    historical demo needs no internet once installed.

Demo Center port: 8098 (RUNBOOK.md port map).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

# Session token accounting for the shared ZGX chrome (demos/ui/README.md).
try:  # noqa: E402
    from zgx_metrics import TokenLedger
except ImportError:  # pragma: no cover - depends on how the container launches
    # `uvicorn backend.main:app` puts /app on sys.path, not /app/backend.
    from backend.zgx_metrics import TokenLedger

try:  # noqa: E402 -- same two launch styles as above
    import analyst
    from atlas import Atlas, Filters, QueryTimeout
    from sources import HISTORICAL, LIVE_SOURCES
    from sqlguard import SQLRejected, guard_select, guard_where
except ImportError:  # pragma: no cover
    from backend import analyst
    from backend.atlas import Atlas, Filters, QueryTimeout
    from backend.sources import HISTORICAL, LIVE_SOURCES
    from backend.sqlguard import SQLRejected, guard_select, guard_where

LEDGER = TokenLedger()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("wildfire-atlas")

# 0.0.0.0, not the tailnet IP: the install API's readiness probe hits
# 127.0.0.1, and tools/lockdown-tailnet.sh filters at the network layer instead.
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", 8098))
# Native Ollama API (not /v1): it takes `think: false`, which qwen3.6 needs --
# with thinking on, a one-line SQL answer costs ~40 s of hidden reasoning.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "fire-analyst")
MODEL_LABEL = os.environ.get("MODEL_LABEL", "Qwen3.6 35B")
INFERENCE_TIMEOUT = float(os.environ.get("INFERENCE_TIMEOUT", "180"))
# Prompt-processing batch size. NOT a tuning knob: on this box (Ollama 0.40.3,
# GB10) qwen3.6:35b at the default 512 dies with "CUDA error: an illegal memory
# access" on any prompt of 1024+ tokens from a cold runner -- measured
# 2026-11-04: 1016-1019-token prompts ran, 1024/1025/1031 crashed, every time.
# The base qwen3.6:35b tag does the same, so it is not the Modelfile. At 256,
# the same prompts and 2.8k/4.6k-token ones all ran. The planner prompt is
# ~1.0k tokens, right on the edge, so this cannot be left to chance.
NUM_BATCH = int(os.environ.get("OLLAMA_NUM_BATCH", "256"))

DATA_DIR = Path(os.environ.get("DATA_DIR", "/app/data"))
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", "/app/frontend"))
PARQUET = DATA_DIR / "fires.parquet"


def _load_atlas() -> Atlas | None:
    if not PARQUET.exists():
        logger.error("%s missing -- run Install (scripts/fetch_data.sh)", PARQUET)
        return None
    atlas = Atlas(PARQUET)
    logger.info("Loaded %d fires (%s-%s) in %.1fs", atlas.rows, *atlas.year_range, atlas.load_s)
    return atlas


@asynccontextmanager
async def lifespan(app: FastAPI):
    host_ip = os.environ.get("HOST_IP", "")
    print("\n" + "=" * 66 + "\n  Wildfire History Atlas\n"
          f"  {MODEL_LABEL} | Ollama | DuckDB\n" + "=" * 66
          + f"\n\n  ➡  http://{host_ip or 'localhost'}:{PORT}\n" + "=" * 66 + "\n")
    app.state.atlas = await asyncio.to_thread(_load_atlas)
    app.state.http = httpx.AsyncClient(timeout=INFERENCE_TIMEOUT)
    try:
        yield
    finally:
        await app.state.http.aclose()


app = FastAPI(title="Wildfire History Atlas", version="1.0.0", lifespan=lifespan)

# Basemap/perimeter PMTiles and the glyph/sprite assets. StaticFiles answers
# HTTP Range requests, which is how the PMTiles client reads the archive.
for mount, sub in (("/tiles", "tiles"), ("/assets", "assets")):
    if (DATA_DIR / sub).is_dir():
        app.mount(mount, StaticFiles(directory=DATA_DIR / sub), name=sub)
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


def _atlas(request: Request) -> Atlas:
    atlas = request.app.state.atlas
    if atlas is None:
        raise HTTPException(503, "fire data not installed -- run Install from the Demo Center")
    return atlas


def _csv(v: str | None) -> list[str]:
    return [x for x in (v or "").split(",") if x]


def _filters(year_min, year_max, cause_class, cause, state, min_acres, where) -> Filters:
    f = Filters(year_min=year_min, year_max=year_max, cause_classes=_csv(cause_class),
                causes=_csv(cause), states=_csv(state), min_acres=min_acres, where=where or "")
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
    return HTMLResponse("<h1>Wildfire History Atlas</h1><p>index.html not found.</p>")


@app.get("/api/metrics")
async def api_metrics():
    """Session token totals for the shared chrome."""
    return LEDGER.snapshot()


@app.get("/api/health")
async def health(request: Request):
    """Ready = data loaded AND our model registered in Ollama. Either missing is
    a demo that will fail on first use, so it reports degraded, not healthy."""
    atlas = request.app.state.atlas
    model_ok, error = False, None
    try:
        r = await request.app.state.http.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
        names = {m.get("name") for m in r.json().get("models", [])}
        model_ok = OLLAMA_MODEL in names or f"{OLLAMA_MODEL}:latest" in names
        if not model_ok:
            error = f"{OLLAMA_MODEL} is not registered in Ollama (see install_plans.py)"
    except Exception as e:  # noqa: BLE001
        error = f"Ollama unreachable: {e}"
    if atlas is None:
        error = "fire data not installed (data/fires.parquet)"
    return {
        # Marker the container healthcheck greps for.
        "service": "wildfire-atlas",
        "status": "healthy" if (model_ok and atlas is not None) else "degraded",
        "fires_loaded": atlas.rows if atlas else 0,
        "model": MODEL_LABEL, "ollama_model": OLLAMA_MODEL, "error": error,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/summary")
async def summary(request: Request):
    return await asyncio.to_thread(_atlas(request).summary)


@app.get("/api/sources")
async def sources():
    manifest = DATA_DIR / "MANIFEST.json"
    return {
        "historical": HISTORICAL.__dict__,
        "live": [s.info.__dict__ for s in LIVE_SOURCES],
        "manifest": json.loads(manifest.read_text()) if manifest.exists() else None,
        "basemap": (DATA_DIR / "tiles" / "basemap.pmtiles").exists(),
        "perimeters": (DATA_DIR / "tiles" / "perimeters.pmtiles").exists(),
    }


# -- map ------------------------------------------------------------------------

@app.get("/api/fires")
async def fires(request: Request, zoom: float = 3.0, bbox: str | None = None,
                year_min: int | None = None, year_max: int | None = None,
                cause_class: str | None = None, cause: str | None = None,
                state: str | None = None, min_acres: float | None = None,
                where: str | None = None):
    atlas = _atlas(request)
    f = _filters(year_min, year_max, cause_class, cause, state, min_acres, where)
    box = None
    if bbox:
        try:
            box = tuple(float(x) for x in bbox.split(","))
            assert len(box) == 4
        except (ValueError, AssertionError):
            raise HTTPException(400, "bbox must be west,south,east,north")
    try:
        return await asyncio.to_thread(atlas.fires, f, box, zoom)
    except QueryTimeout as e:
        raise HTTPException(504, str(e))


@app.get("/api/timeline")
async def timeline(request: Request, cause_class: str | None = None, cause: str | None = None,
                   state: str | None = None, min_acres: float | None = None, where: str | None = None):
    f = _filters(None, None, cause_class, cause, state, min_acres, where)
    return await asyncio.to_thread(_atlas(request).timeline, f)


@app.get("/api/fire/{fod_id}")
async def fire(request: Request, fod_id: int):
    row = await asyncio.to_thread(_atlas(request).fire, fod_id)
    if row is None:
        raise HTTPException(404, "no such fire")
    return row


# -- ask --------------------------------------------------------------------------

async def ollama_chat(http: httpx.AsyncClient, messages: list[dict], options: dict,
                      on_token=None) -> dict:
    """One native /api/chat call. Streams when `on_token` is given. Returns the
    final message text plus Ollama's own token counts, which go to the ledger."""
    want_json = options.pop("json", False)
    body = {"model": OLLAMA_MODEL, "messages": messages, "think": False,
            "stream": on_token is not None,
            "options": {"temperature": 0, "num_batch": NUM_BATCH, **options}}
    if want_json:
        body["format"] = "json"
    t0 = time.time()
    if on_token is None:
        r = await http.post(f"{OLLAMA_URL}/api/chat", json=body)
        r.raise_for_status()
        data = r.json()
        text = data.get("message", {}).get("content", "")
    else:
        parts, data = [], {}
        async with http.stream("POST", f"{OLLAMA_URL}/api/chat", json=body) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"Ollama returned {resp.status_code}: {(await resp.aread())[:300]!r}")
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                piece = chunk.get("message", {}).get("content")
                if piece:
                    parts.append(piece)
                    await on_token(piece)
                if chunk.get("done"):
                    data = chunk
        text = "".join(parts)
    LEDGER.record(data, fallback_text=text, wall_s=time.time() - t0)
    return {"text": text, "raw": data}


async def chat_with_retry(chat, messages, options, on_token=None):
    """One retry on a server-side failure. Measured on the GB10: the first
    calls after Ollama has to (re)load the 22 GB model can come back 500 while
    it loads, then succeed seconds later. Retrying a streamed call is only safe
    before any token has gone out, and only the plan call is retried."""
    try:
        return await chat(messages, dict(options), on_token)
    except (httpx.HTTPStatusError, httpx.TransportError, RuntimeError) as e:
        status = getattr(getattr(e, "response", None), "status_code", 500)
        if on_token is not None or status < 500:
            raise
        logger.warning("model call failed (%s); retrying once", e)
        await asyncio.sleep(3)
        return await chat(messages, dict(options), on_token)


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def answer(atlas: Atlas, question: str, chat) -> AsyncIterator[str]:
    """The /api/ask pipeline as an SSE generator. `chat(messages, options,
    on_token=None)` is the model; injected so tests can fake it."""
    yield _sse("status", {"stage": "plan", "text": f"Writing SQL with {MODEL_LABEL}…"})
    messages = analyst.plan_messages(question, atlas.causes)
    plan = sql = map_where = None
    cols = rows = None
    ms = 0.0
    last_error = ""
    for attempt in range(2):  # one repair round
        try:
            reply = await chat_with_retry(chat, messages, {"json": True, "num_predict": 600})
        except Exception as e:  # noqa: BLE001 -- model unreachable: say so, never hang the UI
            logger.error("plan call failed: %s", e)
            yield _sse("error", {"text": f"The model did not answer ({OLLAMA_MODEL}): {e}"})
            return
        try:
            plan = analyst.parse_plan(reply["text"])
            sql = guard_select(plan["sql"])
            map_where = guard_where(plan["map_where"]) if plan["map_where"] else ""
            cols, rows, ms = await asyncio.to_thread(atlas.run, sql)
            break
        except Exception as e:  # noqa: BLE001 -- parse, guard, timeout, DuckDB: all repairable
            last_error = str(e).splitlines()[0][:300]
            logger.info("ask attempt %d failed: %s", attempt + 1, last_error)
            messages = messages + [{"role": "assistant", "content": reply["text"]},
                                   {"role": "user", "content": analyst.REPAIR_PROMPT.format(error=last_error)}]
            if attempt == 0:
                yield _sse("status", {"stage": "repair", "text": f"Fixing the query: {last_error}"})
    if rows is None:
        yield _sse("error", {"text": f"Could not answer that one: {last_error}"})
        return

    data_rows = analyst.jsonable_rows(rows)
    yield _sse("result", {"title": plan["title"], "sql": sql, "map_where": map_where,
                          "columns": cols, "rows": data_rows, "ms": round(ms, 1)})
    yield _sse("status", {"stage": "summary", "text": "Writing the briefing…"})

    queue: asyncio.Queue = asyncio.Queue()

    async def on_token(piece):
        await queue.put(piece)

    async def run_summary():
        try:
            await chat(analyst.summary_messages(question, sql, cols, data_rows), {"num_predict": 400},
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


@app.post("/api/ask")
async def ask(request: Request):
    body = await request.json()
    question = str(body.get("question", "")).strip()[:500]
    if not question:
        raise HTTPException(400, "question is required")
    atlas = _atlas(request)
    http = request.app.state.http

    async def chat(messages, options, on_token=None):
        return await ollama_chat(http, messages, dict(options), on_token)

    return StreamingResponse(answer(atlas, question, chat), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.exception_handler(SQLRejected)
async def _rejected(_req, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
