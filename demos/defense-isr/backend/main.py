"""
Multi-Domain ISR Analyst
FastAPI → host Ollama → qwen2.5vl:7b (or any vision model via OLLAMA_MODEL)

One image, four branch profiles (Navy, Air range, Army, Coast Guard). On Auto
the model first names the domain -- vessel, aircraft, ground vehicle, or none
of those -- and the server routes the image to that domain's profile; the
routing and its reason are part of the report. Replaces two demos: Maritime
(vLLM + Qwen3-VL on :8000) and NAWSCL aircraft classification (this backend's
ancestor).

Profiles are data: backend/profiles/*.json, loaded by backend/profiles.py.
Prompting and parsing: backend/analysis.py.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
try:  # registers AVIF decode support with Pillow; installed in the image
    import pillow_avif  # noqa: F401
except ImportError:  # pragma: no cover - host test env; AVIF uploads then 400
    pass
from PIL import Image, UnidentifiedImageError

from backend import analysis
from backend import ollama_client
from backend.profiles import DOMAIN_DEFAULT, ORDER, load_all, public

APP_DIR = Path(__file__).resolve().parents[1]
FRONTEND = APP_DIR / "frontend"
SAMPLES = APP_DIR / "sample-images"
MAX_UPLOAD = 20 * 1024 * 1024
MAX_EDGE = 1024  # qwen2.5vl tiles large images into many tokens; 1024 px is plenty

PROFILES = load_all()

app = FastAPI(title="Multi-Domain ISR Analyst")
app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")
if SAMPLES.is_dir():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES)), name="samples")


def _load_samples() -> list[dict]:
    path = SAMPLES / "samples.json"
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["samples"]


def normalize_image(image_bytes: bytes) -> str:
    """Any format the browser allows (AVIF and HEIC included -- Ollama's own
    decoder rejects them) → RGB JPEG, long edge capped, base64."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Unrecognized image format — try a JPEG or PNG")
    if max(img.size) > MAX_EDGE:
        img.thumbnail((MAX_EDGE, MAX_EDGE), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/")
async def root():
    return FileResponse(str(FRONTEND / "index.html"))


@app.get("/api/metrics")
async def api_metrics():
    """Session token totals for the shared chrome (recorded in ollama_client)."""
    return ollama_client.LEDGER.snapshot()


@app.get("/api/health")
async def health():
    status = await ollama_client.health()
    return {
        "service": "isr-analyst",
        "status": "ok" if status["ollama_reachable"] else "degraded",
        "backend": "ollama",
        "profiles": ORDER,
        **status,
    }


@app.get("/api/profiles")
async def get_profiles():
    return {"order": ORDER, "domain_default": DOMAIN_DEFAULT,
            "profiles": [public(PROFILES[p]) for p in ORDER]}


@app.get("/api/samples")
async def get_samples():
    return {"samples": _load_samples()}


async def _call(prompt: str, image_b64: str, usage: dict) -> str:
    t0 = time.monotonic()
    result = await ollama_client.generate(prompt, image_b64=image_b64, options={"temperature": 0})
    usage["calls"] += 1
    usage["prompt_tokens"] += result.get("prompt_eval_count", 0) or 0
    usage["completion_tokens"] += result.get("eval_count", 0) or 0
    usage["latency_ms"] += int((time.monotonic() - t0) * 1000)
    usage["model"] = result.get("model") or ollama_client.OLLAMA_MODEL
    return result.get("response", "") or ""


@app.post("/api/analyze")
async def analyze(
    image: UploadFile | None = File(None),
    sample_id: str = Form(""),
    profile: str = Form("auto"),
    area: str = Form(""),
    custom_instructions: str = Form(""),
):
    # ── the image: an upload, or one of the bundled samples ──
    if image is not None and image.filename:
        data = await image.read()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(status_code=400, detail="Image too large (max 20 MB)")
        source = {"kind": "upload", "name": image.filename}
    elif sample_id:
        sample = next((s for s in _load_samples() if s["id"] == sample_id), None)
        if sample is None:
            raise HTTPException(status_code=404, detail=f"Unknown sample {sample_id!r}")
        data = (SAMPLES / sample["file"]).read_bytes()
        source = {"kind": "sample", "name": sample["title"], "id": sample_id}
    else:
        raise HTTPException(status_code=400, detail="Send an image or a sample_id")

    if profile != "auto" and profile not in PROFILES:
        raise HTTPException(status_code=400, detail=f"Unknown profile {profile!r}")

    image_b64 = normalize_image(data)
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0, "model": None}

    try:
        # ── 1. route ──
        if profile == "auto":
            raw_route = await _call(analysis.ROUTE_PROMPT, image_b64, usage)
            route = analysis.parse_route(raw_route)
            route.update(mode="auto", raw=raw_route)
            if route["domain"] in (None, "none"):
                return JSONResponse(_no_platform_report(route, source, usage))
            route["profile"] = DOMAIN_DEFAULT[route["domain"]]
        else:
            route = {"mode": "manual", "domain": PROFILES[profile]["domain"], "reason": "",
                     "parsed": True, "profile": profile, "raw": ""}

        prof = PROFILES[route["profile"]]
        # An area id from another profile (the UI's last pick before Auto
        # re-routed) falls back to this profile's first area.
        the_area = analysis.area_of(prof, area)

        # ── 2. report ──
        raw = await _call(analysis.build_prompt(prof, the_area, custom_instructions), image_b64, usage)
    except HTTPException:
        raise
    except Exception as e:  # Ollama down, model missing, timeout
        raise HTTPException(status_code=502, detail=f"Ollama inference error: {e}")

    parsed = analysis.strip_parroted(prof, analysis.parse_fields(raw, analysis.report_keys(prof)))
    threat = analysis.decide_threat(prof, parsed)
    return JSONResponse({
        "report_id": analysis.report_id(prof),
        "capture_time": datetime.now(timezone.utc).strftime("%d %b %Y %H%MZ").upper(),
        "banner": prof["banner"],
        "recognised": True,
        "source": source,
        "routing": route,
        "profile": {k: prof[k] for k in ("id", "short", "branch", "name", "domain", "threat_label")},
        "area": {"id": the_area["id"], "name": the_area["name"], "designation": the_area["designation"]},
        "platform": analysis.platform_name(prof, parsed),
        "category": threat["category"],
        "fields": [{"key": f["key"], "label": f["label"], "value": parsed.get(f["key"], "") or "—"}
                   for f in prof["fields"]],
        "threat": threat,
        "confidence": analysis.confidence(parsed),
        "recommendations": analysis.recommendations(prof, threat["level"], parsed, custom_instructions),
        "location": analysis.synthetic_location(prof, the_area),
        "raw": raw,
        "token_usage": _usage(usage),
    })


def _usage(u: dict) -> dict:
    return {"prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
            "total_tokens": u["prompt_tokens"] + u["completion_tokens"], "calls": u["calls"],
            "latency_ms": u["latency_ms"], "model": u["model"]}


def _no_platform_report(route: dict, source: dict, usage: dict) -> dict:
    """Auto found no vessel, aircraft or ground vehicle -- or could not read the
    model's answer. Say so rather than force a profile onto the image."""
    unreadable = route["domain"] is None
    return {
        "report_id": analysis.report_id(None),
        "capture_time": datetime.now(timezone.utc).strftime("%d %b %Y %H%MZ").upper(),
        "banner": "UNCLASSIFIED // FOR DEMONSTRATION PURPOSES ONLY",
        "recognised": False,
        "source": source,
        "routing": {**route, "profile": None},
        "profile": None,
        "message": ("The model's routing answer could not be read. Pick a profile to analyze "
                    "this image directly." if unreadable else
                    "No vessel, aircraft or ground vehicle recognised in this image, so no branch "
                    "report was written. Pick a profile to analyze it anyway."),
        "token_usage": _usage(usage),
    }
