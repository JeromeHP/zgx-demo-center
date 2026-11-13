"""Host Ollama, native /api/chat. Ported from wildfire-atlas/backend/main.py.

Two settings here are not tuning knobs:
  - num_batch 256 on every call. On this box (GB10) qwen3.6:35b at the default
    512 dies with "CUDA error: an illegal memory access" on any prompt of
    1024+ tokens from a cold runner (KNOWN-ISSUES.md; measured by the
    wildfire demo on 2026-11-04). The research planner prompt is ~1.5k tokens.
  - num_ctx is NOT sent. The resident qwen3.6:35b runner is shared with PII
    and Grant Machine (262,144-token context by default); a per-request
    num_ctx that differs makes Ollama reload the 22 GB model.

`think: false`: with thinking on, a one-line SQL answer costs tens of seconds
of hidden reasoning. Phase 2's planner turns it on for its own calls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time

import httpx

from backend.zgx_metrics import TokenLedger

logger = logging.getLogger("louisville-311.llm")

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.6:35b")
MODEL_LABEL = os.environ.get("MODEL_LABEL", "Qwen3.6 35B")
INFERENCE_TIMEOUT = float(os.environ.get("INFERENCE_TIMEOUT", "180"))
NUM_BATCH = int(os.environ.get("OLLAMA_NUM_BATCH", "256"))

LEDGER = TokenLedger()


async def ollama_chat(http: httpx.AsyncClient, messages: list[dict], options: dict,
                      on_token=None) -> dict:
    """One native /api/chat call. Streams when `on_token` is given. Returns the
    final message text plus Ollama's own token counts, which go to the ledger."""
    want_json = options.pop("json", False)
    body = {"model": OLLAMA_MODEL, "messages": messages, "think": False,
            "stream": on_token is not None, "keep_alive": "30m",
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
    before any token has gone out, so only non-streamed calls are retried."""
    try:
        return await chat(messages, dict(options), on_token)
    except (httpx.HTTPStatusError, httpx.TransportError, RuntimeError) as e:
        status = getattr(getattr(e, "response", None), "status_code", 500)
        if on_token is not None or status < 500:
            raise
        logger.warning("model call failed (%s); retrying once", e)
        await asyncio.sleep(3)
        return await chat(messages, dict(options), on_token)


async def model_registered(http: httpx.AsyncClient) -> tuple[bool, str | None]:
    """Is OLLAMA_MODEL pulled on the host? (ok, error)."""
    try:
        r = await http.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
        names = {m.get("name") for m in r.json().get("models", [])}
        if OLLAMA_MODEL in names or f"{OLLAMA_MODEL}:latest" in names:
            return True, None
        return False, f"{OLLAMA_MODEL} is not pulled in Ollama (see install_plans.py)"
    except Exception as e:  # noqa: BLE001
        return False, f"Ollama unreachable: {e}"
