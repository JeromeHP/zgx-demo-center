"""Host Ollama, native /api/chat.

Two clients over one model:
  - `ollama_chat` / `chat_with_retry`: the research path, ported from
    wildfire-atlas/backend/main.py (plan + streamed summary).
  - `OllamaChat`: the agents' client, ported from
    pii-demo-containerized-docker/backend/llm.py -- tools, a JSON Schema in
    `format`, thinking on/off per call, streamed thinking, parsed tool calls,
    a wall-clock deadline, and retries only before anything has streamed.

Settings that are not tuning knobs:
  - num_ctx is NOT sent. The resident qwen3.6:35b runner is shared with PII
    and Grant Machine (262,144-token context by default); a per-request
    num_ctx that differs makes Ollama reload the 22 GB model.
  - num_batch is NOT sent by default, for the same reason. Measured on this
    box (Ollama 0.34.0, 2026-11-13): alternating num_batch 256 and the
    default reloaded the model on every switch (load_duration 9-10 s), while
    a 1,889-token prompt on a fresh default-batch runner ran clean. The
    1024+-token crash that made wildfire send 256 was on Ollama 0.40.3
    (KNOWN-ISSUES.md); OLLAMA_NUM_BATCH=256 brings the workaround back.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from backend.zgx_metrics import TokenLedger

logger = logging.getLogger("louisville-311.llm")

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.6:35b")
MODEL_LABEL = os.environ.get("MODEL_LABEL", "Qwen3.6 35B")
INFERENCE_TIMEOUT = float(os.environ.get("INFERENCE_TIMEOUT", "180"))
NUM_BATCH = int(os.environ["OLLAMA_NUM_BATCH"]) if os.environ.get("OLLAMA_NUM_BATCH") else None
KEEP_ALIVE = "30m"  # a booth pause outlasts Ollama's 5 min default; the reload reads as "stuck"
# httpx's read timeout restarts with every streamed chunk, so a generation that
# never stops never times out. This is the wall-clock bound per agent call.
CALL_DEADLINE_S = float(os.environ.get("AGENT_LLM_DEADLINE_S", "180"))
RETRY_DELAYS = (2.0, 5.0)

LEDGER = TokenLedger()


def _options(options: dict | None) -> dict:
    out = dict(options or {})
    if NUM_BATCH:
        out.setdefault("num_batch", NUM_BATCH)
    return out


# -- research path (wildfire port) ---------------------------------------------------

async def ollama_chat(http: httpx.AsyncClient, messages: list[dict], options: dict,
                      on_token=None) -> dict:
    """One native /api/chat call. Streams when `on_token` is given. Returns the
    final message text plus Ollama's own token counts, which go to the ledger."""
    want_json = options.pop("json", False)
    body = {"model": OLLAMA_MODEL, "messages": messages, "think": False,
            "stream": on_token is not None, "keep_alive": KEEP_ALIVE,
            "options": _options({"temperature": 0, **options})}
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


async def probe_model(timeout_s: float = 45.0) -> tuple[bool, str]:
    """Can the model answer right now? (ok, reason). The booth asks this before each cycle
    in `auto`: the tag must be pulled AND a one-token chat must come back -- a pulled model
    whose runner cannot load is as unusable as a stopped Ollama. Outside the lane (it is
    one token), and not on the token meters. No num_ctx: it would reload the shared model."""
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0)) as http:
            ok, err = await model_registered(http)
            if not ok:
                return False, err or "model not available"
            r = await http.post(f"{OLLAMA_URL}/api/chat", json={
                "model": OLLAMA_MODEL, "messages": [{"role": "user", "content": "Reply OK."}], "stream": False,
                "think": False, "keep_alive": KEEP_ALIVE, "options": _options({"num_predict": 1})})
            if r.status_code >= 400:
                return False, f"Ollama returned {r.status_code}"
            return True, "ok"
    except Exception as e:  # noqa: BLE001 -- any failure means "not now"
        return False, f"{type(e).__name__}: {e}"[:200]


# -- agent path (PII port) -------------------------------------------------------------

Callback = Callable[[str], Any] | None


class LLMError(RuntimeError):
    pass


class ModelOutputError(LLMError):
    """The model answered, but Ollama could not parse what it produced (e.g.
    "XML syntax error" in a tool call). A bad turn, not an outage: an agent
    loop retries with a nudge instead of giving up."""


@dataclass
class ToolCall:
    name: str
    arguments: dict
    raw: dict = field(default_factory=dict)


@dataclass
class ChatResult:
    content: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    elapsed: float = 0.0

    def json(self) -> Any:
        """Parse `content` as JSON. `format` constrains the shape at decode
        time, but a truncated generation can still be invalid -- raise, never
        return an empty result that would read as 'nothing found'."""
        try:
            return json.loads(self.content)
        except json.JSONDecodeError as e:
            raise LLMError(f"model returned invalid JSON ({e}): {self.content[:200]!r}") from e


async def _cb(cb: Callback, text: str):
    if cb is None:
        return
    r = cb(text)
    if inspect.isawaitable(r):
        await r


class OllamaChat:
    """The agents' model client. `__call__` is what agent code and the tests'
    FakeChat share: (messages, *, tools, format, think, stream, on_thinking,
    on_content, options) -> ChatResult."""

    def __init__(self, host: str = OLLAMA_URL, model: str = OLLAMA_MODEL, ledger: TokenLedger | None = LEDGER,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.host = host.rstrip("/")
        self.model = model
        self.ledger = ledger
        self.transport = transport  # tests inject httpx.MockTransport

    async def __call__(self, messages: list[dict], *, tools: list[dict] | None = None,
                       format: dict | None = None, think: bool = False, stream: bool = False,
                       on_thinking: Callback = None, on_content: Callback = None,
                       options: dict | None = None) -> ChatResult:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "stream": stream,
                                   "think": think, "keep_alive": KEEP_ALIVE, "options": _options(options)}
        if tools:
            payload["tools"] = tools
        if format is not None:
            payload["format"] = format

        last_err: Exception | None = None
        for attempt in range(len(RETRY_DELAYS) + 1):
            started = False
            t0 = time.monotonic()
            res = ChatResult()
            try:
                async with asyncio.timeout(CALL_DEADLINE_S), \
                        httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0), transport=self.transport) as client:
                    if not stream:
                        r = await client.post(f"{self.host}/api/chat", json=payload)
                        r.raise_for_status()
                        done = r.json()
                        msg = done.get("message") or {}
                        res.content, res.thinking = msg.get("content") or "", msg.get("thinking") or ""
                        res.tool_calls = _tool_calls(msg)
                    else:
                        done = {}
                        async with client.stream("POST", f"{self.host}/api/chat", json=payload) as r:
                            if r.status_code >= 400:
                                body = (await r.aread()).decode(errors="replace")[:300]
                                raise httpx.HTTPStatusError(f"{r.status_code}: {body}", request=r.request, response=r)
                            async for line in r.aiter_lines():
                                if not line.strip():
                                    continue
                                chunk = json.loads(line)
                                if chunk.get("error"):
                                    raise ModelOutputError(chunk["error"])
                                msg = chunk.get("message") or {}
                                if msg.get("thinking"):
                                    started = True
                                    res.thinking += msg["thinking"]
                                    await _cb(on_thinking, msg["thinking"])
                                if msg.get("content"):
                                    started = True
                                    res.content += msg["content"]
                                    await _cb(on_content, msg["content"])
                                if msg.get("tool_calls"):
                                    started = True
                                    res.tool_calls.extend(_tool_calls(msg))
                                if chunk.get("done"):
                                    done = chunk
                res.elapsed = time.monotonic() - t0
                res.usage = {k: done.get(k) for k in ("prompt_eval_count", "eval_count", "load_duration", "done_reason")}
                if self.ledger is not None:
                    self.ledger.record(done, fallback_text=res.content + res.thinking, wall_s=res.elapsed)
                return res
            except ModelOutputError:
                raise
            except TimeoutError as e:
                raise LLMError(f"model call exceeded {CALL_DEADLINE_S:.0f}s") from e
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:
                last_err = e
            except httpx.HTTPStatusError as e:
                if e.response is not None and e.response.status_code < 500:
                    raise LLMError(f"Ollama rejected the request: {e}") from e
                body = str(e)
                if "syntax error" in body or "parse" in body.lower():
                    raise ModelOutputError(body[:300]) from e
                last_err = e
            if started or attempt == len(RETRY_DELAYS):
                break
            await asyncio.sleep(RETRY_DELAYS[attempt])
        raise LLMError(f"Ollama unavailable at {self.host}: {type(last_err).__name__}: {last_err}")


def _tool_calls(msg: dict) -> list[ToolCall]:
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"__unparsed__": args}
        out.append(ToolCall(fn.get("name", ""), args if isinstance(args, dict) else {}, tc))
    return out


ChatFn = Callable[..., Awaitable[ChatResult]]
