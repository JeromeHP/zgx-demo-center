"""
Client for host Ollama's native /api/chat.

Native rather than the OpenAI-compatible /v1 route Grant Machine uses, because
this demo needs three things /v1 drops on Ollama: `think` on/off per call
(Ollama ignores it on /v1, see grant-machine/app/llm_client.py:228-238), a JSON
Schema in `format` for the detector-style calls, and `keep_alive`.

num_ctx is deliberately NOT sent. Ollama on this box loads qwen3.6:35b with a
262,144-token context by default (checked with /api/ps), and Grant Machine
calls the same model without one; a per-request num_ctx that differs from the
resident runner's makes Ollama reload the 22 GB model every time the two demos
alternate.

Every call is recorded in the shared TokenLedger at this one choke point, so
no call site can forget to meter itself.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.6:35b")
KEEP_ALIVE = "30m"       # a sales pause outlasts Ollama's 5 min default; the reload reads as "stuck"
TIMEOUT = httpx.Timeout(300.0, connect=10.0)
RETRY_DELAYS = (2.0, 5.0)
# httpx's read timeout restarts with every streamed chunk, so a generation
# that never stops never times out. This is the wall-clock bound per call.
CALL_DEADLINE_S = float(os.getenv("PII_LLM_DEADLINE_S", "180"))

Callback = Callable[[str], Any] | None


class LLMError(RuntimeError):
    pass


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
    ttft: float | None = None

    def json(self) -> Any:
        """Parse `content` as JSON. `format` constrains the shape at decode
        time, but a truncated generation can still be invalid -- raise, never
        return an empty result that would read as 'nothing found'."""
        try:
            return json.loads(self.content)
        except json.JSONDecodeError as e:
            raise LLMError(f"model returned invalid JSON ({e}): {self.content[:200]!r}") from e


async def _call(cb: Callback, text: str):
    if cb is None:
        return
    r = cb(text)
    if inspect.isawaitable(r):
        await r


class OllamaChat:
    def __init__(self, host: str = OLLAMA_HOST, model: str = OLLAMA_MODEL, ledger=None):
        self.host = host.rstrip("/")
        self.model = model
        self.ledger = ledger

    async def __call__(self, messages: list[dict], *, tools: list[dict] | None = None,
                       format: dict | None = None, think: bool = False, stream: bool = False,
                       on_thinking: Callback = None, on_content: Callback = None,
                       options: dict | None = None) -> ChatResult:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "stream": stream,
                                   "think": think, "keep_alive": KEEP_ALIVE}
        if tools:
            payload["tools"] = tools
        if format is not None:
            payload["format"] = format
        if options:
            payload["options"] = options

        last_err: Exception | None = None
        for attempt in range(len(RETRY_DELAYS) + 1):
            started = False
            t0 = time.monotonic()
            res = ChatResult()
            try:
                async with asyncio.timeout(CALL_DEADLINE_S), httpx.AsyncClient(timeout=TIMEOUT) as client:
                    if not stream:
                        r = await client.post(f"{self.host}/api/chat", json=payload)
                        r.raise_for_status()
                        done = r.json()
                        msg = done.get("message") or {}
                        res.content, res.thinking = msg.get("content") or "", msg.get("thinking") or ""
                        res.tool_calls = _tool_calls(msg)
                    else:
                        async with client.stream("POST", f"{self.host}/api/chat", json=payload) as r:
                            if r.status_code >= 400:
                                body = (await r.aread()).decode(errors="replace")[:300]
                                raise httpx.HTTPStatusError(f"{r.status_code}: {body}", request=r.request, response=r)
                            done: dict = {}
                            async for line in r.aiter_lines():
                                if not line.strip():
                                    continue
                                chunk = json.loads(line)
                                if chunk.get("error"):
                                    raise LLMError(chunk["error"])
                                msg = chunk.get("message") or {}
                                if msg.get("thinking"):
                                    started = True
                                    res.ttft = res.ttft or time.monotonic() - t0
                                    res.thinking += msg["thinking"]
                                    await _call(on_thinking, msg["thinking"])
                                if msg.get("content"):
                                    started = True
                                    res.ttft = res.ttft or time.monotonic() - t0
                                    res.content += msg["content"]
                                    await _call(on_content, msg["content"])
                                if msg.get("tool_calls"):
                                    started = True
                                    res.tool_calls.extend(_tool_calls(msg))
                                if chunk.get("done"):
                                    done = chunk
                res.elapsed = time.monotonic() - t0
                res.usage = {k: done.get(k) for k in ("prompt_eval_count", "eval_count", "eval_duration",
                                                      "prompt_eval_duration", "load_duration", "done_reason")}
                if self.ledger is not None:
                    self.ledger.record(done, fallback_text=res.content + res.thinking, wall_s=res.elapsed)
                return res
            except TimeoutError as e:
                raise LLMError(f"model call exceeded {CALL_DEADLINE_S:.0f}s") from e
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:
                last_err = e
            except httpx.HTTPStatusError as e:
                if e.response is not None and e.response.status_code < 500:
                    raise LLMError(f"Ollama rejected the request: {e}") from e
                last_err = e
            if started or attempt == len(RETRY_DELAYS):
                break
            await asyncio.sleep(RETRY_DELAYS[attempt])
        raise LLMError(f"Ollama unavailable at {self.host}: {type(last_err).__name__}: {last_err}")

    async def warm(self) -> None:
        """Load the model before the first click (cold: ~10 s; warm: instant)."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=5.0)) as client:
                await client.post(f"{self.host}/api/generate",
                                  json={"model": self.model, "prompt": "ok", "stream": False, "think": False,
                                        "keep_alive": KEEP_ALIVE, "options": {"num_predict": 1}})
        except Exception:
            pass   # best effort: the first real call pays the load instead

    async def health(self) -> dict:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                tags = (await client.get(f"{self.host}/api/tags")).json().get("models", [])
                ps = (await client.get(f"{self.host}/api/ps")).json().get("models", [])
        except Exception as e:
            return {"ollama_reachable": False, "model": self.model, "error": str(e)}
        mine = next((m for m in tags if m.get("name") == self.model or m.get("model") == self.model), None)
        resident = next((m for m in ps if m.get("name") == self.model or m.get("model") == self.model), None)
        return {"ollama_reachable": True, "model": self.model, "model_present": mine is not None,
                "model_digest": (mine or {}).get("digest", "")[:12], "model_resident": resident is not None,
                "context_length": (resident or {}).get("context_length")}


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
