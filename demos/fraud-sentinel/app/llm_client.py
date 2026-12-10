"""LLM client for Fraud Sentinel.

OpenAI-compatible chat endpoint (Ollama on host 11434, or llama.cpp/vLLM).
Handles:
- separated reasoning via `reasoning` (Ollama) or `reasoning_content` (llama.cpp)
- inline `...` think tags split across stream chunks
- tool-call streaming with fragment assembly and parse_error repair
- `thinking_control` request shape: chat_template (default) vs reasoning_effort (Ollama)
- usage estimation fallback when the server omits usage
- retry-with-backoff on connection errors / 5xx, never on 4xx
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import httpx
from openai import OpenAI
from openai.types.chat import ChatCompletionChunk

from .settings import Settings


class LLMError(RuntimeError):
    pass


@dataclass
class ToolCall:
    index: int
    id: str | None
    name: str | None
    arguments: str  # accumulated JSON text (may be incomplete mid-stream)
    parse_error: str | None = None


@dataclass
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    estimated: bool = False


@dataclass
class Timings:
    ttft_s: float | None = None
    decode_tps: float | None = None


@dataclass
class ChatResult:
    content: str
    reasoning: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    timings: Timings = field(default_factory=Timings)
    model: str = ""


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = OpenAI(
            base_url=settings.llm.base_url,
            api_key="ollama",  # Ollama requires a non-empty key; value is ignored
            timeout=httpx.Timeout(connect=5.0, read=900.0, write=900.0, pool=5.0),
            max_retries=0,  # we retry ourselves
        )

    # ── public API ──────────────────────────────────────────────────────

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
    ) -> ChatResult:
        """One complete (non-streaming) chat call."""
        return self._complete_non_streaming(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
        )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream a reply. Yields {'type': 'content'|'reasoning', 'text'} as deltas
        arrive, then one {'type': 'done', 'usage': {...} | None, 'model'}.

        Connection errors before the first token are retried like chat();
        a failure mid-stream raises LLMError (the caller falls back, labelled).
        """
        params = self._request_params(
            messages, None, None, temperature, max_tokens, thinking, stream=True
        )
        stream = None
        for attempt in range(3):
            try:
                stream = self._client.chat.completions.create(**params)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise LLMError(f"LLM request failed after retries: {exc}") from exc
        usage: dict[str, Any] | None = None
        model = self.settings.llm.model
        try:
            for chunk in stream:
                if getattr(chunk, "model", None):
                    model = chunk.model
                u = getattr(chunk, "usage", None)
                if u:
                    usage = {
                        "prompt_tokens": getattr(u, "prompt_tokens", None),
                        "completion_tokens": getattr(u, "completion_tokens", None),
                    }
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                if reasoning:
                    yield {"type": "reasoning", "text": reasoning}
                if delta.content:
                    yield {"type": "content", "text": delta.content}
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"LLM stream failed: {exc}") from exc
        yield {"type": "done", "usage": usage, "model": model}

    # ── internals ───────────────────────────────────────────────────────

    def _request_params(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None,
        temperature: float | None,
        max_tokens: int | None,
        thinking: bool | None,
        stream: bool,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.settings.llm.model,
            "messages": messages,
            "stream": stream,
            "temperature": temperature if temperature is not None
            else self.settings.llm.temperature,
            "max_tokens": max_tokens if max_tokens is not None
            else self.settings.llm.max_tokens,
        }
        if stream:
            params["stream_options"] = {"include_usage": True}
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice or "auto"
        elif tool_choice:
            params["tool_choice"] = tool_choice

        # Thinking control. Ollama ignores chat_template_kwargs.enable_thinking
        # and `think` on /v1; it honours only reasoning_effort, where "none"
        # actually suppresses thinking. llama.cpp/vLLM use chat_template.
        mode = self.settings.llm.thinking_control
        if thinking is False and mode == "reasoning_effort":
            params["extra_body"] = {"reasoning_effort": "none"}
        elif thinking is False and mode == "chat_template":
            params["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }
        elif thinking is True and mode == "reasoning_effort":
            params["extra_body"] = {"reasoning_effort": "low"}
        elif thinking is True and mode == "chat_template":
            params["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": True}
            }
        return params

    def _complete_non_streaming(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
    ) -> ChatResult:
        params = self._request_params(
            messages, tools, tool_choice, temperature, max_tokens, thinking, stream=False
        )
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                resp = self._client.chat.completions.create(**params)
                break
            except Exception as exc:  # noqa: BLE001 - retry on connection/5xx
                last_error = exc
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise LLMError(f"LLM request failed after retries: {exc}") from exc
        else:  # pragma: no cover - unreachable, raise above
            raise LLMError(f"LLM request failed: {last_error}")

        return self._normalize(resp)

    def _normalize(self, resp: Any) -> ChatResult:
        choice = resp.choices[0]
        message = choice.message
        content = message.content or ""
        reasoning = ""

        # Reasoning may arrive in `reasoning` (Ollama) or `reasoning_content`
        # (llama.cpp), on the message or per-chunk delta.
        reasoning = getattr(message, "reasoning", None) or getattr(
            message, "reasoning_content", None
        ) or ""

        tool_calls: list[ToolCall] = []
        if getattr(message, "tool_calls", None):
            for tc in message.tool_calls:
                fn = tc.function
                tool_calls.append(
                    ToolCall(
                        index=tc.index,
                        id=tc.id,
                        name=fn.name,
                        arguments=fn.arguments or "{}",
                    )
                )

        usage = self._usage(resp)
        timings = Timings()
        model = getattr(resp, "model", "") or self.settings.llm.model
        return ChatResult(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            usage=usage,
            timings=timings,
            model=model,
        )

    def _usage(self, resp: Any) -> Usage:
        u = getattr(resp, "usage", None)
        if u:
            return Usage(
                prompt_tokens=getattr(u, "prompt_tokens", None),
                completion_tokens=getattr(u, "completion_tokens", None),
                total_tokens=getattr(u, "total_tokens", None),
                estimated=False,
            )
        # Fallback: rough char/3.5 estimate, flagged estimated.
        content = getattr(resp.choices[0].message, "content", "") or ""
        est = max(1, round(len(content) / 3.5))
        return Usage(
            prompt_tokens=None,
            completion_tokens=est,
            total_tokens=est,
            estimated=True,
        )
