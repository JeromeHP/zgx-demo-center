"""Scripted OpenAI-compatible LLM server for offline tests."""
from __future__ import annotations

import json
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import Request

app = FastAPI()

SCRIPTS: dict[str, str] = {}


def set_script(trigger: str, response: str) -> None:
    SCRIPTS[trigger] = response


def _pick(messages):
    last = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last = m.get("content", "")
            break
    for trigger, response in SCRIPTS.items():
        if trigger in last:
            return response
    return "default summary sentence."


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    text = _pick(messages)
    if body.get("stream"):

        async def gen():
            payload = json.dumps(
                {"choices": [{"delta": {"content": text}}]}
            )
            yield f"data: {payload}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")
    return JSONResponse(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
    )
