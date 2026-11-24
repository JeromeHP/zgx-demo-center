#!/usr/bin/env python3
"""Measure each demo's Ollama model footprint, for the launcher's memory numbers.

The launcher states each demo's memory twice -- the card text ("~22GB · Ollama")
and MEM_GB in zgx-demo-launcher.html -- and both used to be typed by hand. This
loads every demo's model the way the demo does (its own registered context, or
Ollama's default for demos that deliberately send no num_ctx), reads the
resident size from /api/ps, and unloads it again.

Run with nothing else loaded (it refuses otherwise, so it never evicts a model
a live demo is using):

    $HOME/miniforge3/envs/zgx/bin/python scripts/measure_model_memory.py

Then set MEM_GB[id] and the card's "~NGB" to the model GB rounded up, plus the
demo's own weights on disk (PII's GLiNER2, Vision's TRT engine). The test in
tests/test_demo_ids_and_tags.py keeps the card and MEM_GB equal.
Not measured: medical (vLLM in its own container, needs the robot).
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install_plans  # noqa: E402

OLLAMA = "http://127.0.0.1:11434"
# Pharmacy's model is named in its compose file (OLLAMA_MODEL), not in a
# readiness_check, because its readiness is the container's own /api/health.
OVERRIDES = {"pharmacy": "medical-mixtral"}


def _call(path: str, body: dict | None = None, timeout: float = 900) -> dict:
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def demo_models() -> dict[str, str]:
    out = {}
    for demo_id, plan in install_plans.INSTALL_PLANS.items():
        model = OVERRIDES.get(demo_id) or (plan.get("readiness_check") or {}).get("ollama_model")
        if model:
            out[demo_id] = model
    return out


def measure(model: str) -> tuple[float, float]:
    """Load `model`, return (resident GB, load seconds), then unload it."""
    # Wall clock: Ollama leaves load_duration empty for a load-only request.
    t0 = time.monotonic()
    _call("/api/generate", {"model": model, "prompt": "", "keep_alive": "5m"})
    secs = time.monotonic() - t0
    loaded = [m for m in _call("/api/ps").get("models", []) if m["name"].split(":")[0] == model.split(":")[0]]
    size = loaded[0]["size"] / 1e9 if loaded else float("nan")
    _call("/api/generate", {"model": model, "prompt": "", "keep_alive": 0})
    return size, secs


def main() -> int:
    resident = _call("/api/ps").get("models", [])
    if resident:
        names = ", ".join(m["name"] for m in resident)
        print(f"Refusing: Ollama already has loaded models ({names}). Stop the demos first.")
        return 1
    cache: dict[str, tuple[float, float]] = {}
    print(f"{'demo':<10} {'model':<22} {'resident GB':>11} {'load s':>7}")
    for demo_id, model in demo_models().items():
        if model not in cache:
            cache[model] = measure(model)
        gb, secs = cache[model]
        print(f"{demo_id:<10} {model:<22} {gb:>11.1f} {secs:>7.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
