"""Stopping a demo must leave none of its Ollama models resident.

The pharmacy demo pinned medical-mixtral and nomic-embed-text with keep_alive
-1, and /stop never unloaded anything, so ~29 GB stayed in unified memory after
the demo was closed. /stop now unloads the stopped demo's models, except any a
still-running demo shares.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demo_install_server as server  # noqa: E402


def test_pharmacy_declares_the_models_it_loads():
    compose = (ROOT / "healthcare-pharmacy-containerized-docker" / "docker-compose.yml").read_text()
    model = re.search(r"OLLAMA_MODEL=(\S+)", compose).group(1)
    assert server.demo_ollama_models(server.INSTALL_PLANS["pharmacy"]) == [model, "nomic-embed-text"]


def test_stopping_pharmacy_releases_both_models():
    assert server.models_to_release("pharmacy", running=[]) == ["medical-mixtral", "nomic-embed-text"]


def test_a_model_another_running_demo_shares_is_kept():
    # pipeline and spectrum both use llama3.1:70b
    assert server.models_to_release("pipeline", running=["spectrum"]) == []
    assert server.models_to_release("pipeline", running=[]) == ["llama3.1:70b"]


def test_no_demo_pins_a_model_forever():
    pinned = []
    for path in ROOT.glob("*/**/*.py"):
        if "tests" in path.parts or "site-packages" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"""["']?keep_alive["']?\s*[:=]\s*-1\b|KEEP_ALIVE\s*=\s*-1\b""", text):
            pinned.append(str(path.relative_to(ROOT)))
    assert not pinned, f"keep_alive -1 pins a model after the demo stops: {pinned}"
