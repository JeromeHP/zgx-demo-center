"""The AMD variant of ai-vision, and the readiness checks every profile shares.

Maritime's AMD overlay was tested here too, until that demo was folded into
the Multi-Domain ISR Analyst, a thin Ollama client that needs no AMD variant.

Every assertion here corresponds to a bug that reached a real AMD box and was
found by running the thing, not by reading it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demo_install_server as server  # noqa: E402
import install_plans  # noqa: E402
import zgx_hardware  # noqa: E402

@pytest.fixture
def amd(monkeypatch):
    monkeypatch.setattr(zgx_hardware, "detect", lambda: {"profile": "amd-rocm"})


# ── ai-vision ───────────────────────────────────────────────────────────────

def test_amd_vision_readiness_does_not_require_the_trt_engine(amd):
    """install.py Phase 4b deliberately never builds the .trt engine on ROCm, so
    requiring it pinned the card at 'Needs Setup' no matter how many times it
    was installed -- which is precisely what happened."""
    plan = server.resolve_plan(install_plans.INSTALL_PLANS["vision"])
    files = plan["readiness_check"]["files"]
    assert not any(f.endswith(".trt") for f in files), files
    assert any(f.endswith(".onnx") for f in files), "AMD vision runs the ONNX; readiness must check for it"


def test_status_endpoint_resolves_profile_overrides():
    """/status did not call resolve_plan, so readiness stayed vendor-blind even
    once the override existed."""
    src = (ROOT / "demo_install_server.py").read_text(encoding="utf-8")
    status_body = src.split('@app.get("/status/{demo_id}")')[1][:700]
    assert "resolve_plan(plan)" in status_body


def test_amd_vision_install_cannot_skip_opencv(amd):
    """Written as `A && B || C`, a failure of A (opencv+numpy) still ran C,
    leaving onnxruntime installed but no cv2 -- and vision_demo.py dying on
    `import cv2` with the pip error long scrolled away."""
    steps = server.resolve_plan(install_plans.INSTALL_PLANS["vision"])["steps"]
    combined = [s for s in steps if "opencv" in s["cmd"] and "onnxruntime" in s["cmd"]]
    assert not combined, "opencv and onnxruntime must install in separate steps"
    assert any("opencv" in s["cmd"] for s in steps)
    assert any("onnxruntime" in s["cmd"] for s in steps)


# ── readiness ───────────────────────────────────────────────────────────────

def test_an_empty_ollama_model_means_no_requirement():
    """check_ollama_model("") returns True for any loaded model via
    startswith(""), and False when Ollama is merely down -- so a demo that
    needs no Ollama would report Needs Setup if an unrelated service stopped."""
    import asyncio

    import zgx_demo_lib
    res = asyncio.run(zgx_demo_lib.check_files_and_model(["/etc/hostname"], "", None))
    assert res["model_ok"] is True
    assert not any(k.startswith("ollama_") for k in res["checks"]), \
        "an empty model name still produced an Ollama check"


# ── status flapping ─────────────────────────────────────────────────────────

def test_an_unreachable_ollama_does_not_uninstall_a_demo():
    """Cards flashed "Needs Setup" and reverted a second later.

    check_ollama_model returned False for three different situations -- model
    absent, Ollama slow past a 2s timeout, Ollama down -- and /status computes
    installed as files_ok AND model_ok. So one slow /api/tags, which is routine
    while Ollama cold-loads a 42GB model or is saturated mid-inference, flipped
    a working demo's card to uninstalled until the next poll flipped it back.
    """
    import asyncio

    import httpx

    import zgx_demo_lib

    async def scenario():
        # A real answer first, so the cache holds something definitive.
        await zgx_demo_lib.check_files_and_model(["/etc/hostname"], "qwen2.5vl:7b", None)

        class Stalled:
            def __init__(self, *a, **k): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, *a, **k): raise httpx.ConnectTimeout("busy")

        real = httpx.AsyncClient
        httpx.AsyncClient = Stalled
        try:
            cached = await zgx_demo_lib.check_files_and_model(["/etc/hostname"], "qwen2.5vl:7b", None)
            cold = await zgx_demo_lib.check_files_and_model(["/etc/hostname"], "never-seen:1b", None)
        finally:
            httpx.AsyncClient = real
        return cached, cold

    cached, cold = asyncio.run(scenario())
    assert cached["installed"] is True, "a stalled Ollama uninstalled a demo we had already verified"
    assert cold["installed"] is True, "no evidence either way must not mean 'not installed'"
    assert cold["model_state"] == "unknown"


def test_a_genuinely_absent_model_is_still_reported():
    """The fix must not blind the check -- absent is still absent."""
    import asyncio

    import zgx_demo_lib
    res = asyncio.run(zgx_demo_lib.check_files_and_model(
        ["/etc/hostname"], "definitely-not-a-real-model:999b", None))
    assert res["model_state"] == "absent"
    assert res["installed"] is False


def test_the_launcher_does_not_repaint_on_an_unknown_check():
    launcher = (ROOT / "zgx-demo-launcher.html").read_text(encoding="utf-8")
    assert "model_state === 'unknown'" in launcher, \
        "the launcher still repaints cards on an inconclusive status check"
