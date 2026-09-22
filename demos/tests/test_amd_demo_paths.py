"""The AMD variants of the two demos that needed real porting.

Every assertion here corresponds to a bug that reached a real AMD box and was
found by running the thing, not by reading it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import demo_install_server as server  # noqa: E402
import install_plans  # noqa: E402
import zgx_hardware  # noqa: E402

NAVY = ROOT / "Fed-Navy-containerized-docker"


@pytest.fixture
def amd(monkeypatch):
    monkeypatch.setattr(zgx_hardware, "detect", lambda: {"profile": "amd-rocm"})


# ── maritime ────────────────────────────────────────────────────────────────

class _ComposeLoader(yaml.SafeLoader):
    """SafeLoader that understands Compose's own tags.

    `!reset` is Compose syntax, not YAML, and plain safe_load raises on it. The
    tag is load-bearing here -- it is the only thing that actually removes the
    base file's nvidia device reservation -- so the test has to parse it rather
    than the file being rewritten to keep the test happy.
    """


_ComposeLoader.add_constructor(
    "!reset", lambda loader, node: loader.construct_sequence(node)
    if isinstance(node, yaml.SequenceNode) else None)


def _merged_navy():
    base = yaml.load((NAVY / "docker-compose.yml").read_text(encoding="utf-8"), Loader=_ComposeLoader)
    amd = yaml.load((NAVY / "docker-compose.amd.yml").read_text(encoding="utf-8"), Loader=_ComposeLoader)
    return base, amd


def test_amd_overlay_targets_the_base_service_name():
    """The overlay first declared `maritime-demo`; the base service is
    `navy-demo`. Compose would have silently created a SECOND service and gone
    on running the NVIDIA one."""
    base, amd = _merged_navy()
    assert set(amd["services"]) <= set(base["services"])


def test_amd_maritime_uses_host_networking():
    """It talks to host Ollama. The base file maps ports instead -- correct for
    the NVIDIA stack, where vLLM runs INSIDE the container and VLLM_BASE_URL
    resolves to the container's own localhost. Keeping that while repointing
    the URL at host Ollama gives you the container's localhost, where nothing
    listens: the entrypoint hangs in its reachability probe and every request
    afterwards fails. Reproduced exactly that before fixing it.
    """
    _, amd = _merged_navy()
    svc = amd["services"]["navy-demo"]
    assert svc.get("network_mode") == "host", \
        "the AMD stack must share the host network to reach Ollama on 11434"


def test_amd_maritime_clears_the_nvidia_device_reservation():
    """Compose MERGES lists rather than replacing them, so `devices: []` left
    `driver: nvidia` in place and the stack still failed with 'could not select
    device driver'. Only !reset removes it."""
    raw = (NAVY / "docker-compose.amd.yml").read_text(encoding="utf-8")
    assert "!reset" in raw
    assert "devices: !reset" in raw


def test_maritime_health_probes_an_endpoint_both_backends_serve():
    """It probed {base}/health, which only vLLM serves. Against Ollama that is
    a 404, so a server that was up and answering was reported 'degraded'."""
    src = (NAVY / "backend" / "main.py").read_text(encoding="utf-8")
    assert "/models" in src.split("async def health_check")[1][:900]
    assert "/health\"" not in src.split("async def health_check")[1][:900]


def test_maritime_health_does_not_hardcode_engine_or_model():
    """Two literals reported vLLM and the FP8 checkpoint regardless of what was
    actually serving."""
    body = (NAVY / "backend" / "main.py").read_text(encoding="utf-8").split("async def health_check")[1][:1400]
    assert '"model": "Qwen3-VL-8B-Instruct"' not in body
    assert '"inference_engine": "vLLM",' not in body


# ── ai-vision ───────────────────────────────────────────────────────────────

def test_amd_vision_readiness_does_not_require_the_trt_engine(amd):
    """install.py Phase 4b deliberately never builds yolov8s.trt on ROCm, so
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
