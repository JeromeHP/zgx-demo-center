"""PII Redaction Agent: configuration that has to agree across files.

Same idea as test_vehicle_demo.py: one model name everywhere, host networking
with no published ports, a healthcheck that proves it is THIS service on the
shared :8000, read-only mounts, and nothing left pointing at the retired
two-model setup.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "pii-demo-containerized-docker"
sys.path.insert(0, str(ROOT))

import install_plans  # noqa: E402
from _pii_import import load  # noqa: E402

(policies_mod,) = load("backend.policies")

COMPOSE = yaml.safe_load((DEMO / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICE = next(iter(COMPOSE["services"].values()))
ENV = dict(e.split("=", 1) for e in SERVICE["environment"])
PLAN = install_plans.INSTALL_PLANS["pii"]


def test_host_network_and_no_published_ports():
    assert SERVICE.get("network_mode") == "host"
    assert "ports" not in SERVICE, "published ports bypass ufw (RUNBOOK.md, tailnet lockdown)"


def test_mounts_are_read_only_except_my_documents():
    vols = SERVICE["volumes"]
    assert "./frontend:/app/frontend:ro" in vols
    assert "./models:/app/models:ro" in vols
    writable = [v for v in vols if not v.endswith(":ro")]
    assert writable == ["./my-documents:/app/my-documents"], "only My documents may be writable"
    assert ENV["PII_LIBRARY_DIR"] == "/app/my-documents"
    assert "mkdir -p my-documents" in PLAN["launch_cmd"], "Docker would create the mount as root"


def test_one_model_name_everywhere():
    model = ENV["OLLAMA_MODEL"]
    assert model == "qwen3.6:35b"
    assert PLAN["readiness_check"]["ollama_model"] == model
    assert any(model in s["cmd"] for s in PLAN["steps"]), "install must pull the model compose uses"
    assert "num_ctx" not in (DEMO / "backend" / "llm.py").read_text().split('"""', 2)[2].split("def ")[0], \
        "sending num_ctx would make Ollama reload the model Grant Machine shares"


def test_healthcheck_proves_it_is_this_service():
    hc = " ".join(SERVICE["healthcheck"]["test"])
    marker = re.search(r'SERVICE = "([^"]+)"', (DEMO / "backend" / "main.py").read_text()).group(1)
    assert marker == "pii-agent" and marker in hc
    assert marker in (DEMO / "Dockerfile.ollama").read_text()


def test_detector_path_matches_the_download():
    dl = (DEMO / "_dl_models.py").read_text()
    assert '"models" / "gliner2-pii"' in dl
    assert ENV["PII_DETECTOR_PATH"] == "/app/models/gliner2-pii"
    assert any(f.endswith("models/gliner2-pii/model.safetensors") for f in PLAN["readiness_check"]["files"])


def test_retired_models_are_gone():
    for path in [ROOT / "install_plans.py", ROOT / "zgx-demo-launcher.html", DEMO / "docker-compose.yml",
                 DEMO / "Dockerfile.ollama", *(DEMO / "backend").rglob("*.py")]:
        text = path.read_text(encoding="utf-8")
        for name in ("pii-detector", "qwen2.5:32b", "tinyllama"):
            assert name not in text, f"{path.name} still references {name}"
    assert not (DEMO / "Modelfile.pii-detector").exists()


def test_scenarios_and_ground_truth_line_up():
    scen = json.loads((DEMO / "samples" / "scenarios.json").read_text())["scenarios"]
    policies = policies_mod.POLICIES
    assert len(scen) == 5
    for sc in scen:
        assert (DEMO / "samples" / sc["file"]).is_file(), sc["file"]
        assert sc["policy"] in policies
        exp = json.loads((DEMO / "samples" / "expected" / f"{sc['id']}.json").read_text(encoding="utf-8"))
        assert exp["redact"], sc["id"]
        for v in exp["redact"] + exp["either"] + exp["keep"]:
            assert v in exp["source_text"], (sc["id"], v)
        assert not set(exp["redact"]) & set(exp["keep"])
