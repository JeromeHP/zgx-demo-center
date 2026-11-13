"""Mission Continues: suite invariants (static) and the HTTP contract.

Simulation behaviour is in test_mission_sim.py.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "mission-continues"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEMO / "backend"))

import install_plans  # noqa: E402

PLAN = install_plans.INSTALL_PLANS["mission"]
COMPOSE = yaml.safe_load((DEMO / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICE = next(iter(COMPOSE["services"].values()))
ENV = dict(e.split("=", 1) for e in SERVICE["environment"])


# ── static: the suite's invariants ──────────────────────────────────────────

def test_runs_on_host_networking_with_no_published_ports():
    assert SERVICE.get("network_mode") == "host"
    assert "ports" not in SERVICE


def test_binds_its_registered_port_everywhere():
    assert int(ENV["PORT"]) == PLAN["port"] == 8099
    assert "8099" in (DEMO / "Dockerfile").read_text()
    assert "PORT=8099" in (DEMO / "start.sh").read_text()
    assert 'os.environ.get("PORT", 8099)' in (DEMO / "backend" / "main.py").read_text()
    assert "localhost:8099/api/health" in SERVICE["healthcheck"]["test"][1]


def test_every_mount_is_read_only():
    for vol in SERVICE["volumes"]:
        assert vol.endswith(":ro"), vol


def test_the_model_the_container_asks_for_is_the_one_install_registers():
    assert ENV["OLLAMA_MODEL"] == PLAN["readiness_check"]["ollama_model"] == "mission-advisor"
    create = next(s["cmd"] for s in PLAN["steps"] if "ollama create" in s["cmd"])
    assert "mission-advisor -f Modelfile.mission" in create
    modelfile = (DEMO / "Modelfile.mission").read_text()
    base = re.search(r"^FROM (\S+)", modelfile, re.M).group(1)
    pull = next(s["cmd"] for s in PLAN["steps"] if "ollama pull" in s["cmd"])
    assert pull.endswith(base)
    # KNOWN-ISSUES.md: qwen3.6:35b crashes at >=1024-token prompts with num_batch 512.
    assert re.search(r"^PARAMETER num_batch 256$", modelfile, re.M)


def test_readiness_files_exist_in_the_repo():
    for f in PLAN["readiness_check"]["files"]:
        rel = f.removeprefix("~/demos/")
        assert (ROOT / rel).is_file(), rel


def test_page_carries_the_shared_chrome_and_no_external_assets():
    html = (DEMO / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'data-demo="mission"' in html and 'data-title="Mission Continues"' in html
    # Offline by construction: no CDN, font or tile URLs.
    assert not re.search(r"""(src|href)=["']https?://""", html)
    assert "fonts.googleapis" not in html


def test_fallback_is_labelled_on_screen_and_no_sample_text_remains():
    """Spec §10: never present canned text as a model response."""
    html = (DEMO / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "sampleRec" not in html
    assert "Calculated fallback" in html and "not AI" in html


def test_presenter_page_is_separate_and_offline():
    html = (DEMO / "frontend" / "presenter.html").read_text(encoding="utf-8")
    assert "/api/presenter" in html
    assert not re.search(r"""(src|href)=["']https?://""", html)


# ── HTTP contract ───────────────────────────────────────────────────────────

@pytest.fixture
def client():
    pytest.importorskip("httpx")
    import importlib.util
    import os

    from fastapi.testclient import TestClient

    os.environ["MISSION_BACKGROUND"] = "off"   # no probe loop or model warm-up in tests

    from sim import Mission

    # Loaded by path under its own name: wildfire's tests also import a module
    # called `main`, and whichever lands in sys.modules first would win.
    spec = importlib.util.spec_from_file_location("mission_main", DEMO / "backend" / "main.py")
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    main.app.state.mission = Mission()
    with TestClient(main.app) as c:
        yield c


def test_health_carries_the_marker_the_healthcheck_greps_for(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["service"] == "mission-continues"


def test_page_and_scenario_are_served(client):
    assert "Mission Continues" in client.get("/").text
    sc = client.get("/api/scenario").json()
    assert sc["disruption"]["bridge"] == "mill" and "nodes" in sc


def test_full_walkthrough_over_http(client):
    rev = client.get("/api/state").json()["revision"]
    s = client.post("/api/close_bridge", json={"revision": rev}).json()
    assert s["phase"] == "decision" and {c["id"] for c in s["candidates"]} == {"detour", "reserve"}
    s = client.post("/api/apply", json={"revision": s["revision"], "candidate": "reserve"}).json()
    assert s["phase"] == "executing" and s["reserve"] == "committed" and s["depot_kits"] == 0


def test_double_click_gets_409_with_current_state(client):
    rev = client.get("/api/state").json()["revision"]
    assert client.post("/api/close_bridge", json={"revision": rev}).status_code == 200
    r = client.post("/api/close_bridge", json={"revision": rev})
    assert r.status_code == 409 and r.json()["state"]["phase"] == "decision"


def test_unknown_candidate_gets_422_and_changes_nothing(client):
    rev = client.get("/api/state").json()["revision"]
    s = client.post("/api/close_bridge", json={"revision": rev}).json()
    r = client.post("/api/apply", json={"revision": s["revision"], "candidate": "airlift"})
    assert r.status_code == 422 and r.json()["state"]["phase"] == "decision"


def test_apply_after_reset_is_stale(client):
    rev = client.get("/api/state").json()["revision"]
    s = client.post("/api/close_bridge", json={"revision": rev}).json()
    client.post("/api/reset")
    r = client.post("/api/apply", json={"revision": s["revision"], "candidate": "reserve"})
    assert r.status_code == 409 and r.json()["state"]["phase"] == "underway"


def test_presenter_and_metrics_are_served(client):
    assert "presenter" in client.get("/presenter").text
    assert client.get("/api/metrics").json()["total_tokens"] == 0
    p = client.get("/api/presenter").json()
    assert {"ai", "network", "metrics", "last_advice", "events"} <= set(p)


def test_recommend_with_a_stale_revision_is_409(client):
    rev = client.get("/api/state").json()["revision"]
    s = client.post("/api/close_bridge", json={"revision": rev}).json()
    r = client.post("/api/recommend", json={"revision": rev, "intent": "ontime"})
    assert r.status_code == 409 and r.json()["state"]["revision"] == s["revision"]


def test_recommend_with_unknown_intent_is_422(client):
    rev = client.get("/api/state").json()["revision"]
    s = client.post("/api/close_bridge", json={"revision": rev}).json()
    r = client.post("/api/recommend", json={"revision": s["revision"], "intent": "hurry"})
    assert r.status_code == 422
