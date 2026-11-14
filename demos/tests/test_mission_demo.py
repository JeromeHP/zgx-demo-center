"""Mission Continues v2: suite invariants (static), the HTTP contract, and the
whole operation end to end (watcher + agent + human) with a scripted model.

Simulation behaviour is in test_mission_sim.py; the agent loop in
test_mission_agent.py.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import httpx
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
HTML = (DEMO / "frontend" / "index.html").read_text(encoding="utf-8")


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
    assert next(s["cmd"] for s in PLAN["steps"] if "ollama pull" in s["cmd"]).endswith(base)
    assert re.search(r"^PARAMETER num_batch 256$", modelfile, re.M)


def test_readiness_files_exist_and_v1_leftovers_are_gone():
    for f in PLAN["readiness_check"]["files"]:
        assert (ROOT / f.removeprefix("~/demos/")).is_file(), f
    assert not (DEMO / "scenario" / "town.json").exists()
    assert not (DEMO / "backend" / "advisor.py").exists()


def test_page_carries_the_shared_chrome_and_no_external_assets():
    assert 'data-demo="mission"' in HTML and 'data-title="Mission Continues"' in HTML
    for page in (HTML, (DEMO / "frontend" / "presenter.html").read_text(encoding="utf-8")):
        assert not re.search(r"""(src|href)=["']https?://""", page)


def test_fallback_is_labelled_and_no_v1_wording_remains():
    assert "Calculated fallback" in HTML and "not AI" in HTML
    for word in ("shelter", "commander", "kits"):
        assert word not in HTML.lower(), word


# ── the app, with a scripted model ──────────────────────────────────────────

def step(thought, tool, **args):
    return {"thought": thought, "tool": tool, "args": args}


def load_app(steps):
    os.environ["MISSION_BACKGROUND"] = "off"
    spec = importlib.util.spec_from_file_location("mission_main", DEMO / "backend" / "main.py")
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    it = iter(steps)

    def handler(request):
        return httpx.Response(200, json={"message": {"content": json.dumps(next(it))},
                                         "prompt_eval_count": 800, "eval_count": 40})
    from agent import Agent
    from sim import Mission
    wall = [1000.0]
    m = Mission(clock=lambda: wall[0])
    main.app.state.mission = m
    main.app.state.ops = main.Ops(m)
    main.app.state.agent = Agent("http://x", "m", transport=httpx.MockTransport(handler), ledger=main.LEDGER)

    def goto(t):
        wall[0] += (t - m.sim_now()) / m.rate
    return main, m, goto


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    main, m, goto = load_app([])
    with TestClient(main.app) as c:
        yield c


def test_health_scenario_state_feed(client):
    assert client.get("/api/health").json()["service"] == "mission-continues"
    sc = client.get("/api/scenario").json()
    assert {e["id"] for e in sc["menu"]} >= {"close_central", "rush_station", "breakdown"}
    st = client.get("/api/state").json()
    assert len(st["stops"]) == 14 and st["agent"]["state"] == "watching"
    assert client.get("/api/feed").json()["items"][0]["type"] == "start"
    assert "presenter" in client.get("/presenter").text and client.get("/api/metrics").status_code == 200


def test_event_contract(client):
    rev = client.get("/api/state").json()["revision"]
    assert client.post("/api/event", json={"revision": rev - 1, "id": "close_central"}).status_code == 409
    assert client.post("/api/event", json={"revision": rev, "id": "meteor"}).status_code == 409
    assert client.post("/api/event", json={"revision": rev, "id": "breakdown", "truck": "SP"}).status_code == 409
    r = client.post("/api/event", json={"revision": rev, "id": "close_central"})
    assert r.status_code == 200 and "D3|E3" in r.json()["closed"]


def test_no_decision_without_a_proposal(client):
    rev = client.get("/api/state").json()["revision"]
    r = client.post("/api/decision", json={"revision": rev, "plan_id": "P1", "verdict": "approve"})
    assert r.status_code == 409


def test_reset_starts_a_new_shift(client):
    a = client.get("/api/state").json()
    b = client.post("/api/reset").json()
    assert b["revision"] > a["revision"] and b["epoch"] > a["epoch"]


def test_the_whole_operation_auto_fix_then_human_approval():
    """Scheduled jam -> the agent fixes it itself; scheduled breakdown -> the
    agent proposes the spare with a no-spare alternative -> a human approves."""
    main, m, goto = load_app([
        step("Truck 3 is late; try a reroute.", "try_reroute", truck="Truck 3"),
        step("Every delivery on time.", "apply", plan_id="P1"),
        step("Can the other trucks absorb it?", "try_optimize", use_spare=False),
        step("Now with the spare.", "try_optimize", use_spare=True),
        step("The spare keeps every delivery on time.", "ask_human", plan_id="P2",
             message="Send the spare truck: every delivery on time."),
    ])
    jam, brk = m.sc["scheduled"]

    async def story():
        ops = main.app.state.ops
        goto(jam["at"] + 0.01)
        await main.tick()
        assert ops.state == "analysing" and not m.running
        await ops.task
        assert ops.state == "watching" and m.running and not m.at_risk()
        goto(brk["at"] + 0.01)
        await main.tick()
        await ops.task
        assert ops.state == "awaiting" and not m.running
        st = main.snapshot()
        prop = st["agent"]["proposal"]
        assert prop["plan"]["spare_used"] and prop["alternatives"] and not prop["alternatives"][0]["spare_used"]
        r = await main.decision(main.Decision(revision=st["revision"], plan_id=prop["plan"]["id"], verdict="approve"))
        assert r["agent"]["state"] == "watching" and not m.at_risk()
        goto(200)
        await main.tick()
        assert ops.state == "finished"
        k = main.snapshot()["kpis"]
        assert k["on_time"] == k["total"] == 14 and k["agent_auto"] == 1 and k["agent_approved"] == 1
        kinds = [i["type"] for i in ops.feed]
        for want in ("event", "analysing", "step", "applied", "proposal", "decision", "delivered", "finished"):
            assert want in kinds, want

    asyncio.run(story())


def test_rejection_sends_the_agent_back_for_another_option():
    main, m, goto = load_app([
        step("Can the other trucks absorb it?", "try_optimize", use_spare=False),
        step("Now with the spare.", "try_optimize", use_spare=True),
        step("The spare keeps every delivery on time.", "ask_human", plan_id="P2",
             message="Send the spare truck: every delivery on time."),
        step("Keep the spare in reserve, then.", "try_optimize", use_spare=False),
        step("This keeps the spare.", "ask_human", plan_id="P1",
             message="Keep the spare in reserve: Lakeside Grill arrives late."),
    ])
    brk = m.sc["scheduled"][1]
    m.fired.add(0)

    async def story():
        ops = main.app.state.ops
        goto(brk["at"] + 0.01)
        await main.tick()
        await ops.task
        st = main.snapshot()
        r = await main.decision(main.Decision(revision=st["revision"], plan_id=st["agent"]["proposal"]["plan"]["id"],
                                              verdict="reject"))
        assert r["agent"]["state"] == "analysing"
        await ops.task
        st = main.snapshot()
        assert st["agent"]["state"] == "awaiting" and not st["agent"]["proposal"]["plan"]["spare_used"]
        sit = json.loads(main.app.state.agent.last["messages"][1]["content"])
        assert sit["rejected_by_human"]

    asyncio.run(story())
