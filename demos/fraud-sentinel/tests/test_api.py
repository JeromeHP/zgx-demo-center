"""The HTTP surface: JSON actions, server-side privacy gating, the audit trail, the alert line."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import main, orchestrator as orch, privacy  # noqa: E402

RAW = {t["txn_id"]: t for t in json.loads((ROOT / "data" / "vault" / "stream.json").read_text())}
PLANTED = json.loads((ROOT / "data" / "_planted_issues.json").read_text())["clusters"]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(orch, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(privacy, "EVENTS_LOG", tmp_path / "events.jsonl")
    monkeypatch.setattr(main, "_active_run_id", None)
    with TestClient(main.app) as c:
        monkeypatch.setattr(main, "llm", None)   # no model in unit tests: briefs are rules-only
        yield c


def _start(c):
    run = c.post("/api/runs").json()["run_id"]
    state = c.get(f"/api/runs/{run}/state").json()
    ids = {}
    for p in state["patterns"]:
        members = {m["txn_id"] for m in c.get(f"/api/runs/{run}/clusters/{p['cluster_id']}").json()["members"]}
        ids.update({k: p["cluster_id"] for k, v in PLANTED.items() if set(v["txns"]) == members})
    return run, state, ids


def _act(c, run, **body):
    return c.post(f"/api/runs/{run}/action", json=body)


def test_page_and_health(client):
    assert "Fraud Sentinel" in client.get("/").text
    assert client.get("/api/health").json()["status"] == "ok"


def test_second_run_is_refused_while_one_is_active_and_reset_frees_it(client):
    run, _, _ = _start(client)
    assert client.get("/api/health").json()["active_run"] == run
    assert client.post("/api/runs").status_code == 409
    client.post("/api/reset")
    assert client.post("/api/runs").status_code == 200


def test_investigator_view_never_carries_raw_identifiers(client):
    run, state, ids = _start(client)
    blob = json.dumps(state) + "".join(
        client.get(f"/api/runs/{run}/clusters/{cid}").text for cid in ids.values())
    for t in RAW.values():
        for v in (t["account_id"], t["merchant"], t["device_id"], t["ip"], t["beneficiary"]):
            assert not v or v not in blob, v


def test_reveal_needs_a_named_reviewer_in_the_audit_view_and_is_logged(client):
    run, _, ids = _start(client)
    a = ids["A_mule_ring"]
    txn = PLANTED["A_mule_ring"]["txns"][0]
    _act(client, run, action="open_pattern", cluster_id=a)
    assert _act(client, run, action="reveal_txn", txn_id=txn).status_code == 403
    assert _act(client, run, action="set_privacy", view="audit").status_code == 403          # no name
    assert _act(client, run, action="set_privacy", view="audit", actor="Reviewer R").status_code == 200
    assert _act(client, run, action="reveal_txn", txn_id="txn_00000").status_code == 404     # not in this cluster
    members = _act(client, run, action="reveal_txn", txn_id=txn).json()["cluster"]["members"]
    shown = [m for m in members if m["revealed"]]
    assert len(shown) == 1 and shown[0]["account"] == RAW[txn]["account_id"]
    assert shown[0]["amount"].startswith("$") and "–" not in shown[0]["amount"]
    # back to investigator: the revealed row is tokenized again
    _act(client, run, action="set_privacy", view="investigator", actor="Reviewer R")
    again = client.get(f"/api/runs/{run}/clusters/{a}").json()["members"]
    assert not any(m["revealed"] for m in again)
    log = client.get(f"/api/runs/{run}/audit").json()["records"]
    assert [r["action"] for r in log].count("reveal") == 1
    assert any(r["action"] == "reveal" and r["actor"] == "Reviewer R" and r["target"] == txn for r in log)


def test_false_positive_raises_the_alert_line_and_drops_the_household_below_it(client):
    run, state, ids = _start(client)
    assert state["threshold"] == 0.5
    r = _act(client, run, action="false_positive", cluster_id=ids["C_traveller"]).json()
    assert r["threshold"] == 0.55
    household = next(p for p in state["patterns"] if p["cluster_id"] == ids["D_household"])
    assert household["score"] < r["threshold"]
    log = client.get(f"/api/runs/{run}/audit").json()["records"]
    assert any(x["action"] == "threshold" and "0.50 → 0.55" in x["detail"] for x in log)
    # approve/block record decisions without moving the line
    assert _act(client, run, action="block", cluster_id=ids["A_mule_ring"]).json()["threshold"] == 0.55


def test_open_pattern_produces_a_labelled_brief_without_a_model(client):
    run, _, ids = _start(client)
    _act(client, run, action="open_pattern", cluster_id=ids["B_card_testing"])
    for _ in range(50):
        brief = client.get(f"/api/runs/{run}/state").json()["briefs"].get(ids["B_card_testing"])
        if brief:
            break
        import time; time.sleep(0.05)
    assert brief and brief["source"] == "rules"


def test_text_plain_bodies_are_rejected_cleanly(client):
    run, _, _ = _start(client)
    r = client.post(f"/api/runs/{run}/action", content='{"action":"get_patterns"}', headers={"Content-Type": "text/plain"})
    assert r.status_code == 422   # the old page sent this and every click silently failed


def test_metrics_endpoint_serves_the_chrome(client):
    m = client.get("/api/metrics").json()
    assert {"total_tokens", "requests", "estimated"} <= set(m)
