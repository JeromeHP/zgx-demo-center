import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.detector import Detector, Transaction  # noqa: E402
from app.orchestrator import context, transactions  # noqa: E402

PLANTED = json.loads((ROOT / "data" / "_planted_issues.json").read_text())["clusters"]


def _tx(txn_id, account, amount, mcc, merchant, device, city="Seattle", country="US", ts=None):
    return Transaction(txn_id, account, amount, "USD", mcc, merchant, city, country, device, "1.2.3.4",
                       ts or datetime.now(timezone.utc))


# ── per-transaction scoring (kept from phase 2) ─────────────────────────

def test_velocity_high():
    d = Detector(velocity_window_minutes=30, velocity_max=3)
    now = datetime.now(timezone.utc)
    base = _tx("t0", "acct_1", 50, "5411", "Grocery", "dev1", ts=now)
    recent = [{"account_id": "acct_1", "timestamp": (now - timedelta(minutes=i)).isoformat(), "mcc": "5411"} for i in range(6)]
    r = d.score_transaction(base, {"recent_txns": recent, "usual_mccs": ["5411"], "typical_amount": 50, "known_devices": ["dev1"]})
    assert r.band in ("medium", "high", "critical"), r.band
    assert any(f.name == "velocity" for f in r.features)


def test_amount_under_threshold():
    t = _tx("t1", "acct_1", 9500, "4829", "Wire", "dev1")
    r = Detector().score_transaction(t, {"recent_txns": [], "usual_mccs": ["4829"], "typical_amount": 200, "known_devices": ["dev1"]})
    assert any(f.name == "amount_band" for f in r.features)


def test_device_novelty():
    t = _tx("t2", "acct_1", 100, "5411", "Grocery", "dev_new")
    r = Detector().score_transaction(t, {"recent_txns": [], "usual_mccs": ["5411"], "typical_amount": 100, "known_devices": ["dev_old"]})
    assert any(f.name == "device_novelty" for f in r.features)


# ── clustering on the committed scenario ────────────────────────────────

def _clusters():
    return Detector().find_clusters(transactions(), context())


def _label(c):
    for label, truth in PLANTED.items():
        if set(c.member_txns) == set(truth["txns"]):
            return label
    return None


def test_exactly_the_four_planted_situations_surface():
    clusters = _clusters()
    assert sorted(_label(c) for c in clusters) == sorted(PLANTED), [(c.description, _label(c)) for c in clusters]


def test_one_ring_is_one_cluster_however_many_links_hold_it():
    clusters = _clusters()
    members = [tid for c in clusters for tid in c.member_txns]
    assert len(members) == len(set(members)), "a transaction appears in two clusters"
    ring = next(c for c in clusters if _label(c) == "A_mule_ring")
    assert {link["type"] for link in ring.links} == {"device", "network address", "payee"}


def test_story_ordering_and_alert_line():
    s = {_label(c): c.score for c in _clusters()}
    # the benign traveller must LOOK worse than the card testing: that is the demo's beat
    assert s["A_mule_ring"] > s["C_traveller"] > s["B_card_testing"] > s["D_household"] >= 0.50
    assert s["D_household"] < 0.55, "one false positive (+0.05) must drop the household below the line"


def test_counter_evidence_is_reported_not_folded_into_the_score():
    c = next(c for c in _clusters() if _label(c) == "C_traveller")
    names = {e.name for e in c.mitigating}
    assert {"travel_notice", "recurring_match"} <= names
    assert all(e.weight == 0.0 for e in c.mitigating)
    a = next(c for c in _clusters() if _label(c) == "A_mule_ring")
    assert not a.mitigating


def test_evidence_text_is_investigator_safe():
    raw = json.loads((ROOT / "data" / "vault" / "stream.json").read_text())
    secrets = {v for t in raw for v in (t["account_id"], t["merchant"], t["device_id"], t["ip"], t["beneficiary"], t["city"])
               if v and v != "Online"}
    for c in _clusters():
        text = " ".join(e.detail for e in c.risk + c.mitigating) + c.description + json.dumps(c.links)
        leaked = [s for s in secrets if s in text]
        assert not leaked, (c.description, leaked)


def test_generator_is_deterministic(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_stream.py"), "--out", str(tmp_path)],
                   check=True, capture_output=True)
    for rel in ("vault/stream.json", "vault/context.json", "_planted_issues.json"):
        assert (tmp_path / rel).read_bytes() == (ROOT / "data" / rel).read_bytes(), \
            f"generate_stream.py no longer reproduces the committed data/{rel}"
