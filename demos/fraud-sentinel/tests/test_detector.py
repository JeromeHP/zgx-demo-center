import sys, tempfile
from datetime import timedelta
sys.path.insert(0, ".")
from app.detector import Detector, Transaction
from datetime import datetime, timezone

def _tx(txn_id, account, amount, mcc, merchant, device, city="Seattle", country="US", ts=None):
    return Transaction(txn_id, account, amount, "USD", mcc, merchant, city, country, device, "1.2.3.4", ts or datetime.now(timezone.utc))

def test_velocity_high():
    d = Detector(velocity_window_minutes=30, velocity_max=3)
    now = datetime.now(timezone.utc)
    base = _tx("t0", "acct_1", 50, "5411", "Grocery", "dev1", ts=now)
    recent = [{"account_id":"acct_1","timestamp":(now - timedelta(minutes=i)).isoformat(),"mcc":"5411"} for i in range(6)]
    r = d.score_transaction(base, {"recent_txns": recent, "usual_mccs":["5411"], "typical_amount":50, "known_devices":["dev1"]})
    assert r.band in ("medium","high","critical"), r.band
    assert any(f.name=="velocity" for f in r.features)

def test_amount_under_threshold():
    d = Detector()
    t = _tx("t1", "acct_1", 9500, "4829", "Wire", "dev1")
    r = d.score_transaction(t, {"recent_txns":[], "usual_mccs":["4829"], "typical_amount":200, "known_devices":["dev1"]})
    assert any(f.name=="amount_band" for f in r.features), [(f.name,f.weight) for f in r.features]

def test_device_novelty():
    d = Detector()
    t = _tx("t2", "acct_1", 100, "5411", "Grocery", "dev_new")
    r = d.score_transaction(t, {"recent_txns":[], "usual_mccs":["5411"], "typical_amount":100, "known_devices":["dev_old"]})
    assert any(f.name=="device_novelty" for f in r.features)

def test_find_device_ring():
    d = Detector()
    now = datetime.now(timezone.utc)
    txns=[_tx(f"t{i}", f"acct_{i%3}", 100+i, "4829", "Wire", "dev_shared", ts=now) for i in range(6)]
    clusters = d.find_clusters(txns, window_minutes=60)
    assert any(c.kind=="device_ring" and len(c.accounts)>=2 for c in clusters), clusters
