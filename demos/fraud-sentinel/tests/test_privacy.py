import sys, tempfile
sys.path.insert(0, ".")
from app.privacy import PrivacyLayer

def test_investigator_view_redacts_pii():
    p = PrivacyLayer("run_test", events_log=tempfile.mktemp())
    v = p.investigator_txn_view({
        "txn_id":"t1","account_id":"acct_1","amount":5000,"mcc":"5411",
        "merchant":"WholeForks","device_id":"dev1","city":"Seattle","country":"US","timestamp":"now",
    })
    assert v["account_id"].startswith("tok_")
    assert v["merchant"].startswith("tok_")
    assert v["amount_band"] == "$1,000–$10,000"
    assert v["revealed"] is False

def test_reveal_logs_and_marks():
    p = PrivacyLayer("run_test", events_log=tempfile.mktemp())
    assert p.is_revealed("t1") is False
    p.reveal("t1","reviewer","test")
    assert p.is_revealed("t1") is True
