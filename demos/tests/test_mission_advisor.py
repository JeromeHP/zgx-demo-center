"""Mission Continues: the local advisor's validation and fallback (spec §7, §10, §13).

Ollama is replaced by an httpx.MockTransport, so every failure mode is exact.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mission-continues" / "backend"))
sys.path.insert(0, str(ROOT))

from advisor import Advisor, numbers_in, response_schema  # noqa: E402
from sim import InvalidAction, Mission, StaleRevision  # noqa: E402
from zgx_metrics import TokenLedger  # noqa: E402


def decided() -> Mission:
    m = Mission(clock=lambda: 1000.0)
    m.close_bridge(m.revision)
    return m


def ollama(content, *, status=200, raise_exc=None, hook=None, calls=None):
    """A fake /api/chat returning `content` (a dict is JSON-encoded)."""
    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(json.loads(request.content))
        if hook:
            hook()
        if raise_exc:
            raise raise_exc
        body = content if isinstance(content, str) else json.dumps(content)
        return httpx.Response(status, json={"message": {"content": body}, "prompt_eval_count": 600,
                                            "eval_count": 40, "eval_duration": 400_000_000})
    return httpx.MockTransport(handler)


def good(m, cid="reserve", **over):
    out = {"state_revision": m.revision,
           "assessment": [{"candidate_id": "detour", "violates": "none", "acceptable": cid == "detour"},
                          {"candidate_id": "reserve", "violates": "none", "acceptable": cid == "reserve"}],
           "reason": "Dispatch the reserve to keep both deliveries on time.",
           "tradeoff": "No reserve truck remains available.", "candidate_id": cid,
           "recommendation": "Dispatch the reserve truck."}
    return out | over


def run(adv, m, intent="ontime", chips=()):
    return asyncio.run(adv.recommend(m, intent, list(chips)))


# ── the happy path ──────────────────────────────────────────────────────────

def test_valid_answer_is_presented_as_the_models_and_metered():
    m, ledger, calls = decided(), TokenLedger(), []
    adv = Advisor("http://localhost:11434", "mission-advisor", transport=ollama(good(m), calls=calls), ledger=ledger)
    r = run(adv, m)
    assert r["source"] == "model" and r["candidate"] == "reserve" and r["validation"] == "ok"
    assert ledger.snapshot()["total_tokens"] == 640
    body = calls[0]
    assert body["think"] is False and body["options"]["num_batch"] == 256 and body["options"]["temperature"] == 0
    assert body["format"]["properties"]["candidate_id"]["enum"] == ["detour", "reserve"]


def test_the_model_assesses_and_reasons_before_it_commits_to_an_id():
    props = list(response_schema(["a"])["properties"])
    assert props.index("assessment") < props.index("reason") < props.index("candidate_id")


def test_when_no_candidate_is_acceptable_any_offered_one_may_be_chosen():
    m = decided()
    none_ok = [{"candidate_id": c, "violates": "x", "acceptable": False} for c in ("detour", "reserve")]
    r = _bad(m, good(m, cid="detour", assessment=none_ok,
                     reason="Neither plan meets every constraint; the detour keeps the reserve."))
    assert r["source"] == "model" and r["candidate"] == "detour"


def test_the_prompt_carries_calculated_facts_not_geometry():
    m, calls = decided(), []
    adv = Advisor("http://x", "m", transport=ollama(good(m), calls=calls))
    run(adv, m, "preserve", ["medical"])
    facts = json.loads(calls[0]["messages"][1]["content"])
    assert facts["state_revision"] == m.revision
    assert [c["id"] for c in facts["candidates"]] == ["detour", "reserve"]
    det, res = facts["candidates"]
    assert det["all_deliveries_on_time"] == "no" and res["all_deliveries_on_time"] == "yes"
    assert det["reserve_truck_after"] == "available" and res["reserve_truck_after"] == "committed"
    assert "min late" in det["north_delivery"] and res["north_delivery"].endswith("on time")
    assert len(facts["situation_reports"]) == 1 and "medical" in facts["situation_reports"][0]
    assert "points" not in json.dumps(facts) and "nodes" not in json.dumps(facts)


def test_identical_requests_are_served_from_cache():
    m, calls = decided(), []
    adv = Advisor("http://x", "m", transport=ollama(good(m), calls=calls))
    run(adv, m); r = run(adv, m)
    assert len(calls) == 1 and r.get("cached")


# ── rejected output → labelled fallback ─────────────────────────────────────

def _bad(m, content, **kw):
    adv = Advisor("http://x", "m", transport=ollama(content, **kw))
    return run(adv, m)


@pytest.mark.parametrize("make,why", [
    (lambda m: "not json at all", "not valid JSON"),
    (lambda m: good(m, state_revision=m.revision - 1), "stale"),
    (lambda m: good(m, cid="airlift"), "unknown candidate"),
    (lambda m: good(m) | {"confidence": "high"}, "fields"),
    (lambda m: good(m, reason=""), "empty"),
    (lambda m: good(m, reason="It arrives 7 minutes early, which keeps both on time."), "unsupported number"),
    (lambda m: good(m, reason="It arrives seven minutes early, which keeps both on time."), "unsupported number"),
    (lambda m: good(m, reason=" ".join(["word"] * 70)), "too long"),
    # Its own assessment says the reserve is the acceptable plan, but it picks the detour.
    (lambda m: good(m) | {"candidate_id": "detour"}, "inconsistent"),
    (lambda m: good(m, assessment=[{"candidate_id": "reserve", "violates": "none", "acceptable": True}]),
     "exactly once"),
    (lambda m: good(m, assessment="looks fine"), "malformed"),
])
def test_invalid_output_falls_back_with_a_label(make, why):
    m = decided()
    r = _bad(m, make(m))
    assert r["source"] == "fallback" and why in r["validation"]
    assert "failed validation" in r["notice"]
    assert r["candidate"] in m.candidates


def test_numbers_the_model_was_given_are_allowed():
    m = decided()
    late = m.candidates["detour"]["impacts"]["north_late_min"]
    import math
    r = _bad(m, good(m, cid="detour", reason="Keeps the reserve; Truck 1 reaches North Shelter late.",
                     tradeoff=f"North delivery is {math.ceil(late)} min late."))
    assert r["source"] == "model"


def test_spelled_numbers_are_counted():
    assert numbers_in("two minutes, 14:29, 14:09") == {"2", "14", "29", "9"}


@pytest.mark.parametrize("exc", [httpx.ReadTimeout("slow"), httpx.ConnectError("refused")])
def test_timeout_or_unreachable_says_local_ai_unavailable(exc):
    m = decided()
    r = _bad(m, None, raise_exc=exc)
    assert r["source"] == "fallback" and r["notice"].startswith("Local AI unavailable.")


def test_http_error_falls_back():
    m = decided()
    r = _bad(m, "boom", status=500)
    assert r["source"] == "fallback" and "HTTP 500" in r["validation"]


def test_fallbacks_are_not_cached_so_recovery_is_immediate():
    m, calls = decided(), []
    adv = Advisor("http://x", "m", transport=ollama("garbage", calls=calls))
    run(adv, m); run(adv, m)
    assert len(calls) == 2


@pytest.mark.parametrize("intent,expect", [("ontime", "reserve"), ("preserve", "detour")])
def test_fallback_rule_follows_intent_and_says_it_is_calculated(intent, expect):
    m = decided()
    r = run(Advisor("http://x", "m", transport=ollama("x")), m, intent)
    assert r["candidate"] == expect
    assert "Calculated by rule" in r["reason"] and "not weighed" in r["reason"]


# ── stale and invalid requests ──────────────────────────────────────────────

def test_reset_during_inference_discards_the_answer():
    m = decided()
    adv = Advisor("http://x", "m", transport=ollama(good(m), hook=m.reset))
    with pytest.raises(StaleRevision):
        run(adv, m)


@pytest.mark.parametrize("intent,chips", [("hurry", []), ("ontime", ["aliens"])])
def test_unknown_intent_or_chip_is_rejected(intent, chips):
    m = decided()
    with pytest.raises(InvalidAction):
        run(Advisor("http://x", "m", transport=ollama(good(m))), m, intent, chips)


def test_no_recommendation_without_a_pending_decision():
    m = Mission(clock=lambda: 1000.0)
    with pytest.raises(InvalidAction):
        run(Advisor("http://x", "m", transport=ollama("{}")), m)
