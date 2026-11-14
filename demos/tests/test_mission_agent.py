"""Mission Continues v2: the AI dispatcher's loop, trust boundary and fallback.

Ollama is replaced by an httpx.MockTransport that plays a scripted sequence of
model steps, so every path is exact.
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

from agent import MAX_STEPS, Agent, numbers_in  # noqa: E402
from sim import Mission, load_scenario  # noqa: E402
from zgx_metrics import TokenLedger  # noqa: E402

SC = load_scenario()
JAM, BREAK = SC["scheduled"]


def mission_at(ev) -> Mission:
    wall = [1000.0]
    m = Mission(clock=lambda: wall[0])
    wall[0] += (ev["at"] - m.sim_now()) / SC["pacing"]["rate"]
    m.apply_event(dict(ev))
    m.pause()
    return m


def step(thought, tool, **args):
    return {"thought": thought, "tool": tool, "args": args}


def scripted(steps, calls=None, hook=None, exc=None):
    it = iter(steps)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if calls is not None:
            calls.append(body)
        if hook:
            hook()
        if exc:
            raise exc
        nxt = next(it)
        content = nxt if isinstance(nxt, str) else json.dumps(nxt)
        return httpx.Response(200, json={"message": {"content": content}, "prompt_eval_count": 900,
                                         "eval_count": 50, "eval_duration": 500_000_000})
    return httpx.MockTransport(handler)


def run(m, steps, autonomy=True, **kw):
    feed = []
    a = Agent("http://x", "m", transport=scripted(steps, **kw), ledger=kw.pop("ledger", None) if False else None)
    out = asyncio.run(a.episode(m, "test", feed.append, autonomy=autonomy))
    return out, feed, a


# ── the happy paths ─────────────────────────────────────────────────────────

def test_jam_is_fixed_by_the_agent_within_policy():
    m = mission_at(JAM)
    out, feed, _ = run(m, [step("Truck 3 is late; try a reroute.", "try_reroute", truck="Truck 3"),
                           step("Reroute keeps everything on time.", "apply", plan_id="P1")])
    assert out["kind"] == "applied" and not m.at_risk()
    assert [f["type"] for f in feed] == ["step", "applied"]
    assert feed[0]["plan"]["auto_ok"]


def test_breakdown_compares_both_ways_then_asks_with_an_alternative():
    m = mission_at(BREAK)
    out, feed, _ = run(m, [
        step("Can the other trucks absorb it?", "try_optimize", use_spare=False),
        step("Now with the spare truck.", "try_optimize", use_spare=True),
        step("The spare keeps every delivery on time.", "ask_human", plan_id="P2",
             message="Send the spare truck: every delivery on time."),
    ])
    assert out["kind"] == "proposal" and out["plan"]["impacts"]["spare_used"]
    assert [a["impacts"]["spare_used"] for a in out["alternatives"]] == [False]
    assert m.at_risk(), "a proposal changes nothing until a human approves"


# ── the trust boundary ──────────────────────────────────────────────────────

def test_apply_outside_policy_becomes_a_request_for_approval():
    m = mission_at(BREAK)
    out, feed, _ = run(m, [
        step("Can the other trucks absorb it?", "try_optimize", use_spare=False),
        step("Do it.", "apply", plan_id="P1"),
    ])
    assert out["kind"] == "proposal" and m.at_risk()
    b = next(f for f in feed if f["type"] == "boundary")
    assert "1 delivery would be late" in b["why"]


def test_with_autonomy_off_even_a_safe_fix_waits_for_a_human():
    m = mission_at(JAM)
    out, feed, _ = run(m, [step("Try a reroute.", "try_reroute", truck="Truck 3"),
                           step("Apply it.", "apply", plan_id="P1")], autonomy=False)
    assert out["kind"] == "proposal" and m.at_risk()
    assert next(f for f in feed if f["type"] == "boundary")["why"] == ["automatic fixes are switched off"]


def test_the_spare_cannot_be_proposed_without_a_comparison():
    m = mission_at(BREAK)
    out, feed, _ = run(m, [
        step("Send the spare.", "try_dispatch_spare", stops=["Harbor Pharmacy", "Lakeside Grill", "Sunrise Clinic"]),
        step("Ask for it.", "ask_human", plan_id="P1", message="Send the spare truck."),
        step("Compare with keeping it.", "try_optimize", use_spare=False),
        step("The spare is better.", "ask_human", plan_id="P1", message="Send the spare truck."),
    ])
    assert out["kind"] == "proposal" and out["alternatives"]
    assert any("comparison" in f.get("error", "") for f in feed)


# ── validation ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad,why", [
    ("not json", "not valid JSON"),
    (step("ok", "teleport", truck="Truck 3"), "unknown tool"),
    (step("Truck 3 will be 17 minutes late.", "try_reroute", truck="Truck 3"), "unsupported number"),
    (step("Truck 3 will be seventeen minutes late.", "try_reroute", truck="Truck 3"), "unsupported number"),
    (step("Apply it.", "apply", plan_id="P9"), "not a plan from this episode"),
    (step(" ".join(["word"] * 30), "try_reroute", truck="Truck 3"), "longer than"),
])
def test_invalid_steps_are_rejected_and_fed_back(bad, why):
    m = mission_at(JAM)
    out, feed, _ = run(m, [bad, step("Try a reroute.", "try_reroute", truck="Truck 3"),
                           step("Apply it.", "apply", plan_id="P1")])
    rej = next(f for f in feed if f["type"] == "rejected_step")
    assert why in rej["why"] and out["kind"] == "applied"


def test_plan_ids_are_rewritten_for_the_visitor_not_rejected():
    m = mission_at(JAM)
    out, feed, _ = run(m, [step("Try a reroute.", "try_reroute", truck="Truck 3"),
                           step("P1 keeps every delivery on time.", "apply", plan_id="P1")])
    assert out["kind"] == "applied"
    assert feed[-1]["thought"] == "This plan keeps every delivery on time."
    assert not any(f["type"] == "rejected_step" for f in feed)


def test_a_plan_the_human_rejected_is_not_offered_again():
    m = mission_at(BREAK)
    feed = []
    a = Agent("http://x", "m", transport=scripted([
        step("Optimize without the spare.", "try_optimize", use_spare=False),
        step("Offer it.", "ask_human", plan_id="P1", message="Keep the spare in reserve."),
        step("With the spare then.", "try_optimize", use_spare=True),
        step("Offer the spare.", "ask_human", plan_id="P2", message="Send the spare truck."),
    ]))
    rejected = ["move Harbor Pharmacy to Truck 2 + move Lakeside Grill to Truck 1 + move Sunrise Clinic to Truck 2"]
    out = asyncio.run(a.episode(m, "test", feed.append, rejected=rejected))
    assert any("rejected" in f.get("error", "") for f in feed)
    assert out["kind"] == "proposal" and out["plan"]["impacts"]["spare_used"]
    assert all(" + ".join(x["actions"]) not in rejected for x in out["alternatives"])


def test_numbers_from_tool_results_are_allowed():
    m = mission_at(BREAK)
    out, feed, _ = run(m, [
        step("Can the other trucks absorb it?", "try_optimize", use_spare=False),
        step("Without the spare it adds +58 min of driving.", "try_optimize", use_spare=True),
        step("Spare wins.", "ask_human", plan_id="P2", message="Spare truck: all on time, +14 min driving."),
    ])
    assert out["kind"] == "proposal", feed


def test_a_repeated_try_is_not_rerun():
    m = mission_at(JAM)
    out, feed, _ = run(m, [step("Try a reroute.", "try_reroute", truck="Truck 3"),
                           step("Try it again.", "try_reroute", truck="Truck 3"),
                           step("Apply it.", "apply", plan_id="P1")])
    assert any("Already tried" in f.get("error", "") for f in feed) and out["kind"] == "applied"


def test_spelled_numbers_are_counted():
    assert numbers_in("two minutes, 14:09") == {"2", "14", "9"}


# ── fallback: labelled, never applied ───────────────────────────────────────

def test_too_many_invalid_steps_fall_back_without_applying():
    m = mission_at(JAM)
    out, feed, _ = run(m, ["x", "y", "z"])
    assert out["kind"] == "fallback" and out["message"].startswith("Calculated fallback (rule-based, not AI)")
    assert m.at_risk(), "a fallback is never applied without a human"


def test_no_decision_within_the_step_budget_falls_back():
    m = mission_at(BREAK)
    trucks = ["Truck 1", "Truck 2", "Truck 3"]
    steps = [step(f"Check {t}.", "try_reassign", stop="Harbor Pharmacy", to_truck=t) for t in trucks]
    steps += [step("Re-order.", "try_resequence", truck=t) for t in trucks]
    steps += [step("Optimize.", "try_optimize", use_spare=False), step("Optimize.", "try_optimize", use_spare=True)]
    out, feed, _ = run(m, steps[:MAX_STEPS])
    assert out["kind"] == "fallback" and "steps" in out["why"]


@pytest.mark.parametrize("exc", [httpx.ReadTimeout("slow"), httpx.ConnectError("refused")])
def test_model_unavailable_falls_back(exc):
    m = mission_at(BREAK)
    out, feed, _ = run(m, [], exc=exc)
    assert out["kind"] == "fallback" and feed[-1]["type"] == "fallback"


def test_reset_during_inference_cancels_the_episode():
    m = mission_at(JAM)
    out, _, _ = run(m, [step("Try a reroute.", "try_reroute", truck="Truck 3")], hook=m.reset)
    assert out["kind"] == "cancelled"


def test_every_call_is_metered_and_sends_the_safe_options():
    m, calls, ledger = mission_at(JAM), [], TokenLedger()
    a = Agent("http://x", "m", ledger=ledger, transport=scripted(
        [step("Try a reroute.", "try_reroute", truck="Truck 3"), step("Apply it.", "apply", plan_id="P1")], calls=calls))
    asyncio.run(a.episode(m, "test", lambda e: None))
    assert ledger.snapshot()["requests"] == 2
    assert all(c["think"] is False and c["options"]["num_batch"] == 256 and c["options"]["temperature"] == 0
               for c in calls)
    sit = json.loads(calls[0]["messages"][1]["content"])
    assert sit["at_risk"] and "points" not in json.dumps(sit) and "xy" not in json.dumps(sit)


def test_a_failed_no_spare_attempt_counts_as_the_comparison():
    """Regression (device check, 'north bridge 6'): when keeping the spare is
    impossible, the agent must still be allowed to propose the spare."""
    m = mission_at(BREAK)
    # Leave no truck any room, so no plan without the spare can exist.
    for t in ("T1", "T2", "T3"):
        m.trucks[t]["load"] -= m.free_cases(t)
    out, feed, _ = run(m, [
        step("Can the other trucks absorb it?", "try_optimize", use_spare=False),
        step("Then the spare.", "try_optimize", use_spare=True),
        step("Only the spare can do it.", "ask_human", plan_id="P1", message="Send the spare truck."),
    ])
    assert feed[0].get("error"), "the no-spare attempt must have failed for this test to mean anything"
    assert out["kind"] == "proposal" and out["plan"]["impacts"]["spare_used"]


def test_every_result_says_how_many_steps_are_left():
    m, calls = mission_at(JAM), []
    a = Agent("http://x", "m", transport=scripted(
        [step("Try a reroute.", "try_reroute", truck="Truck 3"), step("Apply it.", "apply", plan_id="P1")], calls=calls))
    asyncio.run(a.episode(m, "test", lambda e: None))
    obs = json.loads(calls[1]["messages"][-1]["content"])
    assert obs["steps_left"] == MAX_STEPS - 1


def test_the_fallback_never_reoffers_a_rejected_plan():
    m = mission_at(BREAK)
    a = Agent("http://x", "m", transport=scripted(["x", "y", "z"]))
    from planner import Planner
    best = Planner(m).greedy()
    rejected = [" + ".join(best["actions"])]
    out = asyncio.run(a.episode(m, "test", lambda e: None, rejected=rejected))
    assert out["kind"] in ("fallback", "nothing")
    if out["kind"] == "fallback":
        assert " + ".join(out["plan"]["actions"]) not in rejected
