"""Louisville 311 planner agent: the plan, the gate, the loop, approval, what-if.

Synthetic work items and a scripted fake model (the test_pii_agent.py
FakeChat pattern: a turn is a list of (tool, args) or a callable on the
plan). Needs h3 + ortools (the demo image).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("h3")
pytest.importorskip("ortools")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

(plan_mod, planner_mod, session_mod, world, playbooks, crews_mod, llm, sessions_mod, lane_mod, audit_mod) = load(
    "backend.agent.plan", "backend.agent.planner", "backend.agent.session", "backend.agent.world",
    "backend.playbooks", "backend.crews", "backend.llm", "backend.agent.sessions", "backend.lane", "backend.audit")
CFG = Path(__file__).resolve().parents[1] / "louisville-311" / "config"
PINS = playbooks.PlaybookBook(CFG / "playbooks.yaml").pin()
CREWS = crews_mod.CrewBook(CFG / "crews.yaml")
D = dt.date(2025, 3, 11)
PLAN_DATE = plan_mod.next_workday(D)


def wi(ref, svc, lat, lon, *, pri=None, days_ago=10):
    pb = PINS.get(svc)
    pri = pri or pb.default_priority
    req = D - dt.timedelta(days=days_ago)
    return world.WorkItem(ref=ref, rid="SR-" + ref, origin="backlog", requested=req, svc_filed=svc, desc="x y z",
                          address=f"{ref} MAIN ST", zip="40202", district=4, lat=lat, lon=lon, h3_9=None, svc=svc,
                          priority=pri, floor=pri, program=pb.program, mode=pb.mode, owner=pb.owner[0],
                          due=req + dt.timedelta(days=pb.sla(pri)), state="routed", by="rules")


def bulk_pool():
    items = []
    for c in range(4):          # 4 dumping hotspots of 4 reports each
        for i in range(4):
            items.append(wi(f"D{c}{i}", "Illegal Dumping", 38.20 + c * 0.03 + i * 1e-4, -85.78 + c * 0.02))
    items.append(wi("P1X", "Illegal Dumping", 38.26, -85.70, pri="P1"))
    for i in range(30):   # all in the Central zone: more than one day's 15 slots
        items.append(wi(f"L{i}", "Large Item Appointment", 38.2365 + (i % 6) * 0.002, -85.742 + (i // 6) * 0.002, days_ago=3))
    items.append(wi("NOLOC", "Litter Issue", None, None))
    return items


def code_pool(n=40, days_ago=10):
    return [wi(f"C{i}", ("Exterior", "High Weeds/Grass", "Zoning Concern")[i % 3], 38.18 + (i % 8) * 0.01,
               -85.82 + (i // 8) * 0.02, pri="P1" if i == 5 else None, days_ago=days_ago) for i in range(n)]


def make_plan(program, pool, **kw):
    crews = CREWS.crews_for(program, **kw)
    p = plan_mod.PlanRun(program=program, plan_date=PLAN_DATE, pins=PINS, crews=crews)
    p.load(pool, CREWS)
    return p


def session():
    s = session_mod.Session(mode="replay", pins=PINS, day=D)
    s.status = "triaged"
    return s


class FakeChat:
    """turns: list of [(tool, args)] or callables(plan) -> [(tool, args)]."""

    def __init__(self, plan, turns, fail=False):
        self.plan, self.turns, self.fail = plan, list(turns), fail
        self.agent_turns, self.calls = 0, []

    async def __call__(self, messages, *, tools=None, format=None, think=False, stream=False,
                      on_thinking=None, options=None, **_):
        self.calls.append(messages)
        if self.fail:
            raise llm.LLMError("Ollama unavailable at http://localhost:11434")
        if tools:
            self.agent_turns += 1
            if on_thinking:
                await on_thinking("Looking at the brief.\n")
            turn = self.turns.pop(0) if self.turns else []
            calls = turn(self.plan) if callable(turn) else turn
            return llm.ChatResult(content="", tool_calls=[
                llm.ToolCall(n, a, {"function": {"name": n, "arguments": a}}) for n, a in calls],
                usage={"eval_count": 10})
        crews = json.loads(messages[-1]["content"])["routes"]
        return llm.ChatResult(content=json.dumps({"crews": [{"crew": c["crew"], "briefing": f"Brief for {c['crew']}."}
                                                            for c in crews]}), usage={})


HAPPY = [
    [("adjust", {"defer_rule": [{"reason": "the crews' shifts are full"}]}), ("solve", {"time_limit_s": 1})],
    [("compare_baseline", {}), ("write_briefing", {}), ("submit_plan", {"summary": "Serves every P1 and the hotspots; the rest waits for capacity."})],
]


def run(plan, chat, s=None):
    s = s or session()
    asyncio.run(planner_mod.Planner(s, plan, chat, crews_label="crew", program_name=plan.program).run())
    return s


def tool_steps(s):
    started = {e["data"]["sid"]: e["data"]["title"] for e in s.events.history if e["type"] == "step_started"}
    return [(started[e["data"]["sid"]], e["data"]["status"]) for e in s.events.history if e["type"] == "step_finished"
            and started.get(e["data"]["sid"]) in [t["function"]["name"] for t in planner_mod.TOOLS]]


# -- the plan itself ------------------------------------------------------------------------

def test_modes_sweep_book_and_skip_unlocated():
    p = make_plan("bulk_dumping", bulk_pool())
    assert len(p.hotspots) == 4 and p.swept == {h["id"] for h in p.hotspots}
    assert p.unlocated == ["NOLOC"]
    assert p.booked_later and all(d > PLAN_DATE.isoformat() for d in p.booked_later.values())
    m = p.solve()
    assert m["p1_served"] == m["p1_total"] == 1
    served = p.served_refs()
    sweep_stops = [j for j in p.jobs.values() if j.members]
    assert len(sweep_stops) == 4
    for j in sweep_stops:
        if j.id in p.solution.assigned_ids():
            assert set(j.members) <= served          # a swept stop serves every report in it
    # Every located request is somewhere: a job, a sweep, or booked for later.
    accounted = {m for j in p.jobs.values() for m in (j.members or (j.id,))} | set(p.booked_later)
    assert accounted == {it.ref for it in bulk_pool() if it.lat is not None}


def test_inspections_book_follow_ups():
    p = make_plan("code_enforcement", code_pool())
    p.solve()
    assert p.follow_ups
    for f in p.follow_ups:
        days = PINS.get(f["type"]).follow_up_days
        assert f["date"] == (PLAN_DATE + dt.timedelta(days=days)).isoformat()


def test_the_plan_beats_first_come_first_served_on_p1():
    p = make_plan("code_enforcement", code_pool(), extra_crews=-6)
    p.solve()
    cmp = p.compare_baseline()
    assert cmp["plan"]["p1_served"] == 1
    assert cmp["plan"]["served"] >= cmp["fifo"]["served"] - 1
    assert cmp["plan"]["travel_per_request"] <= cmp["fifo"]["travel_per_request"]


def test_gate_needs_a_solve_reasons_baseline_and_briefing():
    p = make_plan("code_enforcement", code_pool(days_ago=60), extra_crews=-7, extra_minutes=-300)
    assert p.missing() == ["solve: the plan changed since it was last solved"]
    p.solve()
    need = " ".join(p.missing())
    assert "due or overdue work" in need and "compare_baseline" in need and "write_briefing" in need
    p.defer_rules.append({"reason": "shifts are full"})
    p.compare_baseline()
    p.briefing_v = p.version
    assert not [x for x in p.missing() if "due" in x]


def test_a_p1_that_does_not_fit_must_be_escalated_or_given_overtime():
    far = [wi("FAR", "Exterior", 38.40, -85.40, pri="P1")]
    p = make_plan("code_enforcement", code_pool(12) + far, extra_crews=-7, extra_minutes=-360)
    p.solve()
    assert any("P1 job(s) not on any route" in x for x in p.missing())
    p.escalated["FAR"] = {"to": "duty supervisor", "reason": "shifts are full"}
    for j in list(p.unassigned_jobs()):
        if j.priority == "P1" and j.id != "FAR":
            p.escalated[j.id] = {"to": "duty supervisor", "reason": "shifts are full"}
    p.rebuild()
    p.solve()
    assert not any("P1 job(s)" in x for x in p.missing())


# -- the agent loop -------------------------------------------------------------------------

def test_agent_plans_and_submits():
    p = make_plan("bulk_dumping", bulk_pool())
    s = run(p, FakeChat(p, HAPPY))
    assert p.by == "agent" and p.status == "awaiting_approval" and not p.fallback
    assert p.briefings and all(b.startswith("Brief for") for b in p.briefings.values())
    assert ("submit_plan", "done") in tool_steps(s)
    assert p.missing() == []


def test_submit_is_refused_until_the_work_is_done():
    p = make_plan("bulk_dumping", bulk_pool())
    turns = [[("submit_plan", {"summary": "Too early, nothing compared or briefed yet."})]] + HAPPY
    s = run(p, FakeChat(p, turns))
    steps = tool_steps(s)
    assert steps[0] == ("submit_plan", "warn") and steps[-1] == ("submit_plan", "done")
    assert p.by == "agent"


def test_bad_arguments_and_repeats_come_back_as_errors_not_crashes():
    p = make_plan("bulk_dumping", bulk_pool())
    bad = [("adjust", {"overtime": [{"crew": "BPD-1", "minutes": 999, "reason": "too much"}]})]
    rep = [("program_brief", {})] * 4
    s = run(p, FakeChat(p, [bad, rep] + HAPPY))
    assert ("adjust", "warn") in tool_steps(s)
    assert p.overtime == {} and p.by == "agent"


def test_model_down_runs_the_labelled_fixed_pipeline():
    p = make_plan("code_enforcement", code_pool(), extra_crews=-6)
    s = run(p, FakeChat(p, [], fail=True))
    assert p.by == "fixed pipeline" and "model unavailable" in p.fallback
    assert any(e["type"] == "fallback" for e in s.events.history)
    assert p.missing() == [] and p.status == "awaiting_approval"
    assert all(b for b in p.briefings.values())


def test_runaway_loop_is_capped(monkeypatch):
    monkeypatch.setattr(planner_mod, "MAX_TURNS", 3)
    p = make_plan("bulk_dumping", bulk_pool())
    run(p, FakeChat(p, [[("program_brief", {})], [("cluster_hotspots", {})], [("list_candidates", {})]] * 2))
    assert p.by == "fixed pipeline" and "3 turns" in p.fallback


def test_adjust_unsweep_defer_lock_overtime():
    p = make_plan("bulk_dumping", bulk_pool())
    pl = planner_mod.Planner(session(), p, None, crews_label="crew", program_name="x")
    h0 = p.hotspots[0]["id"]
    crew = p.crews[0].id
    r = asyncio.run(pl.call("adjust", {"unsweep": [h0], "defer": [{"ref": "D10", "reason": "owner cleaning it up"}],
                                       "lock": [{"ref": "P1X", "crew": crew}],
                                       "overtime": [{"crew": crew, "minutes": 60, "reason": "P1 across town"}]}))
    assert "errors" not in r and h0 not in p.swept and p.deferred["D10"] == "owner cleaning it up"
    assert p.jobs["P1X"].lock_crew == crew and p.overtime[crew]["minutes"] == 60
    r = asyncio.run(pl.call("adjust", {"lock": [{"ref": "P1X", "crew": "NOPE"}]}))
    assert r["errors"]


# -- supervisor ----------------------------------------------------------------------------------

def manager():
    return sessions_mod.SessionManager(world=None, playbooks=None, crews=CREWS, lane=lane_mod.Lane(), chat=None,
                                       audit=audit_mod.Audit(None))


def test_approve_commits_the_plan_to_the_requests():
    s = session()
    for it in bulk_pool():
        s.items[it.ref] = it
    mgr = manager()
    p = mgr._new_plan(s, "bulk_dumping")
    s.plans[p.id] = p
    run(p, FakeChat(p, HAPPY), s)
    mgr.decide_plan(s, p.id, {"action": "approve"})
    assert p.status == "approved"
    states = {s.items[r].state for r in p.served_refs()}
    assert states == {"scheduled"}
    assert all(s.items[r].state == "booked" for r in p.booked_later)
    with pytest.raises(ValueError, match="not awaiting"):
        mgr.decide_plan(s, p.id, {"action": "approve"})


def test_override_re_solves_without_the_model_and_send_back_is_capped():
    s = session()
    for it in code_pool():
        s.items[it.ref] = it
    mgr = manager()
    p = mgr._new_plan(s, "code_enforcement")
    s.plans[p.id] = p
    run(p, FakeChat(p, HAPPY), s)
    v = p.version
    crew = p.crews[0].id
    mgr.decide_plan(s, p.id, {"action": "override", "adjust": {"overtime": [{"crew": crew, "minutes": 90, "reason": "x"}]}})
    assert p.status == "awaiting_approval" and p.version > v and p.overtime[crew]["minutes"] == 90
    assert p.missing() == []


def test_what_if_is_deterministic_and_changes_nothing():
    s = session()
    for it in code_pool(60):
        s.items[it.ref] = it
    mgr = manager()
    p = mgr._new_plan(s, "code_enforcement", extra_crews=-6)
    s.plans[p.id] = p
    p.solve()
    before = (p.version, dict(p.metrics))
    a = mgr.whatif(s, p.id, 1, 0)
    b = mgr.whatif(s, p.id, 1, 0)
    for r in (a, b):
        r["what_if"].pop("seconds", None)
    assert a["what_if"] == b["what_if"] and a["what_if_crews"] == len(p.crews) + 1
    assert a["replan_extra_crews"] == -5
    assert a["what_if"]["served"] >= p.metrics["served"]
    assert (p.version, p.metrics) == before


def test_escalate_rule_hands_every_unreached_p1_to_a_person():
    pool = [wi(f"Q{i}", "Exterior", 38.15 + (i % 9) * 0.02, -85.85 + (i // 9) * 0.03, pri="P1", days_ago=40)
            for i in range(60)]
    p = make_plan("code_enforcement", pool, extra_crews=-7, extra_minutes=-300)
    p.solve()
    unreached = {j.id for j in p.unassigned_jobs()}
    need = " ".join(p.missing())
    # The gate gives the TOTAL and says how to clear it in one call (listing 8 of
    # 110 sent the live agent round escalating 8 a turn for 14 turns).
    assert f"{len(unreached)} P1 job(s) not on any route" in need and "escalate_rule" in need
    pl = planner_mod.Planner(session(), p, None, crews_label="crew", program_name="x")
    v = p.version
    r = asyncio.run(pl.call("adjust", {"escalate_rule": [{"priority": "P1", "to": "duty supervisor",
                                                          "reason": "the crews' shifts are full"}]}))
    assert f"covers {len(unreached)} job(s)" in r["applied"][0]
    assert set(p.rule_escalations()) == unreached and p.version == v     # a rule needs no re-solve
    assert not any("P1 job(s)" in x for x in p.missing())
    assert p.metrics["p1_escalated"] == len(unreached)


def test_an_escalate_rule_still_covers_p1s_a_later_solve_leaves_off():
    pool = [wi(f"Q{i}", "Exterior", 38.15 + (i % 9) * 0.02, -85.85 + (i // 9) * 0.03, pri="P1", days_ago=40)
            for i in range(60)]
    p = make_plan("code_enforcement", pool, extra_crews=-6, extra_minutes=-300)
    p.solve()
    p.escalate_rules.append({"priority": "P1", "to": "duty supervisor", "reason": "shifts are full"})
    before = set(p.rule_escalations())
    p.crews = p.crews[:1]          # lose a crew: a re-solve now leaves off P1s that were on a route
    p.rebuild()
    p.solve()
    after = set(p.rule_escalations())
    assert after - before                   # P1s that were on a route before are off it now ...
    assert not any("P1 job(s)" in x for x in p.missing())   # ... and the rule still covers them


def test_rule_types_are_read_the_way_the_agent_meant_them():
    p = make_plan("code_enforcement", code_pool(days_ago=60), extra_crews=-7, extra_minutes=-300)
    p.solve()
    pl = planner_mod.Planner(session(), p, None, crews_label="crew", program_name="x")
    r = asyncio.run(pl.call("adjust", {
        "escalate_rule": [{"type": "all", "priority": "P1", "reason": "shifts are full"}],       # live: matched nothing
        "defer_rule": [{"type": "Zoning Concern P3", "reason": "shifts are full"},             # live: "Streets P2"
                       {"type": "exterior", "reason": "shifts are full"},
                       {"type": "Potholes", "reason": "shifts are full"}]}))
    assert p.escalate_rules == [{"priority": "P1", "reason": "shifts are full", "to": "duty supervisor"}]
    assert {"type": "Zoning Concern", "priority": "P3", "reason": "shifts are full"} in p.defer_rules
    assert {"type": "Exterior", "reason": "shifts are full"} in p.defer_rules
    assert len(p.defer_rules) == 2 and "Potholes" in r["errors"][0] and "Exterior" in r["errors"][0]
    assert all("covers" in a for a in r["applied"])
    r = asyncio.run(pl.call("adjust", {"escalate_rule": [{"reason": "everything"}]}))
    assert r["errors"] and len(p.escalate_rules) == 1          # escalating every leftover is not a plan


def test_the_suggested_first_adjust_completes_the_plan_in_one_turn():
    pool = [wi(f"Q{i}", "Exterior", 38.15 + (i % 9) * 0.02, -85.85 + (i // 9) * 0.03,
               pri="P1" if i % 4 == 0 else None, days_ago=60) for i in range(80)]
    p = make_plan("code_enforcement", pool, extra_crews=-6, extra_minutes=-300)

    def first(plan):
        sug = planner_mod.brief(plan, "inspector")["suggested_first_adjust"]
        assert sug["escalate_rule"] and sug["defer_rule"]
        return [("adjust", sug), ("write_briefing", {}),
                ("submit_plan", {"summary": "Routes the P1s that fit; the rest go to a supervisor or wait in line."})]
    chat = FakeChat(p, [first])
    s = run(p, chat)
    assert p.by == "agent" and not p.fallback and chat.agent_turns == 1 and p.missing() == []
    assert ("submit_plan", "done") in tool_steps(s)


def test_the_roads_plan_that_looped_for_16_turns_now_finishes():
    """Replay of a booth plan (2025-01-16, roads): the agent put the priority in
    `type`, the rule matched nothing, and it re-sent the same call until the
    turn limit. Now the rule is read as meant and the plan is submitted."""
    pool = [wi(f"S{i}", "Streets", 38.15 + (i % 10) * 0.02, -85.85 + (i // 10) * 0.03, pri="P2", days_ago=30)
            for i in range(90)]
    p = make_plan("roads", pool, extra_crews=-3)
    turns = [[("adjust", {"defer_rule": [{"reason": "Crews' shifts are full; cannot fit today.", "type": "Streets P2"}]}),
              ("compare_baseline", {}), ("write_briefing", {"focus": "due work deferred"}),
              ("submit_plan", {"summary": "Serves what fits on the routes; the rest of the P2 street work waits."})]]
    chat = FakeChat(p, turns)
    run(p, chat)
    assert p.by == "agent" and chat.agent_turns == 1 and p.defer_rules[0]["type"] == "Streets"


class Garbled(FakeChat):
    """Raises ModelOutputError for the first `n` agent turns, then follows the script."""

    def __init__(self, plan, turns, n):
        super().__init__(plan, turns)
        self.n = n

    async def __call__(self, messages, *, tools=None, **kw):
        if tools and self.n:
            self.n -= 1
            raise llm.ModelOutputError("XML syntax error on line 10: element <parameter> closed by </function>")
        return await super().__call__(messages, tools=tools, **kw)


def test_one_unparseable_tool_call_is_retried_not_fatal():
    p = make_plan("bulk_dumping", bulk_pool())
    s = run(p, Garbled(p, HAPPY, n=1))
    assert p.by == "agent" and not p.fallback
    assert any(e["type"] == "step_finished" and "could not be parsed" in e["data"]["summary"] for e in s.events.history)


def test_two_unparseable_turns_in_a_row_hand_over_to_the_fixed_pipeline():
    p = make_plan("bulk_dumping", bulk_pool())
    run(p, Garbled(p, HAPPY, n=2))
    assert p.by == "fixed pipeline"


def test_a_complete_plan_at_the_turn_limit_is_the_agents_and_says_so(monkeypatch):
    monkeypatch.setattr(planner_mod, "MAX_TURNS", 2)
    p = make_plan("bulk_dumping", bulk_pool())
    turns = [HAPPY[0], [("compare_baseline", {}), ("write_briefing", {})]]   # never calls submit_plan
    run(p, FakeChat(p, turns))
    assert p.by == "agent" and "turn limit" in p.fallback and p.status == "awaiting_approval"
    assert p.missing() == [] and p.summary_text
