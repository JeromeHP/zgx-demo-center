"""Louisville 311 triage agent: the gates, the batch call, review, scoring.

Pure Python plus a scripted fake model (the test_pii_agent.py FakeChat
pattern) -- no DuckDB, no Ollama.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("h3")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

triage, session_mod, world, playbooks, llm, score = load(
    "backend.agent.triage", "backend.agent.session", "backend.agent.world", "backend.playbooks", "backend.llm",
    "backend.agent.score")
CFG = Path(__file__).resolve().parents[1] / "louisville-311" / "config"
D = dt.date(2025, 3, 11)
PINS = playbooks.PlaybookBook(CFG / "playbooks.yaml").pin()


def item(ref, svc, desc, *, blind=True, addr="100 MAIN ST", lat=38.25, lon=-85.75, days_ago=0):
    import h3
    it = world.WorkItem(ref=ref, rid=f"SR-XXXX-25-{ref}", origin="arrival", requested=D - dt.timedelta(days=days_ago),
                        svc_filed=svc, desc=desc, address=addr, zip="40202", district=4, lat=lat, lon=lon,
                        h3_9=h3.latlng_to_cell(lat, lon, 9), blind=blind, svc=svc)
    return it


def session(**kw):
    return session_mod.Session(mode="replay", pins=PINS, day=D, **kw)


def verdict(**kw):
    v = {"type": "Streets", "type_conf": "high", "alt_type": "none", "priority": "P3",
         "priority_reason": "Routine.", "hazards": [], "duplicate_of": "none", "needs_review": False,
         "review_reason": "", "by": "llm"}
    v.update(kw)
    return v


# -- gates --------------------------------------------------------------------------------

def test_agreement_routes_automatically_with_the_playbook():
    s, it = session(), item("W1", "Streets", "Pothole on my street")
    triage.apply_verdict(s, it, verdict(), {})
    assert it.state == "routed" and it.svc == "Streets" and it.program == "roads" and it.mode == "route"
    assert it.due == D + dt.timedelta(days=PINS.get("Streets").sla("P3"))


def test_retype_to_another_department_goes_to_review_and_keeps_the_filed_type():
    s, it = session(), item("W1", "Streets", "Huge pothole on the I-265 on ramp")
    triage.apply_verdict(s, it, verdict(type="KYTC"), {})
    assert it.state == "review" and it.svc == "Streets"
    assert any("KYTC" in r for r in it.review_reasons)


def test_retype_within_the_same_crew_is_noted_not_reviewed():
    s, it = session(), item("W1", "Trash", "Bags of trash piling up in the yard")
    triage.apply_verdict(s, it, verdict(type="Solid Waste Violation"), {})
    assert it.state == "routed" and it.svc == "Trash"
    assert "same crew either way" in it.triage["notes"][0]


def test_runner_up_filed_type_stands_when_the_agent_is_unsure():
    s, it = session(), item("W1", "Streets", "Something wrong with the road and a sign")
    triage.apply_verdict(s, it, verdict(type="Street Signs", type_conf="medium", alt_type="Streets"), {})
    assert it.state == "routed" and it.svc == "Streets"


@pytest.mark.parametrize("v,reason", [
    (dict(priority="P1"), "P1"),
    (dict(type_conf="low"), "low confidence"),
    (dict(needs_review=True, review_reason="Maybe a person in danger"), "danger"),
])
def test_review_gates(v, reason):
    s, it = session(), item("W1", "Streets", "Pothole")
    triage.apply_verdict(s, it, verdict(**v), {})
    assert it.state == "review" and any(reason in r for r in it.review_reasons)


def test_going_below_a_p1_cue_needs_a_person_but_p2_is_raised_quietly():
    s = session()
    a = item("W1", "Streets", "THE STREET IS A SOLID SHEET OF ICE")
    triage.apply_verdict(s, a, verdict(priority="P3"), {})
    assert a.priority == "P1" and a.state == "review" and any("below the P1 floor" in r for r in a.review_reasons)
    b = item("W2", "Illegal Dumping", "Tires dumped in the alley")
    triage.apply_verdict(s, b, verdict(type="Illegal Dumping", priority="P3"), {})
    assert b.priority == "P2" and b.state == "routed" and "raised from P3" in b.triage["notes"][0]


def test_sensitive_types_are_always_reviewed_and_info_calls_are_not_work():
    s = session()
    a = item("W1", "Homeless Camp Concern", "Two people camping under the overpass")
    triage.apply_verdict(s, a, verdict(type="Homeless Camp Concern", priority="P2"), {})
    assert a.state == "review" and any("always reviewed" in r for r in a.review_reasons)
    b = item("W2", "NSR Government", "Who is my council member?", blind=False)
    triage.triage_by_rules(s, b, "info call")
    assert b.state == "info" and b.mode == "info"


def test_possible_duplicate_needs_confirmation_certain_one_is_linked():
    s = session()
    old = item("W0", "Illegal Dumping", "Mattress in the alley", days_ago=3)
    triage.apply_verdict(s, old, verdict(type="Illegal Dumping"), {})
    s.index.add(old)
    near = item("W1", "Illegal Dumping", "Furniture dumped in alley", addr="102 MAIN ST", lat=38.2501)
    triage.apply_verdict(s, near, verdict(type="Illegal Dumping", duplicate_of="N1"), {"N1": old})
    assert near.state == "review" and near.duplicate_of == "W0"
    same = item("W2", "Illegal Dumping", "Still a mattress here", blind=False)
    triage.triage_by_rules(s, same, "test")
    assert same.state == "duplicate" and same.duplicate_of == "W0"


# -- the batch call ------------------------------------------------------------------------

class FakeChat:
    """Answers each R-line; records every prompt. `policy(line) -> dict` per request."""

    def __init__(self, policy=None, raw=None):
        self.policy = policy or (lambda line: {"type": "Streets"})
        self.raw = raw
        self.calls: list[list[dict]] = []

    async def __call__(self, messages, *, format=None, think=False, options=None, **_):
        self.calls.append(messages)
        if self.raw is not None:
            return llm.ChatResult(content=self.raw, elapsed=0.01, usage={})
        items = []
        for line in messages[-1]["content"].splitlines():
            ref = line.split(" |")[0]
            items.append({**verdict(), **self.policy(line), "ref": ref})
        items = [{k: v for k, v in i.items() if k != "by"} for i in items]
        return llm.ChatResult(content=json.dumps({"items": items}), elapsed=0.01,
                              usage={"prompt_eval_count": 100, "eval_count": 50})


def test_batch_maps_answers_back_and_never_shows_ids_or_filed_types():
    s = session()
    its = [item(f"W{i}", "Exterior", f"Junk and debris piled in the yard #{i}") for i in range(4)]
    chat = FakeChat(lambda line: {"type": "Exterior"})
    stats = asyncio.run(triage.triage_batch(s, its, chat))
    assert stats["answered"] == 4 and all(it.state == "routed" and it.by == "llm" for it in its)
    user = chat.calls[0][-1]["content"]
    assert "SR-" not in user and "Exterior" not in user  # no ids, and blind: no filed type
    assert re.findall(r"^R\d", user, re.M) == ["R1", "R2", "R3", "R4"]
    sys_prompt = chat.calls[0][0]["content"]
    assert "- Exterior:" in sys_prompt and "plain English" in sys_prompt


def test_non_blind_requests_show_the_filed_type():
    s = session()
    it = item("W1", "Streets", "Pothole", blind=False)
    chat = FakeChat()
    asyncio.run(triage.triage_batch(s, [it], chat))
    assert "filed as: Streets" in chat.calls[0][-1]["content"]


def test_unusable_answers_fall_back_to_rules_per_request():
    s = session()
    its = [item("W1", "Streets", "Pothole near the school"), item("W2", "Trees", "Tree down on the road")]
    chat = FakeChat(lambda line: {"type": "Not A Type"} if line.startswith("R2") else {"type": "Streets"})
    stats = asyncio.run(triage.triage_batch(s, its, chat))
    assert stats["answered"] == 1
    assert its[0].by == "llm" and its[1].by == "rules" and its[1].triage["why_rules"]
    assert its[1].priority == "P1"  # rules floor: "tree down" is a P1 cue for Trees
    garbage = [item("W3", "Streets", "Pothole")]
    asyncio.run(triage.triage_batch(s, garbage, FakeChat(raw="not json")))
    assert garbage[0].by == "rules"


def test_the_schema_caps_every_list():
    sch = triage.schema(6, 4, list(PINS.types))
    items = sch["properties"]["items"]
    assert items["maxItems"] == 6 and items["items"]["properties"]["hazards"]["maxItems"] == 3
    assert items["items"]["properties"]["duplicate_of"]["enum"] == ["N1", "N2", "N3", "N4", "none"]


# -- review --------------------------------------------------------------------------------

def test_supervisor_decisions():
    s = session()
    it = item("W1", "Streets", "Pothole on the I-265 ramp")
    triage.apply_verdict(s, it, verdict(type="KYTC"), {})
    triage.resolve_review(s, it, {"action": "accept"}, by="supervisor")
    assert it.svc == "KYTC" and it.program == "partners" and it.state == "routed" and it.by == "human"
    it2 = item("W2", "Streets", "Pothole on the I-265 ramp")
    triage.apply_verdict(s, it2, verdict(type="KYTC"), {})
    triage.resolve_review(s, it2, {"action": "keep_filed"}, by="supervisor")
    assert it2.svc == "Streets"
    it3 = item("W3", "Streets", "THE STREET IS A SOLID SHEET OF ICE")
    triage.apply_verdict(s, it3, verdict(priority="P1"), {})
    triage.resolve_review(s, it3, {"action": "set", "type": "Streets", "priority": "P3"}, by="supervisor")
    assert it3.priority == "P3"  # a person may go below the floor
    with pytest.raises(ValueError):
        triage.resolve_review(s, it3, {"action": "set", "type": "Nope"}, by="supervisor")


def test_hands_free_fail_safes():
    s = session()
    dis = item("W1", "Streets", "Pothole on the I-265 ramp")
    triage.apply_verdict(s, dis, verdict(type="KYTC"), {})
    d = triage.hands_free_decision(dis, PINS)
    assert d["action"] == "keep_filed"
    camp = item("W2", "Homeless Camp Concern", "People camping by the creek")
    triage.apply_verdict(s, camp, verdict(type="Homeless Camp Concern", priority="P2"), {})
    assert triage.hands_free_decision(camp, PINS) is None   # outreach waits for a person
    p1 = item("W3", "Streets", "THE STREET IS A SOLID SHEET OF ICE")
    triage.apply_verdict(s, p1, verdict(priority="P3"), {})
    triage.resolve_review(s, p1, triage.hands_free_decision(p1, PINS), by="hands-free")
    assert p1.priority == "P1" and p1.state == "routed"     # hands-free never lowers below the floor


def test_score_counts_agreement_not_accuracy():
    s = session()
    a, b, c = item("W1", "Streets", "x y z"), item("W2", "Streets", "x y z"), item("W3", "Streets", "x y z")
    for it, typ, alt in ((a, "Streets", "none"), (b, "KYTC", "Streets"), (c, "Trees", "Graffiti")):
        triage.apply_verdict(s, it, verdict(type=typ, alt_type=alt, type_conf="high"), {})
        s.items[it.ref] = it
        s.arrivals.append(it.ref)
    s.truth = {"W1": world.Truth("Streets", "Public Works Traffic Engineering", None, "CLOSED")}
    sc = score.compute(s)
    assert sc["type_blind_n"] == 3 and sc["type_agree"] == 1 and sc["type_top2_pct"] == pytest.approx(66.7)
    assert sc["routing_n"] == 1 and sc["routing_agree"] == 1
    assert sc["top_disagreements"][0]["filed"] == "Streets"


def test_prompt_labels_never_reach_the_screen():
    s = session()
    old = item("W0", "Parking Concern", "Truck parked for weeks", days_ago=3)
    triage.apply_verdict(s, old, verdict(type="Parking Concern"), {})
    it = item("W1", "Parking Concern", "Same truck still there")
    triage.apply_verdict(s, it, verdict(type="Parking Concern", duplicate_of="N1",
                                        priority_reason="Matches N1; R1 repeats it, unlike N2."), {"N1": old})
    assert it.reason == "Matches W0; this request repeats it, unlike a nearby request."
