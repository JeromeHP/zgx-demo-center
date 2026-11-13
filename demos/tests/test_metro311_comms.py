"""Louisville 311 citizen notes: templates state the plan's facts; a model
rewrite is shown only if it keeps every date, number and agency and never
claims the work is done. Pure Python + a fake model."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

comms, world, playbooks, llm = load("backend.agent.comms", "backend.agent.world", "backend.playbooks", "backend.llm")
CFG = Path(__file__).resolve().parents[1] / "louisville-311" / "config"
PINS = playbooks.PlaybookBook(CFG / "playbooks.yaml").pin()
D = dt.date(2026, 11, 12)


def wi(svc, state, **kw):
    pb = PINS.get(svc)
    it = world.WorkItem(ref="W1", rid="SR-TEST-26-000001", origin="backlog", requested=D - dt.timedelta(days=3),
                        svc_filed=svc, desc="a private description that must never be quoted",
                        address="408 MAIN ST", zip="40202", district=4, lat=38.2, lon=-85.7, h3_9=None, svc=svc,
                        priority="P3", program=pb.program, mode=pb.mode, owner=pb.owner[0],
                        due=D + dt.timedelta(days=4), state=state)
    for k, v in kw.items():
        setattr(it, k, v)
    return it


def test_dates_in_english_and_spanish():
    assert comms.fmt_date(dt.date(2026, 11, 14)) == "Saturday, November 14, 2026"
    assert comms.fmt_date(dt.date(2026, 11, 14), "es") == "sábado 14 de noviembre de 2026"


@pytest.mark.parametrize("svc,state,extra,expect", [
    ("Exterior", "scheduled", {"scheduled_for": D, "follow_up": D + dt.timedelta(days=14)},
     ["An inspector is scheduled", "Thursday, November 12, 2026", "follow-up inspection is planned for Thursday, November 26, 2026"]),
    ("Illegal Dumping", "scheduled", {"scheduled_for": D, "sweep_n": 5}, ["clear this area", "4 other nearby reports"]),
    ("Streets", "scheduled", {"scheduled_for": D}, ["work order system"]),
    ("Large Item Appointment", "booked", {"scheduled_for": D + dt.timedelta(days=5)}, ["booked for Tuesday, November 17, 2026"]),
    ("Large Item Appointment", "scheduled", {"scheduled_for": D}, ["booked for Thursday, November 12, 2026"]),
    ("Exterior", "escalated", {}, ["passed to a supervisor at C&R Property Maintenance Enforcement"]),
    ("KYTC", "transferred", {"scheduled_for": D}, ["responsibility of Kentucky Transportation Cabinet", "Monday, November 16, 2026"]),
    ("Exterior", "routed", {}, ["in the C&R Property Maintenance Enforcement queue", "target for requests like this"]),
    ("Exterior", "review", {}, ["A dispatcher is reviewing it"]),
])
def test_templates_state_the_facts_and_never_quote_the_resident(svc, state, extra, expect):
    n = comms.make_note(wi(svc, state, **extra), PINS, today=D)
    for e in expect:
        assert e in n.text, n.text
    assert "private description" not in n.text and "SR-TEST" not in n.text and n.header == "Request SR-TEST-26-000001"
    for k in n.must_keep:
        assert k in n.text


def test_an_overdue_request_says_so_and_why():
    it = wi("Exterior", "routed", due=D - dt.timedelta(days=200))
    n = comms.make_note(it, PINS, today=D)
    assert "past its target date" in n.text and "shifts were full" in n.text


def test_history_is_quoted_only_when_given_and_only_for_real_case_lengths():
    hist = {"Exterior": {"p50": 24.0, "n": 500}, "Streets": {"p50": 0.0, "n": 5000}}
    assert "half took 24 days" in comms.make_note(wi("Exterior", "routed"), PINS, history=hist, today=D).text
    assert "half took" not in comms.make_note(wi("Streets", "routed"), PINS, history=hist, today=D).text  # hand-off
    assert "half took" not in comms.make_note(wi("Exterior", "routed"), PINS, today=D).text


@pytest.mark.parametrize("rewrite,lang,why", [
    ("An inspector will visit on Thursday, November 12, 2026, and again on Thursday, November 26, 2026.", "en", ""),
    ("An inspector will visit soon.", "en", "dropped"),
    ("An inspector visits on Thursday, November 12, 2026 at 9 am, and again on Thursday, November 26, 2026.", "en", "added numbers"),
    ("Good news: it was fixed on Thursday, November 12, 2026 and checked on Thursday, November 26, 2026.", "en", "done"),
    ("Un inspector visitará el jueves 12 de noviembre de 2026 y de nuevo el jueves 26 de noviembre de 2026.", "es", ""),
    ("Un inspector visitará el jueves 12 de noviembre de 2026; queda resuelto el jueves 26 de noviembre de 2026.", "es", "done"),
    ("Un inspector visitará pronto.", "es", "dropped"),
])
def test_the_rewrite_check(rewrite, lang, why):
    it = wi("Exterior", "scheduled", scheduled_for=D, follow_up=D + dt.timedelta(days=14))
    n = comms.make_note(it, PINS, today=D)
    got = comms.check(rewrite, n, lang, it.scheduled_for, it.due, it.follow_up)
    assert (why in got) if why else got == "", got


class FakeChat:
    def __init__(self, rewrite):
        self.rewrite, self.calls = rewrite, []

    async def __call__(self, messages, *, format=None, think=False, options=None, **_):
        self.calls.append(messages)
        items = json.loads(messages[-1]["content"])
        return llm.ChatResult(content=json.dumps({"notes": [{"id": i["id"], "text": self.rewrite(i)} for i in items]}))


def test_polish_keeps_good_rewrites_and_falls_back_on_bad_ones():
    good = wi("Large Item Appointment", "booked", scheduled_for=D + dt.timedelta(days=5))
    bad = wi("Exterior", "escalated")
    bad.ref = "W2"
    pairs = [(comms.make_note(good, PINS, today=D), good), (comms.make_note(bad, PINS, today=D), bad)]
    chat = FakeChat(lambda i: "Your pickup is booked for Tuesday, November 17, 2026." if i["id"] == "W1"
                    else "C&R Property Maintenance Enforcement has fixed it already.")
    out = asyncio.run(comms.polish(pairs, chat, "en"))
    assert out[0].by == "model" and out[0].text.startswith("Your pickup")
    assert out[1].by == "template" and out[1].text == pairs[1][0].template and "done" in out[1].check
    assert out[1].rejected == "C&R Property Maintenance Enforcement has fixed it already."
    sent = chat.calls[0][-1]["content"]
    assert "private description" not in sent    # the resident's own text never goes to the rewrite


def test_spanish_gets_only_the_dates_the_note_states():
    it = wi("Exterior", "review")                  # states no date, though the item has a due date
    chat = FakeChat(lambda i: "Hemos recibido su reporte en 408 MAIN ST.")
    out = asyncio.run(comms.polish([(comms.make_note(it, PINS, today=D), it)], chat, "es"))
    payload = json.loads(chat.calls[0][-1]["content"])[0]
    assert "dates_in_spanish" not in payload and out[0].by == "model" and out[0].header.startswith("Solicitud")
    with pytest.raises(ValueError):
        asyncio.run(comms.polish([(comms.make_note(it, PINS), it)], chat, "fr"))
