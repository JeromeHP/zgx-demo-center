"""Louisville 311 sessions: a whole replay through the session manager, and
proof that nothing the agent should not know reaches a prompt.

A synthetic store plants leaks on purpose -- request ids, a distinctive close
date, an agency string, requests made AFTER the replay day, requests closed
BEFORE it -- and every prompt the fake model receives is checked for them.
Needs duckdb + h3 (the demo image).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")
h3 = pytest.importorskip("h3")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

(store_mod, world_mod, sessions_mod, playbooks, crews_mod, lane_mod, audit_mod, llm, booth_mod) = load(
    "backend.store", "backend.agent.world", "backend.agent.sessions", "backend.playbooks", "backend.crews",
    "backend.lane", "backend.audit", "backend.llm", "backend.agent.booth")
CFG = Path(__file__).resolve().parents[1] / "louisville-311" / "config"
D = dt.date(2025, 3, 11)
SECRET_CLOSE = dt.date(2025, 3, 27)
SECRET_AGENCY = "SECRET AGENCY 7731"


def _row(i, svc, req, *, desc=None, closed=None, lat=38.25, lon=-85.75, addr=None, layer="metro_311_2025"):
    lat, lon = lat + (i % 7) * 0.002, lon + (i % 5) * 0.002
    status = "CLOSED" if closed else "OPEN"
    return (f"SR-TEST-25-{i:06d}", "E", layer, i, req, closed, status, svc, SECRET_AGENCY, "Call Center", desc,
            addr or f"{100 + i} MAIN ST", "40202", 4, lat, lon, "source", req.year, req.month,
            (closed - req).days if closed else None, svc, "x", svc.startswith("NSR "),
            int(h3.latlng_to_cell(lat, lon, 7), 16), int(h3.latlng_to_cell(lat, lon, 8), 16),
            int(h3.latlng_to_cell(lat, lon, 9), 16), int(h3.latlng_to_cell(lat, lon, 10), 16))


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    rows, i = [], 0
    for k in range(18):   # the day's requests with real descriptions -> blind
        svc = ("Exterior", "Streets", "Illegal Dumping")[k % 3]
        rows.append(_row(i, svc, D, desc=f"Caller reports problem number {k} at this property", closed=SECRET_CLOSE)); i += 1
    for k in range(6):    # info calls
        rows.append(_row(i, "NSR Government", D, desc=None)); i += 1
    for k in range(6):    # no usable description -> rules
        rows.append(_row(i, "Large Item Appointment", D, desc="LIA")); i += 1
    n_day = i
    for k in range(10):   # open when D began (backlog)
        rows.append(_row(i, "Exterior", D - dt.timedelta(days=10), desc=f"old open case {k}")); i += 1
    for k in range(5):    # closed BEFORE D -> must not be backlog
        rows.append(_row(i, "Exterior", D - dt.timedelta(days=20), desc="CLOSED-BEFORE", closed=D - dt.timedelta(days=2))); i += 1
    for k in range(4):    # hand-off arrivals in the 3 days before D -> simulated work-order queue
        rows.append(_row(i, "Streets", D - dt.timedelta(days=2), desc=f"pothole {k}", closed=D - dt.timedelta(days=2))); i += 1
    for k in range(5):    # AFTER the replay day
        rows.append(_row(i, "Exterior", D + dt.timedelta(days=1), desc="FUTURE-LEAK", layer="metro_311_2026")); i += 1
    for k in range(5):    # 2020 history: OPEN, no close date (that export has none) -- never agent work
        rows.append(_row(i, "Exterior", dt.date(2020, 5, 1) + dt.timedelta(days=k), desc="OLD-ERA-HISTORY",
                         layer="Louisville_311_Service_Requests_2020")); i += 1
    cols = ("rid VARCHAR, era VARCHAR, layer VARCHAR, source_oid BIGINT, requested_date DATE, closed_date DATE, "
            "status VARCHAR, service_name_raw VARCHAR, agency VARCHAR, channel VARCHAR, description VARCHAR, "
            "address VARCHAR, zip VARCHAR, council_district TINYINT, lat DOUBLE, lon DOUBLE, geo_quality VARCHAR, "
            "year SMALLINT, month TINYINT, days_to_close INTEGER, service_name VARCHAR, service_group VARCHAR, "
            "info_only BOOLEAN, h3_7 UBIGINT, h3_8 UBIGINT, h3_9 UBIGINT, h3_10 UBIGINT")
    con = duckdb.connect()
    con.execute(f"CREATE TABLE t ({cols})")
    con.executemany(f"INSERT INTO t VALUES ({','.join('?' * 27)})", rows)
    path = tmp_path_factory.mktemp("m311s") / "requests.parquet"
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)")
    s = store_mod.Store(path, agent_layers=["metro_311_2025", "metro_311_2026"])
    s.n_day = n_day
    return s


class FakeChat:
    def __init__(self, policy=None, fail=False):
        self.policy = policy or (lambda line: {"type": "Exterior"})
        self.fail = fail
        self.calls: list[list[dict]] = []

    async def __call__(self, messages, *, format=None, think=False, options=None, **_):
        self.calls.append(messages)
        if self.fail:
            raise llm.LLMError("Ollama unavailable at http://localhost:11434")
        items = []
        for line in messages[-1]["content"].splitlines():
            items.append({"ref": line.split(" |")[0], "type": "Exterior", "type_conf": "high", "alt_type": "none",
                          "priority": "P3", "priority_reason": "Routine.", "hazards": [], "duplicate_of": "none",
                          "needs_review": False, "review_reason": "", **self.policy(line)})
        return llm.ChatResult(content=json.dumps({"items": items}), elapsed=0.02, usage={})


def manager(store, chat):
    return sessions_mod.SessionManager(
        world=world_mod.World(store), playbooks=playbooks.PlaybookBook(CFG / "playbooks.yaml"),
        crews=crews_mod.CrewBook(CFG / "crews.yaml"), lane=lane_mod.Lane(), chat=chat, audit=audit_mod.Audit(None))


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(sessions_mod, "PACE_S", 0)
    monkeypatch.setattr(sessions_mod, "REVIEW_COUNTDOWN_S", 0.05)


def _replay(store, chat, **kw):
    async def go():
        mgr = manager(store, chat)
        s = mgr.create(mode="replay", day=D, sample=kw.pop("sample", None), hands_free=kw.pop("hands_free", False))
        await mgr.tasks[s.id]
        await asyncio.sleep(0.3)   # hands-free countdowns
        return mgr, s
    return asyncio.run(go())


def test_a_replay_triages_every_request_and_scores_it(store):
    chat = FakeChat()
    _, s = _replay(store, chat)
    types = [e["type"] for e in s.events.history]
    assert types[0] == "status" and "session_started" in types and "triage_finished" in types
    assert s.processed == len(s.arrivals) == store.n_day and s.status == "triaged"
    assert s.llm_items == 18 and s.rules_items == 12
    lanes = s.score["lanes"]
    assert lanes.get("info") == 6
    # Exterior agreed (6), Streets/Illegal Dumping re-typed to another department -> review (12)
    assert s.score["type_blind_n"] == 18 and s.score["type_agree"] == 6 and lanes.get("review") == 12
    # Every row carries a recorded agency, and SECRET_AGENCY is no playbook's owner.
    assert s.score["routing_n"] == store.n_day and s.score["routing_agree"] == 0


def test_nothing_the_agent_should_not_know_reaches_a_prompt(store):
    chat = FakeChat()
    _, s = _replay(store, chat)
    assert chat.calls
    for messages in chat.calls:
        text = "\n".join(m["content"] for m in messages)
        user = messages[-1]["content"]
        assert "SR-" not in text, "request ids encode the filed type"
        assert "FUTURE-LEAK" not in text, "a request made after the replay day"
        assert "CLOSED-BEFORE" not in user, "a request closed before the day is not open work"
        assert SECRET_CLOSE.isoformat() not in text and SECRET_AGENCY not in text
        assert "filed as:" not in user, "every LLM request here is blind"
        assert "OLD-ERA-HISTORY" not in text, "2010-2024 history is never agent work"
    # The backlog is exactly what was open when the day began, plus the hand-off queue.
    backlog_desc = [s.items[r].desc for r in s.backlog]
    assert sum(d.startswith("old open case") for d in backlog_desc) == 10
    assert sum(d.startswith("pothole") for d in backlog_desc) == 4
    assert "CLOSED-BEFORE" not in backlog_desc and "FUTURE-LEAK" not in backlog_desc
    # An old layer's OPEN rows with no close date would read as "open when the day began" -- unless the
    # agents only ever see their own layers (store.agent_requests).
    assert "OLD-ERA-HISTORY" not in backlog_desc


def test_blind_items_are_hidden_on_arrival_and_revealed_after_triage(store):
    _, s = _replay(store, FakeChat())
    arrivals = [e["data"]["item"] for e in s.events.history if e["type"] == "arrival"]
    blind = [a for a in arrivals if a["blind"]]
    assert blind and all(a["svc_filed"] is None for a in blind)
    triaged = {e["data"]["item"]["ref"]: e["data"]["item"] for e in s.events.history if e["type"] == "triaged"}
    assert all(triaged[a["ref"]]["svc_filed"] for a in blind)


def test_hands_free_resolves_reviews_with_the_fail_safe(store):
    mgr, s = _replay(store, FakeChat(), hands_free=True)
    resolved = [e for e in s.events.history if e["type"] == "review_resolved"]
    assert len(resolved) == 12 and all(e["data"]["by"] == "hands-free" for e in resolved)
    # Disagreements keep the city's filed type.
    assert all(e["data"]["decision"]["action"] == "keep_filed" for e in resolved)
    assert not s.pending_review


def test_a_person_can_take_over_a_review(store):
    mgr, s = _replay(store, FakeChat())
    ref = s.pending_review[0].ref
    out = mgr.review(s, [{"ref": ref, "action": "accept"}, {"ref": "nope", "action": "accept"}])
    assert out[0]["state"] == "routed" and "error" in out[1]
    assert s.items[ref].svc == "Exterior" and s.items[ref].by == "human"


def test_model_down_falls_back_to_rules_and_says_so(store):
    _, s = _replay(store, FakeChat(fail=True))
    assert any(e["type"] == "fallback" for e in s.events.history)
    assert s.processed == store.n_day and s.llm_items == 0 and s.status == "triaged"
    assert s.model_down


def test_sampling_keeps_the_day_in_order(store):
    _, s = _replay(store, FakeChat(), sample=10)
    assert len(s.arrivals) == 10
    oids = [int(s.items[r].rid[-6:]) for r in s.arrivals]
    assert oids == sorted(oids)


def test_live_mode_loads_the_open_backlog_without_the_model(store):
    async def go():
        chat = FakeChat()
        mgr = manager(store, chat)
        s = mgr.create(mode="live", day=None, sample=None, hands_free=False)
        await mgr.tasks[s.id]
        return s, chat
    s, chat = asyncio.run(go())
    assert s.status == "triaged" and not chat.calls
    descs = {s.items[r].desc for r in s.backlog}
    assert "FUTURE-LEAK" in descs and "CLOSED-BEFORE" not in descs   # live = open now, 2025-26
    assert "OLD-ERA-HISTORY" not in descs                               # an old export's OPEN is not a backlog
    assert all(s.items[r].priority and s.items[r].due for r in s.backlog)


def test_ending_a_session_closes_the_stream(store):
    async def go():
        mgr = manager(store, FakeChat())
        s = mgr.create(mode="live", day=None, sample=None, hands_free=False)
        await mgr.tasks[s.id]
        assert mgr.active() is s
        mgr.cancel(s)
        return mgr, s
    mgr, s = asyncio.run(go())
    assert s.status == "done" and s.events.closed and s.events.history[-1]["type"] == "session_finished"
    assert mgr.active() is None


# -- the citizen side (2D) --------------------------------------------------------------------

def test_a_visitor_report_is_located_triaged_checked_for_duplicates_and_answered(store):
    async def go():
        chat = FakeChat(lambda line: {"type": "Exterior", "priority": "P3", "duplicate_of": "N1"
                                      if "nearby open: N1" in line else "none"})
        mgr = manager(store, chat)
        s = mgr.create(mode="live", day=None, sample=None, hands_free=False)
        await mgr.tasks[s.id]
        r = await mgr.complaint(s, description="Junk piled up in the yard next door, call me at 502-555-1212",
                                address="125 main st")
        miss = await mgr.complaint(s, description="Broken bench in the park", address="999 Nowhere Rd")
        click = await mgr.complaint(s, description="Pothole by the corner store", lat=38.251, lon=-85.749)
        return s, r, miss, click, chat
    s, r, miss, click, chat = asyncio.run(go())
    it = r["item"]
    assert r["located"] == "address match" and it["lat"] is not None and it["origin"] == "visitor"
    assert it["svc"] == "Exterior" and it["svc_filed"] is None and it["rid"] == "VISIT-0001"
    assert "[phone]" in it["desc"] and "555-1212" not in json.dumps(chat.calls)     # masked before the model
    assert r["duplicate"] is not None and it["state"] == "review"                    # a real open case nearby
    assert r["note"]["header"] == "Request VISIT-0001" and "reviewing" in r["note"]["text"]
    assert "filed as" not in chat.calls[0][-1]["content"]
    assert miss["located"] == "not located" and miss["item"]["lat"] is None
    assert click["located"] == "map click" and click["item"]["district"] is not None
    assert [x for x in s.arrivals if x.startswith("V")] == ["V0001", "V0002", "V0003"]
    assert s.score.get("type_blind_n", 0) == 0        # visitors have no city label: never scored


def test_a_visitor_report_needs_words(store):
    async def go():
        mgr = manager(store, FakeChat())
        s = mgr.create(mode="live", day=None, sample=None, hands_free=False)
        await mgr.tasks[s.id]
        with pytest.raises(ValueError):
            await mgr.complaint(s, description="x", address="125 main st")
    asyncio.run(go())


def test_the_booth_loop_runs_whole_days_unattended_even_with_the_model_down(store, monkeypatch):
    """Fallbacks all the way: rules triage, fixed-pipeline plans, countdown approvals."""
    monkeypatch.setattr(sessions_mod, "APPROVAL_COUNTDOWN_S", 0.05)
    monkeypatch.setattr(booth_mod, "HOLD_S", 0.05)
    monkeypatch.setattr(sessions_mod, "REPLAY_DAYS", [{"day": D.isoformat(), "label": "t", "note": ""}])

    async def go():
        mgr = manager(store, FakeChat(fail=True))
        b = booth_mod.Booth(mgr)
        b.start(sample=20)
        for _ in range(400):
            await asyncio.sleep(0.05)
            if b.cycles >= 2:
                break
        b.stop()
        await asyncio.sleep(0.05)
        return mgr, b
    mgr, b = asyncio.run(go())
    assert b.cycles >= 2 and b.errors == [], b.errors
    first = list(mgr.sessions.values())[0]
    types = [e["type"] for e in first.events.history]
    assert "booth_cycle" in types and "booth_next" in types and types[-1] == "session_finished"
    assert first.plans and all(p.status == "approved" and p.by == "fixed pipeline" for p in first.plans.values())
    assert any(e["type"] == "comms_ready" for e in first.events.history)
    assert not b.on
