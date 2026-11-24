"""Louisville 311 recorded booth cycles: record a live cycle, play it back, refuse
actions on it, and pick it automatically only when the model cannot answer.

Uses the sessions tests' synthetic store (it plants leaks the prompts are checked
for) and a fake model, so it needs no Ollama. Needs duckdb + h3 (the demo image).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import gzip
import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("h3")
pytest.importorskip("fastapi")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402
from test_metro311_sessions import CFG, D, store  # noqa: E402,F401  (the store fixture, by name)

(world_mod, sessions_mod, playbooks, crews_mod, lane_mod, audit_mod, llm, booth_mod, recording, api_agents) = load(
    "backend.agent.world", "backend.agent.sessions", "backend.playbooks", "backend.crews", "backend.lane",
    "backend.audit", "backend.llm", "backend.agent.booth", "backend.agent.recording", "backend.api_agents")

SHIPPED = Path(__file__).resolve().parents[1] / "louisville-311" / "config" / "recordings"
HW = {"device_label": "Test bench", "accelerator": "none", "profile": "cpu-only", "arch": "x86_64"}


class FakeChat:
    """Triage answers for every request; anything else (the planner) gets no tool call."""

    def __init__(self, fail=False):
        self.fail = fail

    async def __call__(self, messages, *, format=None, think=False, options=None, tools=None, **_):
        if self.fail:
            raise llm.LLMError("Ollama unavailable at http://localhost:11434")
        if tools:
            return llm.ChatResult(content="", elapsed=0.01, usage={})
        items = [{"ref": line.split(" |")[0], "type": "Exterior", "type_conf": "high", "alt_type": "none",
                  "priority": "P3", "priority_reason": "Routine.", "hazards": [], "duplicate_of": "none",
                  "needs_review": False, "review_reason": ""} for line in messages[-1]["content"].splitlines()]
        return llm.ChatResult(content=json.dumps({"items": items}), elapsed=0.01, usage={})


def manager(store, chat):
    return sessions_mod.SessionManager(
        world=world_mod.World(store), playbooks=playbooks.PlaybookBook(CFG / "playbooks.yaml"),
        crews=crews_mod.CrewBook(CFG / "crews.yaml"), lane=lane_mod.Lane(), chat=chat, audit=audit_mod.Audit(None))


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(sessions_mod, "PACE_S", 0)
    monkeypatch.setattr(sessions_mod, "REVIEW_COUNTDOWN_S", 0.05)
    monkeypatch.setattr(sessions_mod, "APPROVAL_COUNTDOWN_S", 0.05)
    monkeypatch.setattr(sessions_mod, "REPLAY_DAYS", [{"day": D.isoformat(), "label": "t", "note": ""}])
    monkeypatch.setattr(booth_mod, "HOLD_S", 0.05)


async def ok_probe():
    return True, "ok"


async def down_probe():
    return False, "ConnectError: connection refused"


async def hardware():
    return dict(HW)


def run_booth(mgr, booth, *, cycles=1, source="auto", limit_s=30.0):
    async def go():
        booth.start(sample=20, source=source)
        for _ in range(int(limit_s / 0.05)):
            await asyncio.sleep(0.05)
            if booth.cycles >= cycles:
                break
        booth.stop()
        await asyncio.sleep(0.1)
    asyncio.run(go())


@pytest.fixture(scope="module")
def recorded(store, tmp_path_factory):
    """One live booth cycle with the fake model, recorded. The fake cannot drive the planner,
    so its plans come from the fixed pipeline; the 'worth recording' rule is tested on its own."""
    rt = tmp_path_factory.mktemp("rec") / "runtime"
    mgr = manager(store, FakeChat())
    rs = recording.RecordingStore(rt, None)
    b = booth_mod.Booth(mgr, recordings=rs, probe=ok_probe, hardware=hardware)
    mp = pytest.MonkeyPatch()
    for mod, k, v in ((sessions_mod, "PACE_S", 0), (sessions_mod, "REVIEW_COUNTDOWN_S", 0.05),
                      (sessions_mod, "APPROVAL_COUNTDOWN_S", 0.05), (booth_mod, "HOLD_S", 0.05),
                      (sessions_mod, "REPLAY_DAYS", [{"day": D.isoformat(), "label": "t", "note": ""}])):
        mp.setattr(mod, k, v)
    mp.setattr(booth_mod.Booth, "worth_recording", staticmethod(lambda s: True))
    run_booth(mgr, b)
    mp.undo()
    files = sorted(rt.glob("booth-*.jsonl.gz"))
    assert len(files) == 1, (b.errors, b.status())
    live = next(iter(mgr.sessions.values()))
    return files[0], live, mgr


def test_a_live_cycle_is_recorded_whole_with_what_the_endpoints_served(recorded):
    path, live, mgr = recorded
    rec = recording.load(path)
    h = rec.header
    assert h["day"] == D.isoformat() and h["sample"] == 20 and h["hardware"] == HW and h["plans"] == len(live.plans)
    # Every event of the cycle, in order, up to the booth's own "cycle done".
    types = [ev["type"] for _, ev in rec.events]
    assert types[-1] == "booth_cycle" and "triage_finished" in types and "plan_decided" in types
    assert [ev["seq"] for _, ev in rec.events] == list(range(1, len(types) + 1))
    assert [t for t, _ in rec.events] == sorted(t for t, _ in rec.events)
    keys = {k for _, k, _ in rec.snaps}
    assert {"programs", "state", "score"} <= keys
    for pid, plan in live.plans.items():
        assert f"plan:{pid}" in keys
        if plan.status == "approved":
            assert f"notes:{pid}" in keys
    # The last programs snapshot is what the endpoint served at the end.
    last_programs = [v for _, k, v in rec.snaps if k == "programs"][-1]
    assert last_programs == json.loads(json.dumps(mgr.programs(live), default=recording._default))
    assert path.stat().st_size < 1_000_000


def test_playback_reemits_the_run_with_its_seq_numbers_and_says_it_is_recorded(recorded):
    path, live, _ = recorded
    rec = recording.load(path)
    s = recording.PlaybackSession(rec)
    asyncio.run(s.play(speed=1e6, booth_cycle=42))
    got = s.events.history
    assert [e["type"] for e in got] == [ev["type"] for _, ev in rec.events]
    assert [e["seq"] for e in got] == [ev["seq"] for _, ev in rec.events]
    started = next(e for e in got if e["type"] == "session_started")["data"]
    assert started["recording"]["hardware"] == HW and started["recording"]["day"] == D.isoformat()
    done = got[-1]["data"]
    assert done["recorded"] is True and done["cycle"] == 42
    assert s.snapshot()["mode"] == "recorded" and s.snapshot()["recording"]["day"] == D.isoformat()


def test_snapshots_are_served_as_of_the_playback_position():
    rec = recording.Recording(path=Path("x"), header={"day": D.isoformat()},
                              events=[(0.0, {"seq": 1, "type": "a", "data": {}}), (0.0, {"seq": 2, "type": "b", "data": {}}),
                                      (0.0, {"seq": 3, "type": "c", "data": {}})],
                              snaps=[(1, "programs", "v1"), (3, "programs", "v3")])
    s = recording.PlaybackSession(rec)
    assert s.snap("programs") is None             # nothing played yet
    s.events.emit("a"); assert s.snap("programs") == "v1"
    s.events.emit("b"); assert s.snap("programs") == "v1"
    s.events.emit("c"); assert s.snap("programs") == "v3"


def test_the_api_serves_a_recorded_run_and_refuses_every_action_on_it(recorded, store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    path, live, _ = recorded
    mgr = manager(store, FakeChat())
    s = recording.PlaybackSession(recording.load(path))
    mgr.admit(s)
    asyncio.run(s.play(speed=1e6))
    app = FastAPI()
    app.include_router(api_agents.router)
    app.state.sessions, app.state.booth, app.state.store = mgr, None, store
    c = TestClient(app)
    base = f"/api/sessions/{s.id}"
    assert c.get(base + "/state").json()["mode"] == "recorded"
    assert c.get(base + "/programs").json()["programs"]
    pid = next(iter(live.plans))
    assert c.get(f"{base}/plans/{pid}").json()["id"] == pid
    assert c.get(f"{base}/plans/nope").status_code == 404
    assert isinstance(c.get(f"{base}/plans/{pid}/notes?limit=2").json()["notes"], list)
    refused = [("post", base + "/review", {"decisions": [{"ref": "x", "action": "accept"}]}),
               ("post", base + "/control", {"action": "pause"}),
               ("post", base + "/plans", {"program": "all"}),
               ("post", f"{base}/plans/{pid}/decision", {"action": "approve"}),
               ("post", f"{base}/plans/{pid}/whatif", {"extra_crews": 1}),
               ("post", base + "/partners/send", {}),
               ("post", base + "/complaints", {"description": "tires dumped", "address": "100 MAIN ST"}),
               ("post", base + "/notes", {"refs": ["x"]})]
    for _, url, body in refused:
        r = c.post(url, json=body)
        assert r.status_code == 409 and "recorded run" in r.json()["detail"], url
    assert c.post(base + "/control", json={"action": "end"}).status_code == 200   # ending it is allowed


def test_auto_plays_the_recording_only_when_the_model_cannot_answer(recorded, store, tmp_path):
    path, _, _ = recorded
    shipped = tmp_path / "shipped"
    shipped.mkdir()
    shutil.copy(path, shipped / path.name)
    # Model down: the booth plays the recording, bannered, and counts it.
    mgr = manager(store, FakeChat(fail=True))
    b = booth_mod.Booth(mgr, recordings=recording.RecordingStore(None, shipped), probe=down_probe, hardware=hardware)
    run_booth(mgr, b)
    assert b.errors == [] and b.recorded_cycles >= 1 and b.live_cycles == 0
    assert any(isinstance(x, recording.PlaybackSession) for x in mgr.sessions.values())
    assert b.status()["recording"]["day"] == D.isoformat() and "unreachable" in b.status()["probe"]
    # Model up: live, never the recording.
    mgr2 = manager(store, FakeChat())
    b2 = booth_mod.Booth(mgr2, recordings=recording.RecordingStore(None, shipped), probe=ok_probe, hardware=hardware)
    run_booth(mgr2, b2)
    assert b2.live_cycles >= 1 and b2.recorded_cycles == 0
    assert not any(isinstance(x, recording.PlaybackSession) for x in mgr2.sessions.values())


def test_recorded_source_never_probes_and_live_source_never_plays(recorded, store, tmp_path):
    path, _, _ = recorded
    calls = []

    async def counting_probe():
        calls.append(1)
        return False, "down"
    rs = recording.RecordingStore(path.parent, None)
    b = booth_mod.Booth(manager(store, FakeChat()), recordings=rs, probe=counting_probe, hardware=hardware)
    run_booth(b.mgr, b, source="recorded")
    assert b.recorded_cycles >= 1 and calls == []
    b2 = booth_mod.Booth(manager(store, FakeChat(fail=True)), recordings=rs, probe=counting_probe, hardware=hardware)
    run_booth(b2.mgr, b2, source="live")
    assert b2.live_cycles >= 1 and b2.recorded_cycles == 0 and calls == []


def test_with_the_model_down_and_no_recording_the_booth_still_runs_live(store):
    b = booth_mod.Booth(manager(store, FakeChat(fail=True)), recordings=recording.RecordingStore(None, None),
                        probe=down_probe, hardware=hardware)
    run_booth(b.mgr, b)
    assert b.errors == [] and b.live_cycles >= 1 and "no recording available" in b.status()["probe"]


def test_only_a_cycle_the_model_ran_is_worth_recording():
    class S:
        def __init__(self, llm_items, model_down, by):
            self.llm_items, self.model_down = llm_items, model_down
            self.plans = {"p": type("P", (), {"by": by})()}
    w = booth_mod.Booth.worth_recording
    assert w(S(12, "", "agent")) is True
    assert w(S(0, "", "agent")) is False                       # triaged by the rules
    assert w(S(12, "Ollama unavailable", "agent")) is False
    assert w(S(12, "", "fixed pipeline")) is False             # planned without the model


def test_retention_keeps_the_newest_per_day_and_bad_files_are_skipped(recorded, tmp_path):
    path, _, _ = recorded
    rt = tmp_path / "rt"
    rt.mkdir()
    day = D.isoformat()
    for stamp in ("20261101T000000", "20261102T000000", "20261103T000000"):
        shutil.copy(path, rt / f"booth-{day}-{stamp}.jsonl.gz")
    rs = recording.RecordingStore(rt, None, keep_per_day=1)
    rs.prune(day)
    assert [p.name for p in rt.glob("*.gz")] == [f"booth-{day}-20261103T000000.jsonl.gz"]
    # A newer but corrupt file is skipped, with the valid one played instead.
    (rt / f"booth-{day}-20991231T000000.jsonl.gz").write_bytes(b"not gzip at all")
    assert rs.pick(day).path.name == f"booth-{day}-20261103T000000.jsonl.gz"
    with pytest.raises(recording.RecordingError):
        recording.load(rt / f"booth-{day}-20991231T000000.jsonl.gz")
    # A file from another format, or with a hole in its events, is refused too.
    bad = rt / "booth-x-1.jsonl.gz"
    with gzip.open(bad, "wt") as f:
        f.write(json.dumps({"format": 99, "kind": "booth-cycle"}) + "\n")
    with pytest.raises(recording.RecordingError):
        recording.load(bad)
    only_bad = recording.RecordingStore(None, None)
    assert only_bad.pick(day) is None


def test_evicted_sessions_take_their_tasks_with_them(store):
    async def go():
        mgr = manager(store, FakeChat())
        for _ in range(sessions_mod.MAX_SESSIONS + 4):
            s = mgr.create(mode="replay", day=D, sample=10, hands_free=True)
            await mgr.tasks[s.id]
            mgr.plan_all(s)
            await mgr.tasks["all-" + s.id]
            mgr.cancel(s)
        return mgr
    mgr = asyncio.run(go())
    held = set()
    for sid, s in mgr.sessions.items():
        held |= {sid, "all-" + sid, *s.plans.keys()}
    assert len(mgr.sessions) <= sessions_mod.MAX_SESSIONS
    assert set(mgr.tasks) <= held, set(mgr.tasks) - held


def test_shipped_recordings_load_and_play():
    files = sorted(SHIPPED.glob("booth-*.jsonl.gz"))
    if not files:
        pytest.skip("no shipped recordings yet")
    for f in files:
        rec = recording.load(f)
        assert rec.header["hardware"]["device_label"] not in ("", None)
        assert rec.header["model"] and rec.header["plans"] >= 1
        assert f.stat().st_size < 1_500_000, f.name
        s = recording.PlaybackSession(rec)
        asyncio.run(s.play(speed=1e9))
        assert len(s.events.history) == len(rec.events)
        assert any(k.startswith("plan:") for _, k, _ in rec.snaps)
