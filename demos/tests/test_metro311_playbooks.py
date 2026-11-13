"""Louisville 311 playbooks, crews and the rules floor (pure Python, runs anywhere)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

playbooks, crews_mod, catalog, rules = load("backend.playbooks", "backend.crews", "backend.catalog", "backend.agent.rules")

DEMO = Path(__file__).resolve().parents[1] / "louisville-311"
CFG = DEMO / "config"


@pytest.fixture()
def book(tmp_path):
    return playbooks.PlaybookBook(CFG / "playbooks.yaml", tmp_path / "runtime" / "overrides.json")


def test_every_request_type_has_exactly_one_playbook(book):
    pins = book.pin()
    every = {s for svcs in catalog.GROUPS.values() for s in svcs}
    assert set(pins.types) == every
    assert len(pins.types) == 55


def test_every_crewed_program_has_crews_and_every_crew_program_has_work(book):
    pins, cb = book.pin(), crews_mod.CrewBook(CFG / "crews.yaml")
    crewed = {p.program for p in pins.types.values() if p.crewed}
    assert crewed == set(cb.programs)
    assert {p.program for p in pins.types.values() if not p.crewed} <= {"partners", "outreach", "info"}


def test_playbooks_are_internally_consistent(book):
    for p in book.pin().types.values():
        sla = [p.sla_days[k] for k in playbooks.PRIORITIES]
        assert sla == sorted(sla), p.service
        if p.mode == "info":
            assert p.close == "info" and p.program == "info"
        if p.mode == "inspection" and p.service not in ("Illegal Sign", "Dust", "Smoke Pollution", "Asbestos",
                                                          "Lead Concern", "Business Concern", "Odor", "Open Burn",
                                                          "Smoking Ordinance Violation", "Tobacco Ordinance"):
            assert p.follow_up_days, f"{p.service}: a code inspection books a follow-up"
        assert p.desc and len(p.desc) <= 200  # one catalog line in every triage prompt
    # Sensitive work is never auto-dispatched.
    assert book.pin().get("Homeless Camp Concern").review_always


def test_handoff_types_are_the_ones_that_close_same_day(book):
    """The data dictionary: closed_date applies to the SR, not its work order.
    Measured same-day close shares >= 93% are the hand-off types."""
    pins = book.pin()
    for svc in ("Streets", "Traffic Signals", "Street Signs", "Sidewalks/Curbs", "Street Lights",
                "Solid Waste Missed Services", "Solid Waste Container Request", "Animal Issue", "KYTC"):
        assert pins.get(svc).close == "handoff", svc
    for svc in ("Exterior", "High Weeds/Grass", "Illegal Dumping", "Zoning Concern"):
        assert pins.get(svc).close == "resolution", svc
    assert pins.get("Large Item Appointment").mode == "appointment"


def test_crews_are_labelled_simulated_everywhere():
    cb = crews_mod.CrewBook(CFG / "crews.yaml")
    assert cb.summary()["simulated"] is True
    for pid in cb.programs:
        for c in cb.crews_for(pid):
            assert c.simulated and c.depot.simulated and c.depot.name.startswith("SIM ")
    what_if = cb.crews_for("roads", extra_crews=2, extra_minutes=60)
    assert len(what_if) == cb.programs["roads"]["crews"] + 2
    assert what_if[0].capacity_min == cb.shift_minutes - cb.break_minutes + 60


def test_edits_are_whitelisted_validated_versioned_and_atomic(book, tmp_path):
    assert book.version == "v1.0"
    with pytest.raises(playbooks.PlaybookError, match="not editable"):
        book.update("Streets", {"mode": "info"})
    with pytest.raises(playbooks.PlaybookError, match="must not shrink"):
        book.update("Streets", {"sla_days": {"P1": 9, "P2": 1, "P3": 3, "P4": 30}})
    with pytest.raises(playbooks.PlaybookError, match="2..60"):
        book.update("Streets", {"cues": {"P1": ["x"]}})
    pinned_before = book.pin()
    pb = book.update("Illegal Dumping", {"default_priority": "P2", "cues": {"P2": ["refrigerator"]}}, note="spring cleanup")
    assert pb.edited and pb.default_priority == "P2" and book.version == "v1.1"
    # A run pinned before the edit keeps the old rules.
    assert pinned_before.get("Illegal Dumping").default_priority == "P3" and pinned_before.version == "v1.0"
    saved = json.loads((tmp_path / "runtime" / "overrides.json").read_text())
    assert saved["types"]["Illegal Dumping"]["default_priority"] == "P2" and saved["history"][-1]["note"] == "spring cleanup"
    assert not list((tmp_path / "runtime").glob("*.tmp"))
    # Reload from disk: the edit survives a restart.
    again = playbooks.PlaybookBook(CFG / "playbooks.yaml", tmp_path / "runtime" / "overrides.json")
    assert again.pin().get("Illegal Dumping").default_priority == "P2" and again.version == "v1.1"
    assert again.reset("Illegal Dumping").edited is False and again.version == "v1.2"


def test_editing_is_off_without_a_runtime_dir():
    ro = playbooks.PlaybookBook(CFG / "playbooks.yaml", None)
    with pytest.raises(playbooks.PlaybookError, match="disabled"):
        ro.update("Streets", {"default_priority": "P2"})


def test_pinned_playbooks_cannot_be_mutated(book):
    pins = book.pin()
    with pytest.raises(TypeError):
        pins.types["Streets"] = None
    with pytest.raises(TypeError):
        pins.get("Streets").sla_days["P1"] = 99


@pytest.mark.parametrize("svc,desc,want", [
    ("Streets", "Pothole on my street", "P3"),
    ("Streets", "THE STREET IS A SOLID SHEET OF ICE AND HE CANNOT GET HOME", "P1"),
    ("Streets", "a deep pothole near the school", "P2"),
    ("High Weeds/Grass", "tall grass, smell of gas near the meter", "P1"),     # a global cue
    ("Traffic Signals", "Signal is flashing yellow", "P2"),                    # default is already P2
    ("Exterior", "Separate issue: the gate", "P3"),                            # "rat" must not match "separate"
])
def test_rules_floor(book, svc, desc, want):
    pins = book.pin()
    assert rules.floor(desc, pins.get(svc), pins)[0] == want


def test_cue_phrases_are_literal_not_regex(book):
    pins = book.pin()
    pb = book.update("Streets", {"cues": {"P1": ["(a+)+$ hole"]}})
    pins = book.pin()
    assert rules.floor("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!", pins.get("Streets"), pins)[0] == "P3"
    assert rules.floor("look at this (a+)+$ hole", pins.get("Streets"), pins)[0] == "P1"
    assert pb.edited
