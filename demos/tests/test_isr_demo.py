"""Multi-Domain ISR Analyst (defense-isr): profiles, routing, parsing, the API.

The model is stubbed: these tests pin what the server does with whatever the
model says -- a reply it cannot read, a threat level off the profile's scale,
a description echoed back, a report that contradicts its own threat level.
Live accuracy is measured separately by defense-isr/scripts/eval_samples.py.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import random
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "defense-isr"
sys.path.insert(0, str(ROOT))

import install_plans  # noqa: E402


def _load(*names):
    """Import defense-isr's `backend` package without colliding with the other
    demos that also name theirs `backend` (see _pii_import.py)."""
    purge = lambda: [sys.modules.pop(k) for k in list(sys.modules)
                     if k == "backend" or k.startswith("backend.")]
    purge()
    sys.path.insert(0, str(DEMO))
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        sys.path.remove(str(DEMO))
        purge()


analysis, profiles_mod, main = _load("backend.analysis", "backend.profiles", "backend.main")
PROFILES = profiles_mod.load_all()
SAMPLES = json.loads((DEMO / "sample-images" / "samples.json").read_text())["samples"]


# ── profiles ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("pid", profiles_mod.ORDER)
def test_every_profile_is_valid(pid):
    assert profiles_mod.validate(PROFILES[pid]) == []


def test_profile_set_covers_every_domain_and_four_branches():
    assert profiles_mod.ORDER == ["navy", "air", "army", "uscg"]
    assert {p["domain"] for p in PROFILES.values()} == set(profiles_mod.DOMAINS)
    for dom, pid in profiles_mod.DOMAIN_DEFAULT.items():
        assert PROFILES[pid]["domain"] == dom


def test_validate_catches_a_rule_off_the_scale():
    bad = json.loads(json.dumps(PROFILES["air"]))
    bad["threat_rules"][0]["level"] = "CRITICAL"  # the Air scale stops at HIGH
    assert any("not in threat_levels" in e for e in profiles_mod.validate(bad))


@pytest.mark.parametrize("pid", profiles_mod.ORDER)
def test_first_rule_is_the_friendly_rule(pid):
    """Rule order is precedence. A friendly rule below the combatant rule made
    a U.S. destroyer, rated NONE by the model, come out HIGH."""
    if pid == "air":  # range-safety scale: participating aircraft are LOW, not friendly/NONE
        return
    assert PROFILES[pid]["threat_rules"][0]["level"] == "NONE"


# ── samples ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("s", SAMPLES, ids=lambda s: s["id"])
def test_every_sample_has_its_file_credit_and_a_valid_target(s):
    assert (DEMO / "sample-images" / s["file"]).is_file()
    assert s["credit"]["author"] and s["credit"]["source"].startswith("https://")
    assert s["credit"]["licence"] == "Public domain"
    assert s["suggested_profile"] in (*PROFILES, "auto")
    assert s["expected_domain"] in (*profiles_mod.DOMAINS, "none")


def test_samples_cover_every_branch_and_a_no_platform_control():
    assert {s["suggested_profile"] for s in SAMPLES} >= set(PROFILES)
    assert any(s["expected_domain"] == "none" for s in SAMPLES)


# ── routing reply ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply,domain", [
    ("DOMAIN: MARITIME\nREASON: a destroyer at sea", "maritime"),
    ("**DOMAIN:** Air\nREASON: a jet", "air"),
    ("DOMAIN: GROUND\nREASON: a tank", "ground"),
    ("DOMAIN: NONE\nREASON: sand dunes", "none"),
    ("I think this is a ship.", None),               # no DOMAIN line: unreadable, not a guess
    ("DOMAIN: MARITIME or AIR\nREASON: unsure", None),  # two answers: unreadable
])
def test_parse_route(reply, domain):
    r = analysis.parse_route(reply)
    assert r["domain"] == domain
    assert r["parsed"] is (domain is not None)


# ── report parsing ───────────────────────────────────────────────────────────

def test_parse_fields_tolerates_markdown_and_wrapped_values():
    text = "**PLATFORM:** MQ-9 Reaper\n- MANNED UNMANNED: UNMANNED\nAIRFRAME: long straight wings\nand a V-tail\n"
    got = analysis.parse_fields(text, analysis.report_keys(PROFILES["air"]))
    assert got["PLATFORM"] == "MQ-9 Reaper"
    assert got["MANNED_UNMANNED"] == "UNMANNED"
    assert got["AIRFRAME"] == "long straight wings and a V-tail"


def test_an_echoed_description_is_blanked():
    p = PROFILES["air"]
    ask = next(f["ask"] for f in p["fields"] if f["key"] == "FLIGHT_STATUS")
    out = analysis.strip_parroted(p, {"FLIGHT_STATUS": ask, "AIRFRAME": "swept wings, twin tails"})
    assert out["FLIGHT_STATUS"] == ""
    assert out["AIRFRAME"] == "swept wings, twin tails"


def test_a_list_heading_is_not_reported_as_the_platform():
    p = PROFILES["navy"]
    assert analysis.platform_name(p, {"PLATFORM": "U.S. carriers", "VESSEL_TYPE": "aircraft carrier"}) \
        == "aircraft carrier"
    assert analysis.platform_name(p, {"PLATFORM": "Arleigh Burke-class destroyer"}) \
        == "Arleigh Burke-class destroyer"


# ── threat decision ──────────────────────────────────────────────────────────

def test_model_level_on_the_scale_is_used():
    t = analysis.decide_threat(PROFILES["navy"], {"THREAT_LEVEL": "NONE", "VESSEL_TYPE": "container ship"})
    assert (t["level"], t["source"]) == ("NONE", "model")


@pytest.mark.parametrize("said", ["SEVERE", "", "LOW to MEDIUM"])
def test_level_off_the_scale_falls_back_to_rules(said):
    t = analysis.decide_threat(PROFILES["air"], {"THREAT_LEVEL": said, "MANNED_UNMANNED": "UNMANNED"})
    assert (t["level"], t["source"]) == ("MEDIUM", "rules")


def test_rules_raise_a_level_the_models_own_report_contradicts():
    """Seen live: PAYLOAD 'bombs', THREAT_REASON 'unarmed', level LOW."""
    t = analysis.decide_threat(PROFILES["air"], {"THREAT_LEVEL": "LOW", "PAYLOAD": "two bombs under the wing"})
    assert (t["level"], t["source"]) == ("HIGH", "rules")
    assert "bomb" in t["reason"]


def test_rules_never_lower_the_model():
    t = analysis.decide_threat(PROFILES["army"], {"THREAT_LEVEL": "HIGH", "VEHICLE_CLASS": "truck"})
    assert (t["level"], t["source"]) == ("HIGH", "model")


def test_a_friendly_platform_is_not_raised_to_combatant():
    t = analysis.decide_threat(PROFILES["navy"], {"THREAT_LEVEL": "NONE",
                                                  "PLATFORM": "Arleigh Burke-class destroyer",
                                                  "NATIONALITY": "NOT VISIBLE"})
    assert (t["level"], t["source"]) == ("NONE", "model")


@pytest.mark.parametrize("text", ["No signs of distress", "none: no fire, smoke or distress",
                                  "NOT VISIBLE | people appear calm"])
def test_negated_keywords_do_not_fire(text):
    assert analysis.apply_rules(PROFILES["uscg"], text)["level"] != "CRITICAL"


def test_negation_does_not_leak_across_fields():
    """NATIONALITY 'NOT VISIBLE' once negated the next field's 'in distress'."""
    t = analysis.decide_threat(PROFILES["uscg"], {"THREAT_LEVEL": "LOW", "NATIONALITY": "NOT VISIBLE",
                                                  "SAR_INDICATORS": "people in the water"})
    assert t["level"] == "CRITICAL"


def test_a_rule_reads_only_the_fields_it_names():
    """Seen live: LE_INDICATORS 'Overcrowded deck ... suggesting smuggling'
    tripped the life-at-risk rule while SAR_INDICATORS said no one was in danger."""
    parsed = {"THREAT_LEVEL": "MEDIUM", "VESSEL_TYPE": "fishing trawler",
              "LE_INDICATORS": "Overcrowded deck, suggesting potential smuggling",
              "SAR_INDICATORS": "No visible signs of people in distress"}
    t = analysis.decide_threat(PROFILES["uscg"], parsed)
    assert t["level"] != "CRITICAL"
    parsed["SAR_INDICATORS"] = "The vessel is overcrowded and listing"
    assert analysis.decide_threat(PROFILES["uscg"], parsed)["level"] == "CRITICAL"


def test_validate_catches_a_rule_reading_an_unknown_field():
    bad = json.loads(json.dumps(PROFILES["uscg"]))
    bad["threat_rules"][1]["fields"] = ["NO_SUCH_FIELD"]
    assert any("unknown field" in e for e in profiles_mod.validate(bad))


def test_recommendations_are_labelled_by_source():
    recs = analysis.recommendations(PROFILES["army"], "HIGH", {"RECOMMENDATION": "Report it"}, "Check fuel")
    assert {r["source"] for r in recs} == {"profile", "model", "operator"}


def test_synthetic_location_stays_inside_the_area():
    p = PROFILES["uscg"]
    for area in p["areas"]:
        loc = analysis.synthetic_location(p, area, random.Random(7))
        lat, lon = loc["coordinates_decimal"]["lat"], loc["coordinates_decimal"]["lon"]
        assert area["lat_range"][0] <= lat <= area["lat_range"][1]
        assert area["lon_range"][0] <= lon <= area["lon_range"][1]
        assert loc["synthetic"] is True
    assert "altitude_ft" in analysis.synthetic_location(PROFILES["air"], PROFILES["air"]["areas"][0])


# ── API, model stubbed ───────────────────────────────────────────────────────

REPORT = {
    "navy": "PLATFORM: Arleigh Burke-class destroyer\nVESSEL_TYPE: destroyer\nTHREAT_LEVEL: NONE\nCONFIDENCE: HIGH",
    "air": "PLATFORM: F-35C Lightning II\nMANNED_UNMANNED: MANNED\nTHREAT_LEVEL: LOW\nCONFIDENCE: HIGH",
    "army": "PLATFORM: M1 Abrams main battle tank\nVEHICLE_CLASS: tracked tank\nTHREAT_LEVEL: NONE",
    "uscg": "PLATFORM: commercial fishing vessel\nVESSEL_TYPE: trawler\nTHREAT_LEVEL: MEDIUM",
}


@pytest.fixture
def api(monkeypatch):
    from fastapi.testclient import TestClient
    calls = []

    def stub(route_reply):
        async def generate(prompt, image_b64=None, options=None):
            calls.append(prompt)
            if prompt == analysis.ROUTE_PROMPT:
                return {"response": route_reply, "prompt_eval_count": 10, "eval_count": 5, "model": "stub"}
            pid = next(p for p in PROFILES if PROFILES[p]["mission"] in prompt)
            return {"response": REPORT[pid], "prompt_eval_count": 100, "eval_count": 50, "model": "stub"}
        monkeypatch.setattr(main.ollama_client, "generate", generate)

    return TestClient(main.app), stub, calls


@pytest.mark.parametrize("domain,profile", [("MARITIME", "navy"), ("AIR", "air"), ("GROUND", "army")])
def test_auto_routes_each_domain_to_its_profile(api, domain, profile):
    client, stub, calls = api
    stub(f"DOMAIN: {domain}\nREASON: seen")
    r = client.post("/api/analyze", data={"sample_id": SAMPLES[0]["id"], "profile": "auto"}).json()
    assert (r["routing"]["mode"], r["routing"]["profile"]) == ("auto", profile)
    assert r["profile"]["id"] == profile and r["recognised"] is True
    assert r["token_usage"]["calls"] == 2 and len(calls) == 2


def test_a_named_profile_skips_routing(api):
    client, stub, calls = api
    stub("should not be asked")
    r = client.post("/api/analyze", data={"sample_id": SAMPLES[0]["id"], "profile": "uscg"}).json()
    assert r["routing"]["mode"] == "manual" and r["profile"]["id"] == "uscg"
    assert len(calls) == 1 and calls[0] != analysis.ROUTE_PROMPT
    assert r["threat"]["level"] == "MEDIUM"


@pytest.mark.parametrize("reply", ["DOMAIN: NONE\nREASON: sand dunes", "no idea"])
def test_no_platform_or_unreadable_route_writes_no_branch_report(api, reply):
    client, stub, calls = api
    stub(reply)
    r = client.post("/api/analyze", data={"sample_id": SAMPLES[0]["id"], "profile": "auto"}).json()
    assert r["recognised"] is False and r["profile"] is None
    assert len(calls) == 1, "no report call once routing has said no"


def test_an_area_from_another_profile_falls_back(api):
    client, stub, _ = api
    stub("DOMAIN: AIR\nREASON: jet")
    r = client.post("/api/analyze", data={"sample_id": SAMPLES[0]["id"], "profile": "auto",
                                          "area": "western_pacific"}).json()
    assert r["area"]["id"] == PROFILES["air"]["areas"][0]["id"]


def test_bad_requests(api):
    client, stub, _ = api
    stub("DOMAIN: AIR")
    assert client.post("/api/analyze", data={"profile": "auto"}).status_code == 400
    assert client.post("/api/analyze", data={"sample_id": "nope"}).status_code == 404
    assert client.post("/api/analyze", data={"sample_id": SAMPLES[0]["id"], "profile": "marines"}).status_code == 400


def test_an_upload_is_accepted(api):
    client, stub, _ = api
    stub("DOMAIN: GROUND\nREASON: tank")
    img = (DEMO / "sample-images" / SAMPLES[0]["file"]).read_bytes()
    r = client.post("/api/analyze", files={"image": ("x.jpg", img, "image/jpeg")}, data={"profile": "auto"})
    assert r.status_code == 200 and r.json()["source"]["kind"] == "upload"


def test_profiles_and_samples_endpoints(api):
    client, _, _ = api
    body = client.get("/api/profiles").json()
    assert body["order"] == profiles_mod.ORDER
    assert all("mission" not in p for p in body["profiles"]), "prompt text stays server-side"
    assert len(client.get("/api/samples").json()["samples"]) == len(SAMPLES)


# ── packaging, in the test_vehicle_demo style ───────────────────────────────

PLAN = install_plans.INSTALL_PLANS["isr"]
COMPOSE = yaml.safe_load((DEMO / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICE = COMPOSE["services"]["isr-analyst"]


def test_runs_on_host_networking_on_its_registered_port():
    assert SERVICE.get("network_mode") == "host" and "ports" not in SERVICE
    assert PLAN["port"] == 8093
    assert "--port\", \"8093\"" in (DEMO / "Dockerfile").read_text()


def test_frontend_and_samples_are_mounted_read_only():
    vols = SERVICE["volumes"]
    assert "./frontend:/app/frontend:ro" in vols
    assert "./sample-images:/app/sample-images:ro" in vols


def test_backend_package_ships_its_profiles():
    """profiles/ is data the image must carry: COPY backend/ covers it."""
    assert "COPY backend/ /app/backend/" in (DEMO / "Dockerfile").read_text()
    env = dict(e.split("=", 1) for e in SERVICE["environment"])
    assert env["OLLAMA_MODEL"] == PLAN["readiness_check"]["ollama_model"] == "qwen2.5vl:7b"
