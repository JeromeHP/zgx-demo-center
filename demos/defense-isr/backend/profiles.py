"""Mission profiles (backend/profiles/*.json): one per service branch.

A profile is everything that makes a report a Navy report rather than an Army
one: the operating areas, the platforms an analyst there expects to see, the
report sections, the threat scale and what each level means, and the
recommended actions. The model reads `mission`, `fields`, `known_platforms` and
`threat_guidance`; the server uses `threat_rules` when the model's own threat
level is not on the profile's scale. Adding a branch is a new JSON file here
and an entry in ORDER, not new code.

Pattern taken from pii-demo-containerized-docker/backend/policies.py.
"""

from __future__ import annotations

import json
from pathlib import Path

PROFILE_DIR = Path(__file__).resolve().parent / "profiles"
ORDER = ["navy", "air", "army", "uscg"]
DOMAINS = ("maritime", "air", "ground")
# What Auto picks once the model has named the domain. Coast Guard shares the
# maritime domain with Navy; the UI offers it as a one-click re-run.
DOMAIN_DEFAULT = {"maritime": "navy", "air": "air", "ground": "army"}

REQUIRED = ("id", "branch", "short", "name", "domain", "summary", "mission", "area_label",
            "report_prefix", "banner", "areas", "known_platforms", "fields", "threat_label",
            "threat_levels", "threat_guidance", "threat_rules", "threat_default",
            "recommendations", "standing_recommendations")


def validate(p: dict) -> list[str]:
    """Every problem with one profile, as readable strings. Empty means valid."""
    errs = [f"missing {k}" for k in REQUIRED if k not in p]
    if errs:
        return errs
    if p["domain"] not in DOMAINS:
        errs.append(f"domain {p['domain']!r} not in {DOMAINS}")
    levels = p["threat_levels"]
    if not levels or len(set(levels)) != len(levels):
        errs.append("threat_levels empty or duplicated")
    if not p["areas"]:
        errs.append("no areas")
    area_ids = [a.get("id") for a in p["areas"]]
    if len(set(area_ids)) != len(area_ids):
        errs.append("duplicate area ids")
    for a in p["areas"]:
        for k in ("id", "name", "designation", "lat_range", "lon_range", "landmarks"):
            if k not in a:
                errs.append(f"area {a.get('id')}: missing {k}")
        if "lat_range" in a and not (-90 <= a["lat_range"][0] < a["lat_range"][1] <= 90):
            errs.append(f"area {a['id']}: bad lat_range")
        if "lon_range" in a and not (-180 <= a["lon_range"][0] < a["lon_range"][1] <= 180):
            errs.append(f"area {a['id']}: bad lon_range")
    if not any(p["known_platforms"].values()):
        errs.append("no known platforms")
    if not p["fields"]:
        errs.append("no fields")
    keys = [f.get("key") for f in p["fields"]]
    if len(set(keys)) != len(keys):
        errs.append("duplicate field keys")
    reserved = {"PLATFORM", "CATEGORY", "THREAT_LEVEL", "THREAT_REASON", "CONFIDENCE",
                "CONFIDENCE_REASON", "RECOMMENDATION"}
    for f in p["fields"]:
        if not {"key", "label", "ask"} <= set(f):
            errs.append(f"field {f.get('key')}: needs key, label, ask")
        if f.get("key") in reserved:
            errs.append(f"field {f['key']} collides with a reserved report key")
    for r in p["threat_rules"]:
        if r.get("level") not in levels:
            errs.append(f"threat rule level {r.get('level')!r} not in threat_levels")
        if not r.get("keywords") or not r.get("category"):
            errs.append("threat rule needs keywords and category")
        for k in r.get("fields", []):
            if k not in set(keys) | {"PLATFORM", "CATEGORY"}:
                errs.append(f"threat rule reads unknown field {k!r}")
    if p["threat_default"].get("level") not in levels:
        errs.append("threat_default level not in threat_levels")
    for lvl in levels:
        if not p["recommendations"].get(lvl):
            errs.append(f"no recommendations for {lvl}")
    return errs


def load_all() -> dict[str, dict]:
    profiles = {}
    for pid in ORDER:
        p = json.loads((PROFILE_DIR / f"{pid}.json").read_text(encoding="utf-8"))
        errs = validate(p)
        if errs:
            raise ValueError(f"profile {pid}: " + "; ".join(errs))
        if p["id"] != pid:
            raise ValueError(f"profile file {pid}.json declares id {p['id']!r}")
        profiles[pid] = p
    for dom, pid in DOMAIN_DEFAULT.items():
        if profiles[pid]["domain"] != dom:
            raise ValueError(f"DOMAIN_DEFAULT[{dom}] = {pid}, which is a {profiles[pid]['domain']} profile")
    return profiles


def public(p: dict) -> dict:
    """What the browser needs to draw the profile picker and area list."""
    return {
        "id": p["id"], "branch": p["branch"], "short": p["short"], "name": p["name"],
        "domain": p["domain"], "summary": p["summary"], "area_label": p["area_label"],
        "threat_label": p["threat_label"], "threat_levels": p["threat_levels"],
        "areas": [{"id": a["id"], "name": a["name"], "designation": a["designation"]}
                  for a in p["areas"]],
        "known_platforms": p["known_platforms"],
    }
