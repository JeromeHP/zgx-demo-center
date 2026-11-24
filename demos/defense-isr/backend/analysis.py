"""Prompt building and reply parsing for the ISR Analyst. No I/O here.

Two model calls per Auto run, one per manual run:

  1. route  -- "is the subject a vessel, an aircraft, a ground vehicle, or none
               of those?"  Short, answered in two lines, parsed strictly.
  2. report -- the chosen profile's prompt: its fields, plus a threat level on
               the profile's own scale, a confidence and one recommendation.

The model's threat level is used only if it is exactly one of the profile's
levels, and the profile's keyword rules act as a floor under it: a level from
another scale, two levels at once or an empty line is replaced by the rules,
and a level lower than what the model's own report triggers is raised. The
report says which of the two decided. A 7B model is usually right and
occasionally contradicts itself; the report should never pass off a guess as
a reading.
"""

from __future__ import annotations

import math
import random
import re
import string
from datetime import datetime, timezone

ROUTE_PROMPT = """Look at this image and decide what its main subject is.

MARITIME = a ship, boat, submarine or other vessel on or in the water
AIR = an aircraft, helicopter or drone, flying or on the ground
GROUND = a land vehicle: tank, armored vehicle, artillery, rocket launcher, truck or other ground equipment
NONE = none of these (only people, buildings, landscape, documents, animals or unrelated objects)

Answer in exactly two lines and nothing else:
DOMAIN: <MARITIME, AIR, GROUND or NONE>
REASON: <one short sentence naming what you see>"""

_DOMAIN_WORDS = {
    "MARITIME": "maritime", "SEA": "maritime", "NAVAL": "maritime", "VESSEL": "maritime",
    "AIR": "air", "AIRCRAFT": "air",
    "GROUND": "ground", "LAND": "ground",
    "NONE": "none",
}

REPORT_KEYS_HEAD = ("PLATFORM", "CATEGORY")
REPORT_KEYS_TAIL = ("THREAT_LEVEL", "THREAT_REASON", "CONFIDENCE", "CONFIDENCE_REASON",
                    "RECOMMENDATION")
CONFIDENCE_LEVELS = ("HIGH", "MEDIUM", "LOW")


# ── routing ──────────────────────────────────────────────────────────────────

def parse_route(text: str) -> dict:
    """{domain: maritime|air|ground|none|None, reason, parsed}. domain None means
    the reply could not be read -- distinct from the model saying NONE."""
    fields = parse_fields(text, ("DOMAIN", "REASON"))
    raw = fields.get("DOMAIN", "")
    found = {_DOMAIN_WORDS[w] for w in re.findall(r"[A-Z]+", raw.upper()) if w in _DOMAIN_WORDS}
    domain = found.pop() if len(found) == 1 else None
    return {"domain": domain, "reason": fields.get("REASON", "").strip(), "parsed": domain is not None}


# ── report prompt ────────────────────────────────────────────────────────────

def area_of(profile: dict, area_id: str | None) -> dict:
    for a in profile["areas"]:
        if a["id"] == area_id:
            return a
    return profile["areas"][0]


def build_prompt(profile: dict, area: dict, custom_instructions: str = "") -> str:
    """The descriptions and the answer template are deliberately separate: with
    `KEY: <description>` lines, qwen2.5vl:7b copied the descriptions back as
    its answers (AIRFRAME: "wings, tail, engines, canopy, markings")."""
    platforms = "\n".join(f"- {group}: {', '.join(names)}"
                          for group, names in profile["known_platforms"].items())
    levels = ", ".join(profile["threat_levels"])
    categories = "; ".join(dict.fromkeys(r["category"] for r in profile["threat_rules"]))
    meanings = [
        ("PLATFORM", "one specific platform or class (not a list heading): the exact name from the list above if one matches, otherwise a short description of what it is"),
        ("CATEGORY", f"the closest of: {categories}; or your own short category"),
        *[(f["key"], f["ask"]) for f in profile["fields"]],
        ("THREAT_LEVEL", f"exactly one of {levels}. {profile['threat_guidance']}"),
        ("THREAT_REASON", "one sentence based on what you see, consistent with your other answers"),
        ("CONFIDENCE", "HIGH, MEDIUM or LOW"),
        ("CONFIDENCE_REASON", "one sentence"),
        ("RECOMMENDATION", f"one specific action for {profile['branch']} personnel"),
    ]
    guide = "\n".join(f"- {k}: {m}" for k, m in meanings)
    template = "\n".join(f"{k}:" for k, _ in meanings)
    extra = f"\nADDITIONAL INSTRUCTIONS FROM THE OPERATOR: {custom_instructions.strip()}\n" \
        if custom_instructions.strip() else ""
    return f"""{profile['mission']}

{profile['area_label'].upper()}: {area['name']} ({area['designation']}). Nearby: {', '.join(area['landmarks'])}.

KNOWN PLATFORMS:
{platforms}
{extra}
WHAT EACH REPORT LINE MEANS ({profile['threat_label']} is THREAT_LEVEL):
{guide}

Look at the image. Base every answer only on what you can see; if something cannot be seen, write NOT VISIBLE.
Write your own observations after each colon. Do not copy the descriptions above.
Reply with exactly these lines, in this order, and nothing else:
{template}"""


def strip_parroted(profile: dict, parsed: dict) -> dict:
    """Blank any answer that is mostly its own description echoed back. Left in,
    an echoed ask like "main gun, turret, missile or rocket pods" would also
    trip the threat rules on words the model never said about this image.

    "Mostly": 3+ words, and at least 80% of them appear in the description.
    Seen live: FLIGHT_STATUS "airborne, rough altitude and flight profile"."""
    words = lambda t: re.findall(r"[a-z]+", t.lower())
    out = dict(parsed)
    for f in profile["fields"]:
        val = words(parsed.get(f["key"], ""))
        ask = set(words(f["ask"]))
        if len(val) >= 3 and sum(w in ask for w in val) / len(val) >= 0.8:
            out[f["key"]] = ""
    return out


def report_keys(profile: dict) -> tuple[str, ...]:
    return REPORT_KEYS_HEAD + tuple(f["key"] for f in profile["fields"]) + REPORT_KEYS_TAIL


def platform_name(profile: dict, parsed: dict) -> str:
    """The model's PLATFORM, unless it is empty or just (part of) a list heading
    echoed back -- "U.S. surface combatant", "U.S. carriers" -- in which case
    the first observation field ("destroyer", "Nimitz-class aircraft carrier")
    is the better name for what is in the picture."""
    plat = (parsed.get("PLATFORM") or "").strip()
    norm = lambda t: " ".join(w.rstrip("s") for w in re.sub(r"[^a-z ]", "", t.lower()).split())
    headings = [norm(g) for g in profile["known_platforms"]]
    if not plat or plat.upper() in ("UNKNOWN", "NOT VISIBLE", "NONE") \
            or any(h.startswith(norm(plat)) for h in headings):
        return parsed.get(profile["fields"][0]["key"], "").strip() or "UNKNOWN"
    return plat


# ── parsing ──────────────────────────────────────────────────────────────────

_LEAD = re.compile(r"^[\s>*#\-•\d.)]*")


def _clean(v: str) -> str:
    v = v.strip().strip("*").strip()
    if len(v) >= 2 and v[0] in "[<(" and v[-1] in "]>)":
        v = v[1:-1].strip()
    return v


def parse_fields(text: str, keys) -> dict[str, str]:
    """KEY: value lines → {KEY: value}. Tolerates markdown bullets/bold, spaces
    for underscores, and values that wrap onto following lines."""
    pats = sorted(keys, key=len, reverse=True)
    rx = {k: re.compile(r"^" + re.escape(k).replace("_", r"[_ ]") + r"\**\s*:\s*(.*)$", re.I)
          for k in pats}
    out: dict[str, str] = {}
    last = None
    for line in text.splitlines():
        body = _LEAD.sub("", line).lstrip("*").strip()
        if not body:
            continue
        for k in pats:
            m = rx[k].match(body)
            if m:
                last = k
                out[k] = m.group(1).strip()
                break
        else:
            if last is not None:
                out[last] = (out[last] + " " + body).strip()
    return {k: _clean(v) for k, v in out.items()}


def pick_level(raw: str, allowed) -> str | None:
    """The single allowed level named in `raw`, or None if zero or several."""
    words = re.findall(r"[A-Z]+", (raw or "").upper())
    hits = []
    for w in words:
        if w in allowed and w not in hits:
            hits.append(w)
    return hits[0] if len(hits) == 1 else None


_NEGATION = re.compile(r"\b(no|not|none|without|nor|never|absence of|lack of|free of)\b")


def _negated(text: str, pos: int) -> bool:
    """Is the match at `pos` inside a negated clause ("no signs of distress",
    "not overloaded")? Looks back to the start of the clause only."""
    start = max(text.rfind(c, 0, pos) for c in ".;:|")
    return bool(_NEGATION.search(text[start + 1:pos]))


def apply_rules(profile: dict, text: str | dict) -> dict:
    """First matching rule wins: rules are ordered by precedence. Each profile's
    first rule is its friendly rule, and it lists the branch's own platform
    names: without them "Arleigh Burke-class destroyer" matched the combatant
    rule and a U.S. destroyer the model had rightly rated NONE was raised to
    HIGH. A friendly match only stops the floor from raising the level; it
    never lowers what the model said."""
    for rule in profile["threat_rules"]:
        # A rule may name the observations it reads: the Coast Guard life-at-risk
        # rule reads SAR_INDICATORS, so "overcrowded deck ... suggesting
        # smuggling" in LE_INDICATORS no longer makes a boarding a rescue.
        if isinstance(text, dict):
            keys = rule.get("fields") or [k for k in text if k not in REPORT_KEYS_TAIL]
            # " | " is a clause boundary for _negated: one field's "NOT VISIBLE"
            # must not negate a keyword in the next field.
            low = " | ".join(text.get(k, "") for k in keys).lower()
        else:
            low = text.lower()
        for kw in rule["keywords"]:
            pat = r"(?<![a-z])" + re.escape(kw.strip().lower()) + r"(?:e?s)?(?![a-z])"
            if any(not _negated(low, m.start()) for m in re.finditer(pat, low)):
                return {"level": rule["level"], "category": rule["category"], "matched": kw.strip()}
    d = profile["threat_default"]
    return {"level": d["level"], "category": d["category"], "matched": None}


def decide_threat(profile: dict, parsed: dict) -> dict:
    """The model's level, with the profile's rules as a floor.

    - Model level off the profile's scale (or missing, or two at once): rules decide.
    - Model level below what its own report triggers in the rules: rules raise it.
      (Seen live: PAYLOAD "bombs", THREAT_REASON "unarmed", level LOW.)
    - Otherwise the model's level stands; rules never lower it.
    """
    levels = profile["threat_levels"]
    rule = apply_rules(profile, parsed)
    said = parsed.get("THREAT_LEVEL", "")
    level = pick_level(said, levels)
    base = {"levels": levels, "label": profile["threat_label"], "model_said": said,
            "rule_matched": rule["matched"]}
    why = f"its report mentions “{rule['matched']}”" if rule["matched"] else "no rule matched; profile default"
    if level is None:
        return {**base, "level": rule["level"], "source": "rules", "category": rule["category"],
                "reason": f"Model level “{said or 'missing'}” is not on the {profile['short']} "
                          f"scale; the {profile['short']} profile rules set {rule['level']} ({why})."}
    if levels.index(rule["level"]) > levels.index(level):
        return {**base, "level": rule["level"], "source": "rules", "category": rule["category"],
                "reason": f"Model said {level}, but {why}, which the {profile['short']} profile "
                          f"rates {rule['level']}. Raised to {rule['level']}. "
                          f"Model's reason: {parsed.get('THREAT_REASON', '') or '—'}"}
    return {**base, "level": level, "source": "model", "reason": parsed.get("THREAT_REASON", ""),
            "category": parsed.get("CATEGORY") or rule["category"]}


def recommendations(profile: dict, level: str, parsed: dict, custom_instructions: str = "") -> list[dict]:
    recs = [{"text": t, "source": "profile"} for t in profile["recommendations"][level]]
    model_rec = parsed.get("RECOMMENDATION", "").strip()
    if model_rec and model_rec.upper() not in ("NONE", "N/A", "UNKNOWN"):
        recs.append({"text": model_rec, "source": "model"})
    recs += [{"text": t, "source": "profile"} for t in profile["standing_recommendations"]]
    if custom_instructions.strip():
        recs.append({"text": custom_instructions.strip(), "source": "operator"})
    return recs


def confidence(parsed: dict) -> dict:
    lvl = pick_level(parsed.get("CONFIDENCE", ""), CONFIDENCE_LEVELS)
    return {"level": lvl or "UNSTATED", "reason": parsed.get("CONFIDENCE_REASON", "")}


# ── synthetic position ───────────────────────────────────────────────────────

def _dms(deg: float, is_lat: bool) -> str:
    hemi = ("N" if deg >= 0 else "S") if is_lat else ("E" if deg >= 0 else "W")
    deg = abs(deg)
    d = int(deg)
    m_full = (deg - d) * 60
    m = int(m_full)
    s = (m_full - m) * 60
    return f"{d}°{m:02d}'{s:04.1f}\"{hemi}"


def _relative_to_centre(area: dict, lat: float, lon: float) -> str:
    """Bearing and distance from the area's centre, computed from the point
    itself. (It used to name a random landmark at a random range, which put a
    point near 17°N 140°E "34 nm SW of Taiwan Strait".)"""
    lat0 = sum(area["lat_range"]) / 2
    lon0 = sum(area["lon_range"]) / 2
    dy = (lat - lat0) * 60.0
    dx = (lon - lon0) * 60.0 * math.cos(math.radians((lat + lat0) / 2))
    dist = math.hypot(dx, dy)
    if dist < 1:
        return f"at the centre of {area['name']}"
    brg = (math.degrees(math.atan2(dx, dy)) + 360) % 360
    point = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((brg + 22.5) // 45) % 8]
    return f"{dist:.0f} nm {point} ({brg:03.0f}°) of {area['name']} centre"


def synthetic_location(profile: dict, area: dict, rng: random.Random | None = None) -> dict:
    """A random point inside the area. Never derived from the image, and labelled so."""
    rng = rng or random.Random()
    lat = rng.uniform(*area["lat_range"])
    lon = rng.uniform(*area["lon_range"])
    zone = int((lon + 180) / 6) + 1
    band = "CDEFGHJKLMNPQRSTUVWXX"[max(0, min(20, int((lat + 80) / 8)))]
    square = "".join(rng.choices(string.ascii_uppercase[:8], k=2))
    loc = {
        "synthetic": True,
        "coordinates_dms": f"{_dms(lat, True)} {_dms(lon, False)}",
        "coordinates_decimal": {"lat": round(lat, 4), "lon": round(lon, 4)},
        "grid_reference": f"{zone:02d}{band} {square} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}",
        "relative_position": _relative_to_centre(area, lat, lon),
        "area": f"{area['name']} ({area['designation']})",
    }
    if profile["domain"] == "air":
        loc["altitude_ft"] = rng.randint(500, 35000)
    return loc


def report_id(profile: dict | None) -> str:
    prefix = profile["report_prefix"] if profile else "ISR"
    return f"{prefix}-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{random.randint(1, 9999):04d}"
