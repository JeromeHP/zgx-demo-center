"""Map each schema era's raw ArcGIS records onto one unified row.

Louisville's 311 layers come in five schema families:
  A  2010-2017            council_district, status, closed_datetime (none in 2016), latitude/longitude
  B  2018 - Jun 14 2019   status_description, lat/long, no closed date
  C  Jun 18 - Dec 18 2019 closed_date, service_subtype, asset_address, no description
  D  2020-2021            Accela export: Record__, Record_Type, Opened_Date, street parts,
                          Related_Records -- no coordinates and no closed date
  E  2022-2026            the current Open311-style schema

Phase 1 implements E. A-D raise until Phase 3 adds them with the service
crosswalk and Era D geocoding, so a config that enables them fails loudly
instead of building a half-empty table.

Every adapter returns the same keys (UNIFIED_KEYS). Dates arrive as epoch
milliseconds of LOCAL midnight -- 04:00Z in summer, 05:00Z in winter, every
row -- so they are converted to Louisville's calendar date and kept as DATEs.
The source carries no time of day; nothing downstream may pretend it does.
"""

from __future__ import annotations

import datetime as dt
import re
from zoneinfo import ZoneInfo

LOCAL_TZ = ZoneInfo("America/New_York")  # Louisville / Jefferson County is Eastern time

# Jefferson County plus a margin (the river, southern Indiana edge). Anything
# outside is a bad geocode, not a Louisville request.
REGION = {"lat": (37.80, 38.60), "lon": (-86.30, -85.20)}
COUNCIL_DISTRICTS = range(1, 27)  # Louisville Metro Council has 26 districts

UNIFIED_KEYS = (
    "rid", "era", "layer", "source_oid", "requested_date", "closed_date", "status",
    "service_name_raw", "agency", "channel", "description", "address", "zip",
    "council_district", "lat", "lon", "geo_quality",
)


def local_date(ms) -> dt.date | None:
    if ms is None:
        return None
    try:
        return dt.datetime.fromtimestamp(float(ms) / 1000, dt.timezone.utc).astimezone(LOCAL_TZ).date()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


# Whole-field values that carry no information. "undefined" is a JavaScript
# null leaking out of the city's intake form: 2,796 descriptions in 2025.
JUNK_TEXT = {"undefined", "null", "none", "no", "no answer", "n/a", "na"}


def clean(v) -> str | None:
    """Strip, collapse internal whitespace, and turn '' into NULL."""
    if v is None:
        return None
    s = re.sub(r"\s+", " ", str(v)).strip()
    return s or None


def clean_text(v) -> str | None:
    """clean(), plus placeholder values like 'undefined' become NULL."""
    s = clean(v)
    return None if s is None or s.lower() in JUNK_TEXT else s


def district(v) -> int | None:
    """'15' -> 15. The source also has '0', '10, 4' and NULL; the first
    in-range number wins, anything else is NULL."""
    m = re.match(r"\s*(\d+)", str(v or ""))
    n = int(m.group(1)) if m else None
    return n if n in COUNCIL_DISTRICTS else None


def zip5(v) -> str | None:
    m = re.match(r"\s*(\d{5})", str(v or ""))
    return m.group(1) if m else None


def coords(lat, lon) -> tuple[float | None, float | None, str]:
    """(lat, lon, geo_quality). 0,0 and out-of-county points are 'none'. A
    shared placeholder point is in-county, so it is caught later, in the build,
    by how many rows pile onto it."""
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return None, None, "none"
    if not (REGION["lat"][0] <= lat <= REGION["lat"][1] and REGION["lon"][0] <= lon <= REGION["lon"][1]):
        return None, None, "none"
    return lat, lon, "source"


def _status(raw, closed) -> str | None:
    s = (clean(raw) or "").upper()
    if s in ("OPEN", "CLOSED"):
        return s
    return "CLOSED" if closed else (s or None)


def _channel(raw) -> str | None:
    s = clean(raw)
    return {"PHONE": "Phone"}.get(s or "", s)


def adapt_e(a: dict, g: dict | None, layer: str) -> dict:
    lat, lon = a.get("latitude"), a.get("longitude")
    if (lat in (None, 0) or lon in (None, 0)) and g:
        lat, lon = g.get("y"), g.get("x")
    lat, lon, quality = coords(lat, lon)
    closed = local_date(a.get("closed_date"))
    return {
        "rid": clean(a.get("service_request_id")),
        "era": "E",
        "layer": layer,
        "source_oid": a.get("ObjectId") if a.get("ObjectId") is not None else a.get("FID"),
        "requested_date": local_date(a.get("requested_datetime")),
        "closed_date": closed,
        "status": _status(a.get("status_description"), closed),
        "service_name_raw": clean(a.get("service_name")),
        "agency": clean(a.get("agency_responsible")),
        "channel": _channel(a.get("source")),
        "description": clean_text(a.get("description")),
        "address": clean(a.get("address")),
        "zip": zip5(a.get("zip_code")),
        "council_district": district(a.get("council_district")),
        "lat": lat, "lon": lon, "geo_quality": quality,
    }


def _not_yet(era: str):
    def adapter(a, g, layer):
        raise NotImplementedError(f"era {era} ({layer}) has no adapter yet -- Phase 3 adds A-D")
    return adapter


ADAPTERS = {"A": _not_yet("A"), "B": _not_yet("B"), "C": _not_yet("C"), "D": _not_yet("D"), "E": adapt_e}
