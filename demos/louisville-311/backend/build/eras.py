"""Map each schema era's raw ArcGIS records onto one unified row.

Louisville's 311 layers come in five schema families (profiled 2026-11-13):

  A  2010-2016            legacy type CODES ("HIGH GRASS WEEDS"); a time of day; lat/long as
                          strings; address "4906 CREST CT , SHIVELY, KY, 40216"; closed_datetime
                          exists but is EMPTY in every year; status OPEN/CLOSED
  B  2017 - Jun 14 2019   as A with other field names (status_description, lat/long), plus status
                          codes (WOCOM, CASE, PCKUP...); no closed date. (2017 was first taken for
                          A; its fields say B.)
  C  Jun 18 - Dec 18 2019 service_subtype = the modern type, service_name a category; closed_date
                          (closed ones only); NO description field; lat/long on a third of rows;
                          intersections in asset_address; 71% "OPEN" (an export snapshot)
  D  2020-2021            Accela export: Record__, Record_Type (modern names, plus "CRM"),
                          Opened_Date, street parts -- NO coordinates and NO closed date; staff
                          names in Created_By / Assigned_to_Staff (dropped here)
  E  2022-2026            the current Open311-style schema

What A and B call a description is the type's catalogue line ("EXTERIOR
STRUCTURE VIOLATION, EXTVI") -- one per type, the same on every row, never the
resident's words. It is dropped here (the crosswalk keeps it per type), so a
text search cannot "find" rats in 2012 because a catalogue line mentions them.

The type crosswalk (legacy code -> modern type), geocoding for C and D, and the
district under today's boundaries happen in build_dataset.py, over all rows.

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
    "rid", "era", "layer", "source_oid", "requested_date", "requested_hour", "closed_date", "status",
    "status_raw", "service_name_raw", "agency", "channel", "description", "address", "zip",
    "council_district", "lat", "lon", "geo_quality",
)


def _local(ms) -> dt.datetime | None:
    if ms is None or ms == "":
        return None
    try:
        return dt.datetime.fromtimestamp(float(ms) / 1000, dt.timezone.utc).astimezone(LOCAL_TZ)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def local_date(ms) -> dt.date | None:
    t = _local(ms)
    return t.date() if t else None


def local_hour(ms) -> int | None:
    """Hour of day in Louisville, from a true UTC instant (era B). Later eras
    store local midnight, which is a date, not 00:00."""
    t = _local(ms)
    return t.hour if t else None


def _wall(ms) -> dt.datetime | None:
    """Era A (2010-2016) stores Louisville's WALL-CLOCK time labelled as UTC:
    its requests peak at "07-18Z", which is the call centre's day, while 2017 on
    peaks at 11-22Z (the same day in true UTC). Measured on every year's layer;
    reading era A as true UTC put the morning rush at 3-4 AM and moved late
    calls to the previous day."""
    if ms is None or ms == "":
        return None
    try:
        return dt.datetime.fromtimestamp(float(ms) / 1000, dt.timezone.utc).replace(tzinfo=None)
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
    if s and s.upper() == "UNKNOWN":
        return None
    return {"PHONE": "Phone", "EMAIL": "Email", "WEB": "Web"}.get(s or "", s)


# Era B's status codes, read from the 2018 layer. OPEN/CLOSED in a layer this
# old is what that system's export said, not a backlog today.
B_OPEN = {"OPEN", "CASE", "INSPT", "CUST"}
B_CLOSED = {"CLOSED", "WOCOM", "WOCOB", "NOTED", "PCKUP", "INFO", "NOPRB", "CCASE", "INSUF", "DUPLI", "LETTR",
            "NOFRTH", "REFER", "NOMSD"}
# Era D's Accela statuses (2020-21). Nearly half the rows have none (info calls).
D_OPEN = {"received", "in progress", "assigned", "submitted", "work order", "enforcement",
          "address validation required"}


def _status_b(raw) -> str | None:
    s = (clean(raw) or "").upper()
    return "OPEN" if s in B_OPEN else "CLOSED" if s in B_CLOSED else None


def _status_d(raw) -> str | None:
    s = (clean(raw) or "").lower()
    if not s:
        return None
    if s.startswith(("closed", "complete")) or s == "duplicate":
        return "CLOSED"
    return "OPEN" if s in D_OPEN else None


_LEGACY_ADDRESS = re.compile(r"^(?P<street>[^,]*?)\s*,\s*(?P<city>[^,]*?)\s*,\s*KY\s*(?:,\s*(?P<zip>\d{5}))?", re.I)


def legacy_address(v) -> tuple[str | None, str | None]:
    """'4906 CREST CT , SHIVELY, KY, 40216' -> ('4906 CREST CT', '40216').
    The city part (SHIVELY, JEFFERSONTOWN...) is one of Louisville Metro's small
    cities; the ZIP says more and the street is what geocodes."""
    s = clean(v)
    if not s:
        return None, None
    m = _LEGACY_ADDRESS.match(s)
    if not m:
        return s, None
    return clean(m.group("street")), m.group("zip")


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
        "requested_hour": None,
        "closed_date": closed,
        "status": _status(a.get("status_description"), closed),
        "status_raw": clean(a.get("status_description")),
        "service_name_raw": clean(a.get("service_name")),
        "agency": clean(a.get("agency_responsible")),
        "channel": _channel(a.get("source")),
        "description": clean_text(a.get("description")),
        "address": clean(a.get("address")),
        "zip": zip5(a.get("zip_code")),
        "council_district": district(a.get("council_district")),
        "lat": lat, "lon": lon, "geo_quality": quality,
    }


def _adapt_ab(a: dict, layer: str, era: str, status_raw, status: str | None, lat, lon) -> dict:
    lat, lon, quality = coords(lat, lon)
    if era == "A":   # wall clock labelled UTC (see _wall)
        t = _wall(a.get("requested_datetime"))
        day, hour = (t.date(), t.hour) if t else (None, None)
        closed = _wall(a.get("closed_datetime"))
        closed = closed.date() if closed else None
    else:            # true UTC
        day, hour = local_date(a.get("requested_datetime")), local_hour(a.get("requested_datetime"))
        closed = local_date(a.get("closed_datetime"))
    address, zp = legacy_address(a.get("address"))
    return {
        "rid": clean(a.get("service_request_id")),
        "era": era,
        "layer": layer,
        "source_oid": a.get("ObjectId") if a.get("ObjectId") is not None else a.get("FID"),
        "requested_date": day,
        "requested_hour": hour,
        # closed_datetime is present in 2010-2015 and empty in every one of them.
        "closed_date": closed,
        "status": status,
        "status_raw": clean(status_raw),
        "service_name_raw": clean(a.get("service_name")),
        "agency": clean(a.get("agency_responsible")),
        "channel": _channel(a.get("source")),
        "description": None,          # the type's catalogue line, not the resident's words (module doc)
        "address": address,
        "zip": zp,
        "council_district": district(a.get("council_district")),
        "lat": lat, "lon": lon, "geo_quality": quality,
    }


def adapt_a(a: dict, g: dict | None, layer: str) -> dict:
    s = (clean(a.get("status")) or "").upper()
    return _adapt_ab(a, layer, "A", a.get("status"), s if s in ("OPEN", "CLOSED") else None,
                     a.get("latitude"), a.get("longitude"))


def adapt_b(a: dict, g: dict | None, layer: str) -> dict:
    return _adapt_ab(a, layer, "B", a.get("status_description"), _status_b(a.get("status_description")),
                     a.get("lat"), a.get("long"))


def adapt_c(a: dict, g: dict | None, layer: str) -> dict:
    lat, lon, quality = coords(a.get("lat"), a.get("long"))
    closed = local_date(a.get("closed_date"))
    return {
        "rid": clean(a.get("service_request_id")),
        "era": "C",
        "layer": layer,
        "source_oid": a.get("FID") if a.get("FID") is not None else a.get("ObjectId"),
        "requested_date": local_date(a.get("requested_datetime")),
        "requested_hour": None,
        "closed_date": closed,
        "status": _status(a.get("status_description"), closed),
        "status_raw": clean(a.get("status_description")),
        # service_subtype carries the modern type; service_name is a coarser category.
        "service_name_raw": clean(a.get("service_subtype")) or clean(a.get("service_name")),
        "agency": clean(a.get("agency_responsible")),
        "channel": _channel(a.get("source")),
        "description": None,          # this layer has no description field
        "address": clean(a.get("address")) or clean(a.get("asset_address")),
        "zip": None,
        "council_district": None,     # no district field either; build fills district_now
        "lat": lat, "lon": lon, "geo_quality": quality,
    }


def _department(v) -> str | None:
    """'LJCMG/CODE/PROPMNT/PM/NA/NA/NA' -> 'CODE/PROPMNT/PM'."""
    s = clean(v)
    if not s:
        return None
    parts = [x for x in s.split("/") if x and x.upper() != "NA"]
    if parts and parts[0].upper() == "LJCMG":   # Louisville/Jefferson County Metro Government
        parts = parts[1:]
    return "/".join(parts) or None


def adapt_d(a: dict, g: dict | None, layer: str) -> dict:
    num = a.get("Street__")
    parts = [str(int(num)) if isinstance(num, (int, float)) or str(num or "").isdigit() else clean(num),
             clean(a.get("Dir")), clean(a.get("Street_Name")), clean(a.get("Type"))]
    street = clean(" ".join(p for p in parts if p))
    # Created_By and Assigned_to_Staff are staff names: never read, never stored.
    return {
        "rid": clean(a.get("Record__")),
        "era": "D",
        "layer": layer,
        "source_oid": a.get("ObjectId") if a.get("ObjectId") is not None else a.get("FID"),
        "requested_date": local_date(a.get("Opened_Date")),
        "requested_hour": None,
        "closed_date": None,          # the export has none
        "status": _status_d(a.get("Status")),
        "status_raw": clean(a.get("Status")),
        "service_name_raw": clean(a.get("Record_Type")),
        "agency": _department(a.get("Assigned_to_Department")),
        "channel": None,
        "description": clean_text(a.get("Description")),
        "address": street.upper() if street else None,
        "zip": None,
        "council_district": None,
        "lat": None, "lon": None, "geo_quality": "none",   # geocoded from the address in the build
    }


ADAPTERS = {"A": adapt_a, "B": adapt_b, "C": adapt_c, "D": adapt_d, "E": adapt_e}
