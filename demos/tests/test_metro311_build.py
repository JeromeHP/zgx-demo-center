"""Louisville 311 install-time build: era adapters, masking, the catalog, and
the placeholder-coordinate fix.

The pure-Python parts run anywhere. The end-to-end build needs duckdb, h3 and
pyarrow (the demo image has them) and skips without them.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

eras, pii_mask, catalog = load("backend.build.eras", "backend.pii_mask", "backend.catalog")

DEMO = Path(__file__).resolve().parents[1] / "louisville-311"


def _ms(utc: str) -> int:
    return int(dt.datetime.fromisoformat(utc).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def test_dates_are_louisville_calendar_days_in_summer_and_winter():
    """The source stores local midnight as epoch ms: 04:00Z under EDT, 05:00Z
    under EST (measured on every 2025 row). A naive UTC .date() would be right
    by luck; anything that shifts by a few hours would move a request a day."""
    assert eras.local_date(_ms("2025-07-04T04:00:00")) == dt.date(2025, 7, 4)
    assert eras.local_date(_ms("2025-01-15T05:00:00")) == dt.date(2025, 1, 15)
    assert eras.local_date(_ms("2025-01-15T03:00:00")) == dt.date(2025, 1, 14)
    assert eras.local_date(None) is None


@pytest.mark.parametrize("raw,want", [("15", 15), (" 7", 7), ("10, 4", 10), ("0", None), ("27", None),
                                      (None, None), ("", None), ("abc", None)])
def test_council_district_parsing(raw, want):
    assert eras.district(raw) == want


def test_coordinates_outside_the_county_are_dropped():
    assert eras.coords(38.25, -85.75) == (38.25, -85.75, "source")
    assert eras.coords(0, 0)[2] == "none"
    assert eras.coords(39.1, -84.5)[2] == "none"   # Cincinnati
    assert eras.coords(None, -85.7)[2] == "none"


def test_era_e_adapter_maps_a_real_shaped_record():
    a = {"service_request_id": "SR-PEST-25-017351", "requested_datetime": _ms("2025-02-03T05:00:00"),
         "closed_date": None, "status_description": "OPEN", "source": "Call Center",
         "service_name": "Pest Issue", "description": "  Citizen reports   a rat issue ",
         "agency_responsible": "Louisville  Animal Services", "address": "3811 MAMARONECK RD",
         "zip_code": "40218", "council_district": "10", "latitude": 38.2, "longitude": -85.7, "ObjectId": 42}
    row = eras.adapt_e(a, {"x": -85.7, "y": 38.2}, "metro_311_2025")
    assert set(row) == set(eras.UNIFIED_KEYS)
    assert row["requested_date"] == dt.date(2025, 2, 3) and row["closed_date"] is None
    assert row["status"] == "OPEN" and row["council_district"] == 10 and row["source_oid"] == 42
    assert row["description"] == "Citizen reports a rat issue"
    assert row["agency"] == "Louisville Animal Services"
    # Falls back to the geometry when the attribute coordinates are 0.
    row = eras.adapt_e({**a, "latitude": 0, "longitude": 0}, {"x": -85.71, "y": 38.21}, "x")
    assert (row["lat"], row["lon"]) == (38.21, -85.71)


def test_eras_without_an_adapter_fail_loudly():
    with pytest.raises(NotImplementedError):
        eras.ADAPTERS["D"]({}, None, "Louisville_311_Service_Requests_2020")


@pytest.mark.parametrize("text,want", [
    ("call me at 502-555-1212 please", "call me at [phone] please"),
    ("(502) 555-1212", "[phone]"),
    ("502.555.1212 or jane.doe@example.com", "[phone] or [email]"),
    ("SR-STRT-25-0125551212", "SR-STRT-25-0125551212"),  # part of an id, not a phone
    ("1401 EARL AVE", "1401 EARL AVE"),
])
def test_contact_details_are_masked(text, want):
    assert pii_mask.mask(text)[0] == want


def test_catalog_groups_and_info_calls():
    assert catalog.group_of("Illegal Dumping") == "Solid waste"
    assert catalog.group_of("Something New") == "Other"
    assert catalog.GROUP_NAMES[-1] == "Other"
    assert catalog.is_info_only("NSR Metro Agencies") and not catalog.is_info_only("Streets")
    every = [s for svcs in catalog.GROUPS.values() for s in svcs]
    assert len(every) == len(set(every)), "a request type is in two groups"


def test_end_to_end_build_removes_the_placeholder_point(tmp_path):
    """The 2025 layer puts 53,951 address-less rows on one point. The build
    must strip that point (keeping the rows) and leave real points alone."""
    pytest.importorskip("duckdb")
    pytest.importorskip("h3")
    pytest.importorskip("pyarrow")
    (build,) = load("backend.build.build_dataset")
    import duckdb

    raw = tmp_path / "raw"
    raw.mkdir()
    day = _ms("2025-03-03T05:00:00")
    recs = []
    for i in range(600):   # info calls: no address, all on the placeholder point
        recs.append({"service_request_id": f"SR-MTRO-25-{i:06d}", "requested_datetime": day,
                     "status_description": "OPEN", "service_name": "NSR Metro Agencies",
                     "latitude": 38.2834688, "longitude": -85.7406571, "ObjectId": i})
    for i in range(600, 640):  # real requests at real addresses, a few sharing a point
        recs.append({"service_request_id": f"SR-STRT-25-{i:06d}", "requested_datetime": day,
                     "closed_date": day + 2 * 86400000, "status_description": "CLOSED",
                     "service_name": "Streets", "address": f"{i} MAIN ST",
                     "description": "Pothole, call 502-555-1212",
                     "latitude": 38.25 + (i % 4) * 0.001, "longitude": -85.75, "ObjectId": i})
    with gzip.open(raw / "t.jsonl.gz", "wt") as f:
        for a in recs:
            f.write(json.dumps({"a": a, "g": None}) + "\n")
    cfg = {"layers": [{"name": "t", "era": "E", "enabled": True, "min_rows": 600}]}
    stats = build.build(cfg, raw, tmp_path / "requests.parquet")

    assert stats["rows"] == 640 and stats["placeholder_rows"] == 600 and stats["geolocated"] == 40
    assert stats["placeholder_points"] == [{"lat": 38.283469, "lon": -85.740657, "rows": 600}]
    assert stats["masked_rows"] == 40
    c = duckdb.connect()
    got = c.execute(f"""SELECT service_group, count(*), count(lat), count(h3_10), min(days_to_close),
                        bool_and(info_only) FROM read_parquet('{tmp_path / "requests.parquet"}')
                        GROUP BY 1 ORDER BY 1""").fetchall()
    assert got == [("Info call (NSR)", 600, 0, 0, None, True), ("Streets & traffic", 40, 40, 40, 2, False)]


def test_min_rows_guards_a_short_layer(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("h3")
    pytest.importorskip("pyarrow")
    (build,) = load("backend.build.build_dataset")
    raw = tmp_path / "raw"
    raw.mkdir()
    with gzip.open(raw / "t.jsonl.gz", "wt") as f:
        f.write(json.dumps({"a": {"service_request_id": "x", "ObjectId": 1}, "g": None}) + "\n")
    with pytest.raises(ValueError, match="below min_rows"):
        build.build({"layers": [{"name": "t", "era": "E", "enabled": True, "min_rows": 10}]},
                    raw, tmp_path / "out.parquet")
