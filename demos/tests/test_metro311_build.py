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


# Real-shaped records, copied from the live layers on 2026-11-13.
ERA_A = {"council_district": "8", "service_request_id": "3655759",
         "address": "1935 GARDINER LN 45, LOUISVILLE, KY, 40205", "agency_responsible": "LOUISVILLE FIRE DEPARTMENT",
         "description": "SMOKE DETECTOR OR BATTERY", "service_name": "SMOKE DETECTOR", "source": "UNKNOWN",
         "status": "CLOSED", "closed_datetime": None, "updated_datetime": None, "longitude": "-85.68241531",
         "latitude": "38.2086688", "requested_datetime": "1262345880000", "ObjectId": "6"}
ERA_B = {"service_request_id": "4975336", "requested_datetime": "1517605020000", "source": "UNKNOWN",
         "service_name": "STREET POTHOLE", "description": "STREET POTHOLE, POTHL", "agency_responsible": "LPM",
         "address": " W OAK ST , LOUISVILLE, KY, 40210", "council_district": "6", "status_description": "WOCOM",
         "lat": "38.2363692177", "long": "-85.7752734663", "ObjectId": "9000"}
ERA_C = {"service_request_id": "SR-WDEL-19-24619", "requested_datetime": "1564372800000",
         "closed_date": "1566619200000", "source": "Call Center", "service_name": "Waste Container Request",
         "service_subtype": "Solid Waste Container Request", "agency_responsible": None, "address": None,
         "asset_address": "GARR AVE  & LAKELAND RD", "status_description": "CLOSED", "lat": None, "long": None,
         "FID": "27000"}
ERA_D = {"Record__": "SR-STRT-20-00007", "Status": "Complete-Fixed", "Record_Type": "Streets",
         "Opened_Date": 1577854800000, "Street__": 400, "Dir": "W", "Street_Name": "STILZ", "Type": "AVE",
         "Unit": "2", "Description": "Large square of pavement, call 502-555-1212", "Related_Records": None,
         "Created_By": "J SMITH", "Assigned_to_Department": "LJCMG/CODE/PROPMNT/PM/NA/NA/NA",
         "Assigned_to_Staff": "Jane Smith", "FID": 1}


def test_era_a_legacy_code_record():
    row = eras.adapt_a(ERA_A, None, "Louisville_Service_Requests_2010")
    assert set(row) == set(eras.UNIFIED_KEYS)
    # Era A stores the wall clock labelled UTC: "11:38Z" is 11:38 in Louisville (see eras._wall).
    assert row["requested_date"] == dt.date(2010, 1, 1) and row["requested_hour"] == 11
    late = eras.adapt_a({**ERA_A, "requested_datetime": str(_ms("2010-03-03T02:10:00"))}, None, "x")
    assert (late["requested_date"], late["requested_hour"]) == (dt.date(2010, 3, 3), 2)   # not the evening before
    assert row["address"] == "1935 GARDINER LN 45" and row["zip"] == "40205"
    assert row["service_name_raw"] == "SMOKE DETECTOR" and row["status"] == "CLOSED"
    assert row["description"] is None, "an era A 'description' is the type's catalogue line, not the resident's"
    assert (row["lat"], row["lon"], row["geo_quality"]) == (38.2086688, -85.68241531, "source")
    assert row["channel"] is None and row["council_district"] == 8 and row["closed_date"] is None


def test_era_b_status_codes_and_a_street_with_no_number():
    row = eras.adapt_b(ERA_B, None, "Louisville_311_Service_Requests_2018")
    assert row["status"] == "CLOSED" and row["status_raw"] == "WOCOM"          # work order complete
    assert row["requested_hour"] == 15    # era B is true UTC: 2018-02-02 20:57Z = 15:57 EST
    assert row["address"] == "W OAK ST" and row["zip"] == "40210" and row["era"] == "B"
    assert eras.adapt_b({**ERA_B, "status_description": "INSPT"}, None, "x")["status"] == "OPEN"
    assert eras.adapt_b({**ERA_B, "status_description": "ZZZZ"}, None, "x")["status"] is None


def test_era_c_takes_the_type_from_the_subtype_and_the_intersection_from_asset_address():
    row = eras.adapt_c(ERA_C, None, "311_Service_Requests_June_18th_2019_to_December_18th_2019")
    assert row["service_name_raw"] == "Solid Waste Container Request"
    assert row["address"] == "GARR AVE & LAKELAND RD" and row["description"] is None
    assert row["closed_date"] == dt.date(2019, 8, 24) and row["status"] == "CLOSED"
    assert row["lat"] is None and row["geo_quality"] == "none" and row["council_district"] is None


def test_era_d_rebuilds_the_address_and_never_keeps_staff_names():
    row = eras.adapt_d(ERA_D, None, "Louisville_311_Service_Requests_2020")
    assert row["address"] == "400 W STILZ AVE" and row["status"] == "CLOSED" and row["status_raw"] == "Complete-Fixed"
    assert row["agency"] == "CODE/PROPMNT/PM" and row["requested_date"] == dt.date(2020, 1, 1)
    assert row["lat"] is None and row["closed_date"] is None
    assert "Smith" not in json.dumps(row, default=str) and "SMITH" not in json.dumps(row, default=str)
    assert eras.adapt_d({**ERA_D, "Status": "In Progress"}, None, "x")["status"] == "OPEN"
    assert eras.adapt_d({**ERA_D, "Status": None}, None, "x")["status"] is None
    assert eras.adapt_d({**ERA_D, "Street__": None}, None, "x")["address"] == "W STILZ AVE"


def test_every_era_has_an_adapter():
    assert set(eras.ADAPTERS) == set("ABCDE")


@pytest.mark.parametrize("raw,want", [
    ("2044 MIDLAND AVE 4", "2044 MIDLAND AVE"), ("2044 Midland Ave", "2044 MIDLAND AVE"),
    ("12 ELM ST APT 3B", "12 ELM ST"), ("GARR AVE  &LAKELAND RD", "GARR AVE & LAKELAND RD"), (None, None)])
def test_address_keys(raw, want):
    (address,) = load("backend.build.address")
    assert address.norm_address(raw) == want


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


def _gz(path, recs):
    with gzip.open(path, "wt") as f:
        for a in recs:
            f.write(json.dumps({"a": a, "g": None}) + "\n")


def _multi_era(tmp_path, extra_a=()):
    """2025 (agents) with real points and a recorded district 4; 2020 (era D,
    no coordinates) at addresses the 2025 rows locate; 2010 (era A) with
    legacy codes."""
    raw = tmp_path / "raw"
    raw.mkdir()
    day = _ms("2025-03-03T05:00:00")
    e = [{"service_request_id": f"SR-STRT-25-{i:06d}", "requested_datetime": day, "status_description": "OPEN",
          "service_name": "Streets", "address": f"{i} MAIN ST", "council_district": "4",
          "latitude": 38.25 + i * 1e-5, "longitude": -85.75, "ObjectId": i} for i in range(600, 640)]
    # An agent-layer request with an address but no point: must stay exactly as published.
    e.append({"service_request_id": "SR-STRT-25-999999", "requested_datetime": day, "status_description": "OPEN",
              "service_name": "Streets", "address": "600 MAIN ST", "ObjectId": 999})
    _gz(raw / "e25.jsonl.gz", e)
    d = [{**ERA_D, "Record__": f"SR-D-{i}", "Street__": n, "Dir": None, "Street_Name": "MAIN", "Type": "ST",
          "Record_Type": rt, "FID": i}
         for i, (n, rt) in enumerate([(600, "Streets"), (700, "Streets"), (900, "Streets"), (610, "CRM")])]
    _gz(raw / "d20.jsonl.gz", d)
    a = [{**ERA_A, "service_request_id": str(i), "service_name": code, "ObjectId": i}
         for i, code in enumerate(["STREET POTHOLE"] * 3 + ["SNOW REMOVAL"] * 2 + list(extra_a))]
    _gz(raw / "a10.jsonl.gz", a)
    xw = tmp_path / "service_crosswalk.csv"
    xw.write_text("raw_name,modern\nSTREET POTHOLE,Streets\nSNOW REMOVAL,\nCRM,\n")
    cfg = {"layers": [{"name": "a10", "era": "A", "enabled": True, "min_rows": 1},
                      {"name": "d20", "era": "D", "enabled": True, "min_rows": 1},
                      {"name": "e25", "era": "E", "enabled": True, "agents": True, "min_rows": 1}]}
    return cfg, raw, xw


def test_multi_era_build_crosswalks_geocodes_and_votes_districts(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("h3")
    pytest.importorskip("pyarrow")
    (build,) = load("backend.build.build_dataset")
    import duckdb

    cfg, raw, xw = _multi_era(tmp_path)
    out = tmp_path / "requests.parquet"
    stats = build.build(cfg, raw, out, crosswalk=xw)
    c = duckdb.connect()
    rows = {r[0]: r[1:] for r in c.execute(f"""
        SELECT rid, service_name, type_mapping, geo_quality, district_now, council_district, lat IS NOT NULL
        FROM read_parquet('{out}')""").fetchall()}
    assert rows["SR-D-0"] == ("Streets", "as_filed", "address_match", 4, None, True)   # exact address
    assert rows["SR-D-1"][2] == "street_match" and rows["SR-D-1"][3] == 4               # 700 -> nearest, 639
    assert rows["SR-D-2"][2] == "none" and rows["SR-D-2"][3] is None                    # 900: too far
    assert rows["SR-D-3"][:2] == (build.LEGACY_TYPE, "no_modern_type")                  # CRM catch-all
    assert rows["0"][:2] == ("Streets", "crosswalk") and rows["3"][:2] == (build.LEGACY_TYPE, "no_modern_type")
    # The agents' layer is never geocoded: a published row without a point stays without one.
    assert rows["SR-STRT-25-999999"][2:] == ("none", None, None, False)
    assert stats["agent_layers"] == ["e25"] and stats["geocode"]["D"]["address_match"] == 2   # 600 and 610
    assert stats["types"]["crosswalked_rows"] == 3 and stats["types"]["legacy_only_rows"] == 3
    cov = c.execute(f"SELECT year, era, requests, has_closed_date, has_time_of_day, type_crosswalked "
                    f"FROM read_parquet('{tmp_path / 'coverage.parquet'}') ORDER BY year").fetchall()
    assert [r[:3] for r in cov] == [(2010, "A", 5), (2020, "D", 4), (2025, "E", 41)]
    assert cov[0][4] == 1.0 and cov[2][4] == 0.0 and cov[0][5] == 0.6


def test_a_legacy_code_missing_from_the_crosswalk_fails_the_build(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("h3")
    pytest.importorskip("pyarrow")
    (build,) = load("backend.build.build_dataset")
    cfg, raw, xw = _multi_era(tmp_path, extra_a=["MYSTERY CODE"] * build.MIN_UNLISTED_ROWS)
    with pytest.raises(build.BuildError, match="MYSTERY CODE"):
        build.build(cfg, raw, tmp_path / "requests.parquet", crosswalk=xw)
