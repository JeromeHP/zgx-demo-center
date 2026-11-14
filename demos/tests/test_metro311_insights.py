"""Louisville 311 leadership insights: every figure matches an independent computation.

The insights are SQL (backend/insights.py). These tests compute the same figures a
second way -- plain Python over the fixture's rows -- and require agreement, so a
wrong window, join or rank in the SQL fails here rather than on a director's screen.
Runs in the demo image (DuckDB):

    docker run --rm -v "$PWD:/demos" louisville-311-demo:latest sh -c \
      "pip install -q pytest && cd /demos && python -m pytest tests/test_metro311_insights.py -q"
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("sqlglot")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

store_mod, insights_mod, deep, main = load("backend.store", "backend.insights", "backend.deep", "backend.main")
Store, Insights = store_mod.Store, insights_mod.Insights

AS_OF = {"L2020": dt.date(2022, 6, 18), "L2024": dt.date(2026, 10, 13),
         "L2025": dt.date(2026, 11, 11), "L2026": dt.date(2026, 11, 11)}
END = dt.date(2026, 11, 8)
TYPES = ["Graffiti", "Trash", "Illegal Dumping", "Streets", "NSR Metro Agencies"]
CELLS = [0x8826cd0001fffff + k for k in range(6)]
COLS = ("rid, era, layer, source_oid, requested_date, closed_date, status, service_name_raw, agency, channel, "
        "description, address, zip, council_district, district_now, lat, lon, geo_quality, year, month, days_to_close, "
        "service_name, service_group, info_only, type_mapping, requested_hour, status_raw, h3_7, h3_8, h3_9, h3_10")


def _rows():
    rnd = random.Random(7)
    out = []
    spans = {"L2020": (dt.date(2020, 1, 1), 366, "D"), "L2024": (dt.date(2024, 1, 1), 366, "E"),
             "L2025": (dt.date(2025, 1, 1), 365, "E"), "L2026": (dt.date(2026, 1, 1), (END - dt.date(2026, 1, 1)).days + 1, "E")}
    i = 0
    for layer, (start, days, era) in spans.items():
        for _ in range(900 if layer != "L2020" else 200):
            i += 1
            d = start + dt.timedelta(days=rnd.randrange(days))
            svc = rnd.choice(TYPES)
            info = svc.startswith("NSR")
            # Cell 0 grows a lot in the recent window, cell 1 a little, the rest are flat.
            cell = CELLS[0] if (d > END - dt.timedelta(days=91) and rnd.random() < 0.5) else rnd.choice(CELLS)
            dist = 1 + CELLS.index(cell) % 4 if not (svc == "Graffiti" and rnd.random() < 0.3) else 5
            closed = rnd.random() < 0.7
            slow = 3 if dist == 2 else 1          # district 2 closes everything 3x slower
            base = {"Graffiti": 20, "Trash": 4, "Illegal Dumping": 10, "Streets": 0, "NSR Metro Agencies": 0}[svc]
            dtc = int(rnd.randrange(0, base * slow + 1)) if closed else None
            out.append((f"R{i:05d}", era, layer, i, d, d + dt.timedelta(days=dtc) if closed else None,
                        ("CLOSED" if closed else "OPEN") if era == "E" else ("CLOSED" if closed else "OPEN"),
                        svc.upper(), None, "Call Center", None, f"{i} MAIN ST", "40202", dist, dist,
                        38.2, -85.7, "source", d.year, d.month, dtc, svc,
                        "Info call (NSR)" if info else ("Streets & traffic" if svc == "Streets" else "Solid waste"),
                        info, "as_filed", None, "x", None, None if info else cell, None, None))
    return out


ROWS = _rows()


@pytest.fixture(scope="module")
def ins(tmp_path_factory):
    path = tmp_path_factory.mktemp("ins") / "requests.parquet"
    con = duckdb.connect()
    con.execute("""CREATE TABLE t (rid VARCHAR, era VARCHAR, layer VARCHAR, source_oid BIGINT, requested_date DATE,
        closed_date DATE, status VARCHAR, service_name_raw VARCHAR, agency VARCHAR, channel VARCHAR, description VARCHAR,
        address VARCHAR, zip VARCHAR, council_district TINYINT, district_now TINYINT, lat DOUBLE, lon DOUBLE,
        geo_quality VARCHAR, year SMALLINT, month TINYINT, days_to_close INTEGER, service_name VARCHAR,
        service_group VARCHAR, info_only BOOLEAN, type_mapping VARCHAR, requested_hour TINYINT, status_raw VARCHAR,
        h3_7 UBIGINT, h3_8 UBIGINT, h3_9 UBIGINT, h3_10 UBIGINT)""")
    con.executemany(f"INSERT INTO t VALUES ({', '.join('?' * 31)})", ROWS)
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)")
    return Insights(Store(path, as_of=AS_OF, agent_layers=["L2025", "L2026"]))


def _row(r):
    return dict(zip([c.strip() for c in COLS.split(",")], r))


OPEN = [_row(r) for r in ROWS if r[1] == "E" and r[6] == "OPEN" and not r[23]]


def _age(r):
    return (AS_OF[r["layer"]] - r["requested_date"]).days


# -- aging --------------------------------------------------------------------------

LIVE = [r for r in OPEN if r["layer"] in ("L2025", "L2026")]


def test_backlog_headline_is_the_live_backlog_with_the_older_tail_apart(ins):
    a = ins.aging()
    h = a["headline"]
    live = [_age(r) for r in LIVE]
    # The headline is the agents' layers -- the same open work the Dispatch tab works.
    assert h["live_backlog"] == len(LIVE)
    assert h["live_median_age_days"] == pytest.approx(statistics.median(live))
    assert h["live_over_90_days"] == sum(x > 90 for x in live)
    # Older layers' OPEN requests are counted apart, not mixed into it.
    older = [r for r in OPEN if r["layer"] == "L2024"]
    assert (h["older_still_open"], h["older_from"], h["older_to"]) == (len(older), 2024, 2024)
    assert h["all_open"] == len(OPEN) and h["all_over_1_year"] == sum(_age(r) > 365 for r in OPEN)
    assert a["live_years"] == [2025, 2026]
    # The frozen 2020 export's OPEN rows are not a backlog and are not counted anywhere.
    assert all(r["layer"] != "L2020" for r in OPEN)


def test_age_buckets_and_types_match_by_hand(ins):
    a = ins.aging()
    def bucket(x):
        return "0–7 days" if x <= 7 else "8–30 days" if x <= 30 else "31–90 days" if x <= 90 else \
            "91 days–1 year" if x <= 365 else "Over 1 year"
    want = Counter(bucket(_age(r)) for r in LIVE)            # the age chart is the live backlog
    got = {r[0]: r[1] for r in a["tables"]["buckets"]["rows"]}
    assert got == dict(want)
    assert a["tables"]["buckets"]["columns"] == ["age", "open_work"]
    by_type = {r[0]: (r[1], r[3]) for r in a["tables"]["by_type"]["rows"]}
    for t in {r["service_name"] for r in OPEN}:
        rs = [r for r in OPEN if r["service_name"] == t]
        assert by_type[t] == (len(rs), sum(_age(r) > 365 for r in rs))
    assert "NSR Metro Agencies" not in by_type


# -- hotspots -----------------------------------------------------------------------

def test_hotspots_rank_cells_by_the_change_test_computed_by_hand(ins):
    h = ins.hotspots()
    r0, b1 = END - dt.timedelta(days=91), END - dt.timedelta(days=365)
    b0 = b1 - dt.timedelta(days=91)
    recent, before = Counter(), Counter()
    for r in map(_row, ROWS):
        if r["info_only"] or r["h3_8"] is None:
            continue
        if r0 < r["requested_date"] <= END:
            recent[r["h3_8"]] += 1
        elif b0 < r["requested_date"] <= b1:
            before[r["h3_8"]] += 1
    compared = [c for c in recent if recent[c] >= 20]
    bar = round(statistics.NormalDist().inv_cdf(1 - 0.05 / len(compared)), 2)
    assert (h["cells_compared"], h["z_bar"]) == (len(compared), bar)
    z = {c: (recent[c] - before[c]) / math.sqrt(recent[c] + before[c]) for c in compared}
    want = sorted(((round(z[c], 2), c) for c in compared if recent[c] > before[c] and z[c] >= bar), reverse=True)
    got = [(c["z"], int(c["cell"], 16)) for c in h["cells"]]
    assert got == want[:10] and got[0][1] == CELLS[0]
    # A cell that rose, but not beyond chance once every cell compared is accounted for, is not shown.
    assert all(c["z"] >= bar for c in h["cells"])
    top = h["cells"][0]
    assert (top["recent"], top["year_before"], top["change"]) == (
        recent[CELLS[0]], before[CELLS[0]], recent[CELLS[0]] - before[CELLS[0]])
    assert h["citywide"]["recent"] == sum(1 for r in map(_row, ROWS) if not r["info_only"]
                                          and r0 < r["requested_date"] <= END)
    assert top["top_type"] in TYPES and top["busiest_address"].endswith("MAIN ST")
    # Channel split (every fixture request came through the call center).
    assert top["call_center"] == [top["year_before"], top["recent"]] and top["no_channel_recorded"] == [0, 0]
    assert h["windows"]["recent"] == [r0 + dt.timedelta(days=1), END]


def test_hotspots_filter_by_group(ins):
    h = ins.hotspots("Solid waste")
    assert h["group"] == "Solid waste"
    assert h["citywide"]["recent"] == sum(1 for r in map(_row, ROWS) if r["service_group"] == "Solid waste"
                                          and END - dt.timedelta(days=91) < r["requested_date"] <= END)


# -- equity -------------------------------------------------------------------------

def _midranks():
    rows = [r for r in map(_row, ROWS) if r["status"] == "CLOSED" and r["era"] == "E" and not r["info_only"]
            and r["year"] >= 2023 and r["service_name"] not in insights_mod.HANDOFF_TYPES
            and r["days_to_close"] is not None]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["service_name"], r["year"])].append(r)
    out = []
    for g in groups.values():
        if len(g) < insights_mod.EQUITY_MIN_TYPE_YEAR:
            continue
        xs = [r["days_to_close"] for r in g]
        for r in g:
            lt, eq = sum(x < r["days_to_close"] for x in xs), sum(x == r["days_to_close"] for x in xs)
            out.append((r["district_now"], (lt + 0.5 * eq) / len(xs), r["days_to_close"]))
    return out


def test_district_response_is_type_adjusted_by_hand(ins):
    e = ins.equity()
    pr = _midranks()
    by = defaultdict(list)
    for d, p, _ in pr:
        by[d].append(p)
    got = {r["district"]: r for r in e["districts"]}
    assert set(got) == set(by)
    for d, ps in by.items():
        assert got[d]["closed"] == len(ps)
        assert got[d]["slower_than_city_pts"] == pytest.approx(round(100 * (statistics.mean(ps) - 0.5), 1), abs=0.051)
        assert got[d]["ci95_pts"] == pytest.approx(round(100 * 1.96 * statistics.stdev(ps) / math.sqrt(len(ps)), 1), abs=0.051)
    # The city as a whole is exactly average against itself.
    assert statistics.mean(p for _, p, _ in pr) == pytest.approx(0.5)
    # District 2 closes everything three times slower: it must come out slower, and significantly.
    assert got[2]["verdict"] == "slower" and e["districts"][0]["district"] == 2
    # A verdict needs both: at least 2 points from the norm and an interval that excludes 0.
    for r in e["districts"]:
        clear = abs(r["slower_than_city_pts"]) >= 2 and abs(r["slower_than_city_pts"]) > r["ci95_pts"]
        assert (r["verdict"] != "about the same") == clear, r
    # District 5 files mostly graffiti (a slow type): slow raw, but not slower than the city for the same work.
    assert got[5]["raw_median_days"] >= max(r["raw_median_days"] for r in e["districts"] if r["district"] != 2)
    assert got[5]["verdict"] != "slower"


def test_hand_off_types_are_excluded_and_said_so(ins):
    e = ins.equity()
    assert "Streets" in e["excluded_types"] and any("Hand-off" in c for c in e["caveats"])
    assert "Streets" not in e["sql"]["districts"].split("NOT IN")[0]


def test_every_insight_ships_the_sql_that_produced_it_and_it_reruns_the_same(ins):
    a = ins.aging()
    for name, sql in a["sql"].items():
        _, rows, _ = ins.store.run(sql)
        assert rows, name
    _, rows, _ = ins.store.run(a["sql"]["headline"])
    assert rows[0][0] == a["headline"]["live_backlog"]
    e = ins.equity()
    _, rows, _ = ins.store.run(e["sql"]["districts"])
    assert [r[0] for r in rows] == [r["district"] for r in e["districts"]]


# -- the briefing -------------------------------------------------------------------

def test_the_briefing_sees_only_the_insight_figures_and_is_number_checked(ins):
    ctx = ins.brief_context()
    h = ins.aging()["headline"]
    assert f"is {h['live_backlog']} open" in ctx and "WHERE REQUESTS ARE RISING" in ctx and "DISTRICT RESPONSE" in ctx
    top = ins.hotspots()["cells"][0]
    text = (f"There are {h['live_backlog']} open work requests and {h['older_still_open']} older ones still open. "
            f"Demand rose most near {top['busiest_address']}, {top['recent']} against {top['year_before']}. "
            f"Some 98765 requests are invented.")

    async def chat(messages, options, on_token=None):
        assert "ONLY facts" in messages[0]["content"] and ctx in messages[0]["content"]
        for piece in text.split(" "):
            await on_token(piece + " ")
        return {"text": text}

    async def go():
        return [f async for f in main.insights_brief_stream(ins, chat)]
    frames = asyncio.run(go())
    events = [(f.split("\n")[0][7:], json.loads(f.split("\n")[1][6:])) for f in frames]
    g = next(d for e, d in events if e == "grounding")
    assert g["ungrounded"] == ["98765"]
    assert events[-1][0] == "done"
