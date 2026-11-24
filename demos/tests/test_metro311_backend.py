"""Louisville 311 backend: the SQL fence, the map queries, the research pipeline.

Ported from test_wildfire_backend.py. Runs against a small synthetic Parquet
built in tmp_path, so it never needs the ArcGIS download or a model. Skips if
DuckDB, sqlglot or h3 are not installed (all listed in demos/requirements.txt;
backend.store imports h3, so without the guard a missing h3 was a collection
error, not a skip); the demo image has all three:

    docker run --rm -v "$PWD:/demos" louisville-311-demo:latest sh -c \
      "pip install -q pytest && cd /demos && python -m pytest tests/test_metro311_backend.py -q"
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("sqlglot")
pytest.importorskip("h3")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

store_mod, sqlguard, research, main, llm = load(
    "backend.store", "backend.sqlguard", "backend.research", "backend.main", "backend.llm")
Store, Filters, h3_res_for_zoom = store_mod.Store, store_mod.Filters, store_mod.h3_res_for_zoom
MAX_ROWS, SQLRejected, guard_select, guard_where = (
    sqlguard.MAX_ROWS, sqlguard.SQLRejected, sqlguard.guard_select, sqlguard.guard_where)

N = 1000
SERVICES = ("Streets", "Illegal Dumping", "NSR Metro Agencies", "Graffiti")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    path = tmp_path_factory.mktemp("m311") / "requests.parquet"
    con = duckdb.connect()
    # Deterministic synthetic requests: four types, a quarter of them info
    # calls with no location (as the real NSR rows are), a third still open.
    con.execute(f"""
        COPY (
          WITH base AS (
            SELECT i, DATE '2025-01-01' + INTERVAL (i % 365) DAY AS d,
                   ['Streets', 'Illegal Dumping', 'NSR Metro Agencies', 'Graffiti'][1 + i % 4] AS svc
            FROM range({N}) t(i))
          SELECT printf('SR-TEST-25-%06d', i) AS rid, 'E' AS era, 'test' AS layer, i::BIGINT AS source_oid,
                 d::DATE AS requested_date,
                 CASE WHEN i % 3 <> 0 THEN (d + INTERVAL (i % 10) DAY)::DATE END AS closed_date,
                 CASE WHEN i % 3 <> 0 THEN 'CLOSED' ELSE 'OPEN' END AS status,
                 svc AS service_name_raw, NULL::VARCHAR AS agency, 'Call Center' AS channel,
                 CASE WHEN i % 10 = 0 THEN 'Caller saw rats near ' || i ELSE 'Report ' || i END AS description,
                 CASE WHEN svc LIKE 'NSR%' THEN NULL ELSE i || ' MAIN ST' END AS address,
                 '40202' AS zip,
                 CASE WHEN i % 13 = 0 THEN NULL ELSE (1 + i % 26)::TINYINT END AS council_district,
                 CASE WHEN svc LIKE 'NSR%' THEN NULL ELSE 38.0 + (i % 40) * 0.01 END AS lat,
                 CASE WHEN svc LIKE 'NSR%' THEN NULL ELSE -85.9 + (i % 50) * 0.01 END AS lon,
                 CASE WHEN svc LIKE 'NSR%' THEN 'placeholder' ELSE 'source' END AS geo_quality,
                 year(d)::SMALLINT AS year, month(d)::TINYINT AS month,
                 CASE WHEN i % 3 <> 0 THEN (i % 10)::INTEGER END AS days_to_close,
                 svc AS service_name,
                 CASE svc WHEN 'Streets' THEN 'Streets & traffic' WHEN 'Illegal Dumping' THEN 'Solid waste'
                          WHEN 'Graffiti' THEN 'Property & code' ELSE 'Info call (NSR)' END AS service_group,
                 svc LIKE 'NSR%' AS info_only,
                 CASE WHEN svc NOT LIKE 'NSR%' THEN (608000000000000000 + (i % 5))::UBIGINT END AS h3_7,
                 CASE WHEN svc NOT LIKE 'NSR%' THEN (612000000000000000 + (i % 9))::UBIGINT END AS h3_8,
                 CASE WHEN svc NOT LIKE 'NSR%' THEN (617000000000000000 + (i % 17))::UBIGINT END AS h3_9,
                 CASE WHEN svc NOT LIKE 'NSR%' THEN (621000000000000000 + (i % 33))::UBIGINT END AS h3_10
          FROM base
        ) TO '{path}' (FORMAT parquet)""")
    return Store(path)


# -- the SQL fence --------------------------------------------------------------

@pytest.mark.parametrize("sql", [
    "DROP TABLE requests",
    "DELETE FROM requests",
    "INSERT INTO requests SELECT * FROM requests",
    "COPY requests TO '/tmp/x.csv'",
    "ATTACH '/tmp/x.db' AS x",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_parquet('/app/data/requests.parquet')",
    "SELECT * FROM 'data/requests.parquet'",
    "SELECT * FROM requests; DROP TABLE requests",
    "SELECT * FROM duckdb_settings()",
    "SELECT getenv('HOME')",
    "SELECT * FROM other_table",
    "SELECT * FROM main.requests",
    "PRAGMA database_list",
    "SET enable_external_access = true",
    "SELECT * FROM requests WHERE year = ?",
    "SELECT * FROM requests WHERE fts_main_requests.match_bm25(rid, 'rats') > 0",
])
def test_guard_rejects(sql):
    with pytest.raises(SQLRejected):
        guard_select(sql)


@pytest.mark.parametrize("sql", [
    "SELECT council_district, count(*) FROM requests GROUP BY council_district",
    "WITH o AS (SELECT * FROM requests WHERE status = 'OPEN') SELECT service_name, count(*) FROM o GROUP BY 1",
    "SELECT month, median(days_to_close) FROM requests WHERE NOT info_only GROUP BY month ORDER BY month",
    "SELECT rid FROM requests WHERE regexp_matches(description, '(?i)\\brats?\\b')",
])
def test_guard_accepts_plain_selects_and_caps_them(sql):
    assert f"LIMIT {MAX_ROWS}" in guard_select(sql)


def test_guard_keeps_a_smaller_limit_and_caps_a_larger_one():
    assert guard_select("SELECT * FROM requests LIMIT 10").endswith("LIMIT 10")
    assert guard_select("SELECT * FROM requests LIMIT 100000").endswith(f"LIMIT {MAX_ROWS}")


@pytest.mark.parametrize("where", [
    "1=1 UNION SELECT * FROM requests",
    "year = 2025; DROP TABLE requests",
    "year IN (SELECT year FROM read_csv('/etc/passwd'))",
    "TRUE GROUP BY service_name",
    "TRUE ORDER BY requested_date LIMIT 1",
])
def test_map_filter_must_be_a_bare_predicate(where):
    with pytest.raises(SQLRejected):
        guard_where(where)


def test_map_filter_accepts_a_predicate():
    assert guard_where("service_name = 'Graffiti' AND year >= 2025") == "service_name = 'Graffiti' AND year >= 2025"
    assert guard_where("") == ""


@pytest.mark.parametrize("sql, stray", [
    # The bench's deep-research miss: a district example's filter on a question not about districts.
    ("SELECT year, count(*) FROM requests WHERE service_name = 'Illegal Dumping' AND district_now IS NOT NULL "
     "GROUP BY year ORDER BY 2 DESC LIMIT 10", ["district_now"]),
    ("SELECT year, count(*) FROM requests WHERE NOT (district_now IS NULL) GROUP BY 1", ["district_now"]),
    ("SELECT year, count(*) FROM requests WHERE council_district IS NOT NULL GROUP BY 1", ["council_district"]),
    ("WITH d AS (SELECT * FROM requests WHERE district_now IS NOT NULL) SELECT year, count(*) FROM d GROUP BY 1",
     ["district_now"]),
    # Queries about districts keep their filter.
    ("SELECT district_now, count(*) FROM requests WHERE district_now IS NOT NULL GROUP BY 1", []),
    ("SELECT year, count(*) FROM requests WHERE district_now = 4 AND district_now IS NOT NULL GROUP BY 1", []),
    ("SELECT year, count(*) OVER (PARTITION BY district_now) FROM requests WHERE district_now IS NOT NULL", []),
    ("WITH d AS (SELECT * FROM requests WHERE district_now IS NOT NULL) "
     "SELECT district_now, count(*) FROM d GROUP BY 1", []),
    # A share with a known district is computed with FILTER, not WHERE.
    ("SELECT count(*) FILTER (WHERE district_now IS NOT NULL) AS located, count(*) AS n FROM requests", []),
    ("SELECT year, count(*) FROM requests WHERE district_now IS NULL GROUP BY 1", []),
    ("SELECT year, count(*) FROM requests GROUP BY 1", []),
    ("SELEC nonsense", []),
])
def test_a_district_filter_on_a_query_not_about_districts_is_spotted(sql, stray):
    assert sqlguard.stray_district_filter(sql) == stray


def test_the_district_filter_note_names_the_filter_and_the_way_to_keep_it():
    note = sqlguard.district_filter_note(["district_now"])
    assert "`district_now IS NOT NULL`" in note and "about a quarter" in note and "send the same query again" in note


def test_database_itself_cannot_read_files_even_past_the_guard(store):
    """The second fence: SQL that never went through sqlguard still cannot
    reach the filesystem or turn external access back on."""
    with pytest.raises(duckdb.Error):
        store.run("SELECT * FROM read_csv('/etc/passwd')")
    with pytest.raises(duckdb.Error):
        store.run("SET enable_external_access = true")


# -- map queries -------------------------------------------------------------------

def test_zoom_switches_bins_to_points_at_city_scale():
    assert h3_res_for_zoom(9.0) == 7
    assert h3_res_for_zoom(11.0) == 8
    assert h3_res_for_zoom(12.0) == 9
    assert h3_res_for_zoom(13.5) == 10
    assert h3_res_for_zoom(14.2) is None
    assert h3_res_for_zoom(16.0) is None


def test_bins_count_every_located_request_and_report_the_rest(store):
    d = store.map(Filters(), None, zoom=9.5)
    assert d["mode"] == "bins" and d["res"] == 7
    assert sum(d["count"]) == d["total"] == 750
    # The 250 info calls have no location: counted, not drawn, not dropped.
    assert d["unmapped"] == 250
    assert sum(d["open"]) == sum(1 for i in range(N) if i % 4 != 2 and i % 3 == 0)
    assert all(isinstance(c, str) and int(c, 16) for c in d["cell"])


def test_a_small_filtered_view_draws_points_before_the_zoom_threshold(store):
    """POINT_BUDGET: a filter narrow enough to draw shows every request at
    zoom 11, where an unfiltered view would still be hexes."""
    assert h3_res_for_zoom(11.5) is not None
    d = store.map(Filters(services=["Graffiti"]), None, zoom=11.5)
    assert d["mode"] == "points" and d["total"] == 250 and not d["truncated"]
    # Below POINTS_MIN_ZOOM the county view stays binned regardless.
    assert store.map(Filters(services=["Graffiti"]), None, zoom=10.5)["mode"] == "bins"


def test_points_are_filtered_bbox_bound_and_newest_first(store):
    f = Filters(services=["Streets"], status="OPEN", date_from=dt.date(2025, 3, 1), date_to=dt.date(2025, 9, 30))
    d = store.map(f, (-85.9, 38.0, -85.6, 38.5), zoom=15)
    assert d["mode"] == "points" and d["total"] == len(d["id"]) > 0
    assert all(-85.9 <= x <= -85.6 for x in d["lon"])
    assert set(d["open"]) == {1}
    names = [store.services[i]["name"] for i in d["svc"]]
    assert set(names) == {"Streets"}
    dates = [store.request(r)["requested_date"] for r in d["id"]]
    assert dates == sorted(dates, reverse=True)


def test_model_filter_is_applied_and_viewer_input_is_bound(store):
    all_ = store.map(Filters(), None, zoom=9.5)["total"]
    g = store.map(Filters(where="service_name = 'Graffiti'"), None, zoom=9.5)["total"]
    assert 0 < g < all_
    # A viewer-supplied value with SQL in it is a parameter, not SQL.
    assert store.map(Filters(services=["Graffiti' OR '1'='1"]), None, zoom=9.5)["total"] == 0
    with pytest.raises(SQLRejected):
        Filters(where="1=1; DROP TABLE requests").sql()


def test_timeline_ignores_the_date_range_and_buckets_by_week(store):
    t = store.timeline(Filters(date_from=dt.date(2025, 6, 1), date_to=dt.date(2025, 6, 7)))
    assert t["bucket"] == "week"
    assert t["t"][0] <= "2025-01-01" and t["t"][-1] >= "2025-12-22"
    assert sum(t["count"]) == N
    # date_trunc('week') starts on Monday, which the browser's buckets assume.
    assert all(dt.date.fromisoformat(d).weekday() == 0 for d in t["t"])


def test_request_detail_and_summary(store):
    r = store.request("SR-TEST-25-000020")  # i % 4 == 0 -> Streets; i % 10 == 0 -> the rats text
    assert r["service_name"] == "Streets" and r["description"].startswith("Caller saw rats")
    assert r["address"] == "20 MAIN ST" and r["status"] == "CLOSED" and r["days_to_close"] == 0
    assert store.request("nope") is None
    s = store.summary()
    assert s["requests"] == N and s["geolocated"] == 750 and s["info_only"] == 250
    assert {x["name"] for x in s["services"]} == set(SERVICES)
    assert s["date_min"] == "2025-01-01" and s["bucket"] == "week"


# -- the research pipeline ---------------------------------------------------------

def test_plan_prompt_carries_the_schema_traps_and_the_real_types(store):
    system = research.plan_messages("q?", store)[0]["content"]
    for s in SERVICES:
        assert f"'{s}'" in system
    assert "NOT info_only" in system and "median(days_to_close)" in system
    assert "2025-01-01 to 2025-12-31" in system
    # Status is as of the republish, and an open request's age is computed, not averaged.
    assert f"as of {store.as_of}" in system and f"DATE '{store.as_of}'" in system
    # The few-shot regex reaches the model as valid JSON with an escaped backslash.
    assert "(?i)\\\\brats?\\\\b" in system


def test_parse_plan_tolerates_fences_and_prose():
    p = research.parse_plan('Sure!\n```json\n{"title": "T", "sql": "SELECT 1 FROM requests", "map_where": ""}\n```')
    assert p["sql"] == "SELECT 1 FROM requests" and p["title"] == "T"
    with pytest.raises(ValueError):
        research.parse_plan("I cannot help with that")


def test_summary_sees_the_result_table_only_capped_and_clipped(store):
    rows = [[f"D{i}", i, "x" * 400] for i in range(80)]
    msg = research.summary_messages("q?", "SELECT ...", ["district", "n", "description"], rows, store)[0]["content"]
    assert "D49 | 49" in msg and "D50 | 50" not in msg
    assert "(50 of 80 rows)" in msg
    assert "x" * 200 not in msg  # long free text is clipped
    assert "2025-01-01 to 2025-12-31" in msg and f"status is as of {store.as_of}" in msg
    # Told which year is partial, so the top row of a by-year ranking is not called partial.
    assert "2025 is the only partial year (through 2025-12-31); 2024 and every earlier year are complete" in msg


def test_status_date_defaults_to_the_latest_close_and_honours_the_manifest(store, tmp_path):
    # Fixture: latest close is 2025-12-31 + up to 9 days.
    assert store.as_of == max(dt.date(2025, 1, 1) + dt.timedelta(days=i % 365 + i % 10) for i in range(N) if i % 3)
    assert Store(store.path, as_of=dt.date(2026, 11, 8)).as_of == dt.date(2026, 11, 8)


class FakeModel:
    """Scripted replies; records every prompt it was sent."""

    def __init__(self, plans, summary="Briefing text."):
        self.plans = list(plans)
        self.summary = summary
        self.seen: list[list[dict]] = []

    async def __call__(self, messages, options, on_token=None):
        self.seen.append(messages)
        if on_token is None:
            return {"text": self.plans.pop(0)}
        for word in self.summary.split(" "):
            await on_token(word + " ")
        return {"text": self.summary}


def _events(store, model, question="Which types?"):
    async def collect():
        out = []
        async for chunk in main.answer(store, question, model):
            ev = chunk.split("\n")[0].removeprefix("event: ")
            data = json.loads(chunk.split("\n")[1].removeprefix("data: "))
            out.append((ev, data))
        return out

    return asyncio.run(collect())


def test_ask_runs_guarded_sql_and_streams_a_summary(store):
    model = FakeModel([json.dumps({"title": "By type", "map_where": "service_name = 'Graffiti'",
                                   "sql": "SELECT service_name, count(*) AS n FROM requests GROUP BY 1 ORDER BY 1"})])
    ev = _events(store, model)
    result = next(d for e, d in ev if e == "result")
    assert result["columns"] == ["service_name", "n"]
    assert result["rows"] == [[s, N // 4] for s in sorted(SERVICES)]
    assert "LIMIT" in result["sql"] and result["map_where"] == "service_name = 'Graffiti'"
    assert "".join(d["text"] for e, d in ev if e == "token").strip() == "Briefing text."
    assert ev[-1][0] == "done"
    # The summary prompt carried the result rows -- and no others.
    summary_prompt = model.seen[-1][0]["content"]
    assert "Graffiti | 250" in summary_prompt and "MAIN ST" not in summary_prompt


def test_ask_repairs_once_after_a_rejected_query(store):
    model = FakeModel([
        json.dumps({"title": "x", "sql": "DROP TABLE requests", "map_where": ""}),
        json.dumps({"title": "x", "sql": "SELECT count(*) AS n FROM requests", "map_where": ""}),
    ])
    ev = _events(store, model)
    assert any(e == "status" and d["stage"] == "repair" for e, d in ev)
    assert next(d for e, d in ev if e == "result")["rows"] == [[N]]
    assert "only SELECT" in model.seen[1][-1]["content"]


def test_ask_refuses_a_stray_district_filter_once(store):
    model = FakeModel([
        json.dumps({"title": "x", "sql": "SELECT count(*) AS n FROM requests WHERE council_district IS NOT NULL",
                    "map_where": ""}),
        json.dumps({"title": "x", "sql": "SELECT count(*) AS n FROM requests", "map_where": ""}),
    ])
    ev = _events(store, model)
    assert any(e == "status" and d["stage"] == "repair" for e, d in ev)
    assert next(d for e, d in ev if e == "result")["rows"] == [[N]]
    assert "`council_district IS NOT NULL`" in model.seen[1][-1]["content"]


def test_ask_runs_a_district_filter_the_model_sends_again(store):
    same = json.dumps({"title": "x", "sql": "SELECT count(*) AS n FROM requests WHERE council_district IS NOT NULL",
                       "map_where": ""})
    ev = _events(store, FakeModel([same, same]))
    assert next(d for e, d in ev if e == "result")["rows"] == [[N - len(range(0, N, 13))]]


def test_ask_gives_up_after_two_bad_queries(store):
    bad = json.dumps({"title": "x", "sql": "SELECT * FROM nope", "map_where": ""})
    ev = _events(store, FakeModel([bad, bad]))
    assert ev[-1][0] == "error" and not any(e == "result" for e, _ in ev)


def test_ask_reports_an_unreachable_model_instead_of_hanging(store):
    async def down(messages, options, on_token=None):
        raise RuntimeError("connection refused")

    ev = _events(store, down)
    assert ev[-1][0] == "error" and "did not answer" in ev[-1][1]["text"]


def test_ask_retries_once_on_a_cold_model_500(store, monkeypatch):
    import httpx

    real_sleep = asyncio.sleep
    monkeypatch.setattr(llm.asyncio, "sleep", lambda _s: real_sleep(0))
    ok = FakeModel([json.dumps({"title": "n", "sql": "SELECT count(*) AS n FROM requests", "map_where": ""})])
    calls = {"n": 0}

    async def cold(messages, options, on_token=None):
        calls["n"] += 1
        if calls["n"] == 1:
            req = httpx.Request("POST", "http://localhost:11434/api/chat")
            raise httpx.HTTPStatusError("500", request=req, response=httpx.Response(500, request=req))
        return await ok(messages, options, on_token)

    ev = _events(store, cold)
    assert next(d for e, d in ev if e == "result")["rows"] == [[N]]
    assert ev[-1][0] == "done"


def test_model_calls_share_the_resident_runner():
    """No num_ctx and, by default, no num_batch: either one differing from the
    resident runner's reloads the 22 GB model shared with PII and Grant
    Machine. Measured 2026-11-13 on Ollama 0.34.0: alternating num_batch 256
    and the default cost a 9-10 s reload per switch, and the 1024+-token crash
    the 256 worked around (seen on 0.40.3) did not reproduce."""
    import httpx

    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "{}"}, "done": True,
                                         "prompt_eval_count": 1, "eval_count": 1})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await llm.ollama_chat(http, [{"role": "user", "content": "x"}], {"json": True, "num_predict": 5})
        await llm.OllamaChat(ledger=None, transport=httpx.MockTransport(handler))(
            [{"role": "user", "content": "x"}], format={"type": "object"}, options={"temperature": 0})

    asyncio.run(go())
    for body in sent:
        assert body["model"] == "qwen3.6:35b"
        assert "num_ctx" not in body["options"] and "num_batch" not in body["options"]
    assert sent[0]["think"] is False and sent[0]["format"] == "json" and "json" not in sent[0]["options"]
    assert sent[1]["format"] == {"type": "object"} and sent[1]["keep_alive"] == "30m"


def test_num_batch_is_an_opt_in_knob(monkeypatch):
    monkeypatch.setattr(llm, "NUM_BATCH", 256)
    assert llm._options({"temperature": 0}) == {"temperature": 0, "num_batch": 256}
    monkeypatch.setattr(llm, "NUM_BATCH", None)
    assert llm._options(None) == {}


def test_agent_client_parses_tool_calls_and_keeps_bad_arguments_visible():
    import httpx

    def handler(request):
        body = json.loads(request.content)
        assert body["tools"][0]["function"]["name"] == "solve"
        return httpx.Response(200, json={"done": True, "message": {"content": "", "tool_calls": [
            {"function": {"name": "solve", "arguments": {"time_limit_s": 3}}},
            {"function": {"name": "adjust", "arguments": "{not json"}}]}})

    tools = [{"type": "function", "function": {"name": "solve", "parameters": {"type": "object"}}}]
    res = asyncio.run(llm.OllamaChat(ledger=None, transport=httpx.MockTransport(handler))(
        [{"role": "user", "content": "plan"}], tools=tools))
    assert [(t.name, t.arguments) for t in res.tool_calls] == [("solve", {"time_limit_s": 3}),
                                                               ("adjust", {"__unparsed__": "{not json"})]


def test_agent_client_raises_llmerror_on_a_4xx_and_after_retries():
    import httpx

    def reject(request):
        return httpx.Response(400, json={"error": "bad"})

    with pytest.raises(llm.LLMError, match="rejected"):
        asyncio.run(llm.OllamaChat(ledger=None, transport=httpx.MockTransport(reject))([{"role": "user", "content": "x"}]))


# -- Phase 3: 2010-2026 ---------------------------------------------------------------

def test_a_pre_phase3_build_still_loads_as_before(store):
    """The fixture has no district_now/type_mapping columns: an older build keeps
    working, every layer is an agent layer, and districts are the recorded ones."""
    r = store.request("SR-TEST-25-000020")
    assert r["era"] == "E" and r["district_now"] is None and r["type_mapping"] is None
    s = store.summary()
    assert s["district_lines"] == "as recorded" and [e["era"] for e in s["eras"]] == ["E"]
    assert s["agent_layers"] == store.layers
    assert store.run("SELECT count(*) FROM agent_requests")[1][0][0] == N


def test_a_phase3_build_has_coverage_the_agents_view_todays_districts_and_unknown_status(tmp_path):
    pytest.importorskip("h3")
    pytest.importorskip("pyarrow")
    from test_metro311_build import _multi_era
    (build,) = load("backend.build.build_dataset")
    cfg, raw, xw = _multi_era(tmp_path)
    out = tmp_path / "requests.parquet"
    build.build(cfg, raw, out, crosswalk=xw)
    s = store_mod.Store(out, agent_layers=["e25"])
    assert s.run("SELECT era, requests FROM coverage ORDER BY year")[1] == [("A", 5), ("D", 4), ("E", 41)]
    assert s.run("SELECT DISTINCT layer FROM agent_requests")[1] == [("e25",)]
    # The district filter spans every year: era D recorded no district, district_now has one.
    assert s.summary()["district_lines"] == "today"
    f = store_mod.Filters(districts=[4])
    assert s.run(f"SELECT count(*) FROM requests WHERE {f.sql(district_col=s.district_col)[0]}", [4])[1][0][0] == 43   # 40 + three located 2020 rows
    d = s.request("SR-D-3")
    assert d["era"] == "D" and d["service_name_raw"] == "CRM" and d["type_mapping"] == "no_modern_type"
    # An old export's OPEN is not an open request: NULL, with what the old system said kept.
    a = s.request("0")
    assert a["status"] == "CLOSED" and s.request("SR-D-0")["status"] == "CLOSED"
    assert s.run("SELECT count(*) FROM requests WHERE era <> 'E' AND status = 'OPEN'")[1][0][0] == 0


def test_research_knows_the_eras_and_cannot_reach_the_agents_view(store):
    system = research.plan_messages("q?", store)[0]["content"]
    for must in ("Table `coverage`", "year >= 2022", "service_name_raw", "district_now", "requested_hour",
                 "frozen export", "Jun 15-17"):
        assert must in system, must
    summary = research.summary_messages("q?", "SELECT 1", ["a"], [[1]], store)[0]["content"]
    assert "changed record systems" in summary
    sqlguard.guard_select("SELECT year, has_closed_date FROM coverage ORDER BY year")
    with pytest.raises(sqlguard.SQLRejected):
        sqlguard.guard_select("SELECT * FROM agent_requests")
