"""Louisville 311 research deep mode: the agent loop, its fences, and grounding.

A scripted fake model drives deep.answer() against a small synthetic store, so
nothing here needs Ollama or the ArcGIS download. Runs on the host (the text
search falls back to word regexps there) and in the demo image (BM25 index):

    docker run --rm -v "$PWD:/demos" louisville-311-demo:latest sh -c \
      "pip install -q pytest && cd /demos && python -m pytest tests/test_metro311_deep.py -q"
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("sqlglot")
pytest.importorskip("jsonschema")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _metro311_import import load  # noqa: E402

store_mod, deep, llm = load("backend.store", "backend.deep", "backend.llm")
Store = store_mod.Store
ChatResult, ToolCall = llm.ChatResult, llm.ToolCall

N = 1000


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    path = tmp_path_factory.mktemp("deep") / "requests.parquet"
    con = duckdb.connect()
    con.execute(f"""
        COPY (
          WITH base AS (
            SELECT i, DATE '2024-01-01' + INTERVAL (i % 700) DAY AS d,
                   ['Streets', 'Illegal Dumping', 'NSR Metro Agencies', 'Graffiti'][1 + i % 4] AS svc
            FROM range({N}) t(i))
          SELECT printf('SR-TEST-25-%06d', i) AS rid, 'E' AS era, 'test' AS layer, i::BIGINT AS source_oid,
                 d::DATE AS requested_date,
                 CASE WHEN i % 3 <> 0 THEN (d + INTERVAL (i % 10) DAY)::DATE END AS closed_date,
                 CASE WHEN i % 3 <> 0 THEN 'CLOSED' ELSE 'OPEN' END AS status,
                 upper(svc) AS service_name_raw, NULL::VARCHAR AS agency, 'Call Center' AS channel,
                 CASE WHEN i % 10 = 0 THEN 'Caller saw rats near the alley ' || i
                      WHEN i % 10 = 1 THEN 'Basement flooding after the storm'
                      WHEN i % 10 = 2 THEN NULL
                      ELSE 'Report ' || i END AS description,
                 i || ' MAIN ST' AS address, '40202' AS zip,
                 (1 + i % 26)::TINYINT AS council_district, (1 + i % 26)::TINYINT AS district_now,
                 38.0 + (i % 40) * 0.01 AS lat, -85.9 + (i % 50) * 0.01 AS lon, 'source' AS geo_quality,
                 year(d)::SMALLINT AS year, month(d)::TINYINT AS month,
                 CASE WHEN i % 3 <> 0 THEN (i % 10)::INTEGER END AS days_to_close,
                 svc AS service_name, 'Streets & traffic' AS service_group, svc LIKE 'NSR%' AS info_only,
                 'as_filed' AS type_mapping, NULL::TINYINT AS requested_hour, 'CLOSED' AS status_raw,
                 (608000000000000000 + (i % 5))::UBIGINT AS h3_7, (612000000000000000 + (i % 9))::UBIGINT AS h3_8,
                 (617000000000000000 + (i % 17))::UBIGINT AS h3_9, (621000000000000000 + (i % 33))::UBIGINT AS h3_10
          FROM base
        ) TO '{path}' (FORMAT parquet)""")
    return Store(path)


class Script:
    """The agent's turns, then the writer's text. Records what each call was shown."""

    def __init__(self, turns, writer="Briefing."):
        self.turns = list(turns)
        self.writer = writer
        self.calls = []

    async def __call__(self, messages, *, tools=None, format=None, think=False, stream=False,
                       on_thinking=None, on_content=None, options=None):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools, "stream": stream})
        if tools is None:                       # the writer
            for piece in self.writer.split(" "):
                await on_content(piece + " ")
            return ChatResult(content=self.writer)
        if not self.turns:
            return ChatResult(content="done")
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return ChatResult(content="", tool_calls=[ToolCall(n, a, {"function": {"name": n, "arguments": a}})
                                                  for n, a in turn])


def run(store, chat, question="How many graffiti requests were there by year?"):
    async def go():
        out = []
        async for frame in deep.answer(store, question, chat):
            ev, data = frame.split("\n")[0][7:], json.loads(frame.split("\n")[1][6:])
            out.append((ev, data))
        return out
    return asyncio.run(go())


def of(events, kind):
    return [d for e, d in events if e == kind]


BY_YEAR = "SELECT year, count(*) AS requests FROM requests WHERE service_name = 'Graffiti' GROUP BY year ORDER BY year"


def test_a_full_run_queries_charts_maps_and_writes_a_grounded_briefing(store):
    _, ref, _ = store.run(BY_YEAR)
    writer = f"There were {ref[0][1]} graffiti requests in {ref[0][0]} and {ref[1][1]} in {ref[1][0]} (T1)."
    chat = Script([
        [("distinct_values", {"column": "service_name", "contains": "graf"})],
        [("run_sql", {"sql": BY_YEAR, "title": "Graffiti by year"})],
        [("make_chart", {"table": "T1", "kind": "line", "x": "year", "y": ["requests"], "title": "Graffiti by year"}),
         ("map_filter", {"where": "service_name = 'Graffiti'", "label": "Graffiti requests"})],
        [("finish", {"findings": "T1: graffiti by year"})],
    ], writer=writer)
    ev = run(store, chat)
    steps = of(ev, "step")
    assert [s["tool"] for s in steps] == ["distinct_values", "run_sql", "make_chart", "map_filter", "finish"]
    assert all(s["ok"] for s in steps)
    table = of(ev, "table")[0]
    assert table["id"] == "T1" and table["rows"] == [list(r) for r in ref] and "LIMIT" in table["sql"]
    chart = of(ev, "chart")[0]
    assert chart["labels"] == [r[0] for r in ref] and chart["series"][0]["values"] == [r[1] for r in ref]
    m = of(ev, "map")[0]
    assert m["matching"] == 250 and m["where"] == "service_name = 'Graffiti'"
    assert "".join(d["text"] for d in of(ev, "token")).strip() == writer
    assert of(ev, "grounding")[0] == {"checked": 2, "ungrounded": []}
    done = of(ev, "done")[0]
    assert done["end"] == "finished" and done["turns"] == 4 and done["tables"] == 1 and done["charts"] == 1
    # The writer saw the results and the rule, and was given no tools.
    w = chat.calls[-1]
    assert w["tools"] is None and w["stream"]
    prompt = w["messages"][0]["content"]
    assert "T1 - Graffiti by year" in prompt and "ONLY numbers" in prompt and "Hand-off types" in prompt


def test_a_rejected_query_is_an_error_the_agent_can_recover_from(store):
    chat = Script([
        [("run_sql", {"sql": "DROP TABLE requests", "title": "Drop it"})],
        [("run_sql", {"sql": "SELECT * FROM texts", "title": "Raw text table"})],
        [("run_sql", {"sql": "SELECT fts_main_texts.match_bm25(1, 'rats') FROM requests", "title": "FTS direct"})],
        [("run_sql", {"sql": "SELECT count(*) AS n FROM requests", "title": "All requests"})],
        [("finish", {"findings": "T1: total"})],
    ], writer=f"The record holds {N} requests (T1).")
    ev = run(store, chat)
    steps = of(ev, "step")
    assert [s["ok"] for s in steps] == [False, False, False, True, True]
    assert "SQLRejected" in steps[0]["summary"]
    assert "unknown table 'texts'" in steps[1]["summary"]          # the index's table is not model-queryable
    assert "not allowed" in steps[2]["summary"]                    # nor are the fts functions
    # The error went back to the model as data.
    tool_msgs = [m for m in chat.calls[1]["messages"] if m["role"] == "tool"]
    assert "SQLRejected" in tool_msgs[0]["content"]
    assert of(ev, "grounding")[0]["ungrounded"] == []


STRAY = ("SELECT year, count(*) AS requests FROM requests WHERE service_name = 'Illegal Dumping' "
         "AND district_now IS NOT NULL GROUP BY year ORDER BY 2 DESC")
DUMPING = "SELECT year, count(*) AS requests FROM requests WHERE service_name = 'Illegal Dumping' GROUP BY year ORDER BY 2 DESC"


def test_a_stray_district_filter_is_refused_and_the_agent_drops_it(store):
    chat = Script([
        [("run_sql", {"sql": STRAY, "title": "Dumping by year"})],
        [("run_sql", {"sql": DUMPING, "title": "Dumping by year"})],
        [("finish", {"findings": "T1: dumping by year"})],
    ])
    ev = run(store, chat, "Which years had the most illegal dumping reports?")
    steps = of(ev, "step")
    assert [s["ok"] for s in steps] == [False, True, True]
    assert "district_filter" in steps[0]["summary"]
    # The refused query made no table, so the writer can only cite the corrected one.
    tables = of(ev, "table")
    assert [t["id"] for t in tables] == ["T1"] and "district_now" not in tables[0]["sql"]
    tool_msgs = [m for m in chat.calls[1]["messages"] if m["role"] == "tool"]
    assert "`district_now IS NOT NULL`" in tool_msgs[0]["content"]


def test_a_district_filter_sent_again_runs_and_is_only_refused_once_an_answer(store):
    other = STRAY.replace("Illegal Dumping", "Graffiti")
    chat = Script([
        [("run_sql", {"sql": STRAY, "title": "Located dumping by year"})],
        [("run_sql", {"sql": STRAY, "title": "Located dumping by year"})],
        [("run_sql", {"sql": other, "title": "Located graffiti by year"})],
        [("finish", {"findings": "T1, T2: located requests by year"})],
    ])
    ev = run(store, chat, "How many requests with a known district were there each year?")
    assert [s["ok"] for s in of(ev, "step")] == [False, True, True, True]
    assert all("district_now" in t["sql"] for t in of(ev, "table"))


def test_search_text_counts_every_word_and_matches_a_direct_query(store):
    r = store.search_text("rats alley")
    _, ref, _ = store.run("SELECT count(*) FROM requests WHERE regexp_matches(description, '(?i)\\brats\\b') "
                          "AND regexp_matches(description, '(?i)\\balley\\b')")
    assert r["matches"] == ref[0][0] == 100
    assert sum(n for _, n in r["by_year"]) == 100 and r["examples"] and r["engine"] in ("bm25", "regexp")
    # Stemmed: "flooded" finds "flooding".
    assert store.search_text("flooded basement")["matches"] == 100
    # The map predicate it suggests is guard-clean and selects the same requests.
    from_map = store.run(f"SELECT count(*) FROM requests WHERE {r['map_where']}")[1][0][0]
    assert from_map == 100
    assert store.search_text("the and of")["error"] == "no_search_words"
    assert store.search_text("rats", year_from=2025)["matches"] == store.run(
        "SELECT count(*) FROM requests WHERE description ILIKE '%rats%' AND year >= 2025")[1][0][0]


def test_search_results_are_evidence_and_appear_as_a_table(store):
    chat = Script([
        [("search_text", {"query": "rats"})],
        [("finish", {"findings": "T1: rats"})],
    ], writer="Descriptions mentioning rats: 100 requests (T1).")
    ev = run(store, chat, "What do residents say about rats?")
    t = of(ev, "table")[0]
    assert t["kind"] == "search" and t["columns"] == ["year", "requests_mentioning"]
    assert of(ev, "grounding")[0] == {"checked": 1, "ungrounded": []}
    assert "100 requests' descriptions contain every word" in chat.calls[-1]["messages"][0]["content"]


def test_charts_only_draw_tables_the_agent_has(store):
    a = deep.DeepResearch(store, None, "q")
    async def go(*calls):
        return [await a.call(n, args) for n, args in calls]
    out = asyncio.run(go(
        ("make_chart", {"table": "T1", "kind": "bar", "x": "year", "y": ["n"], "title": "None yet"}),
        ("run_sql", {"sql": "SELECT service_name, count(*) AS n FROM requests GROUP BY 1 ORDER BY 2 DESC", "title": "Types"}),
        ("make_chart", {"table": "T1", "kind": "bar", "x": "service_name", "y": ["service_name"], "title": "Bad y"}),
        ("make_chart", {"table": "T1", "kind": "bar", "x": "nope", "y": ["n"], "title": "Bad x"}),
        ("run_sql", {"sql": "SELECT requested_date, count(*) AS n FROM requests GROUP BY 1 ORDER BY 1", "title": "Days"}),
        ("make_chart", {"table": "T2", "kind": "bar", "x": "requested_date", "y": ["n"], "title": "Too many bars"}),
        ("make_chart", {"table": "T1", "kind": "pie", "x": "service_name", "y": ["n"], "title": "Pie"}),
        ("make_chart", {"table": "T1", "kind": "bar", "x": "service_name", "y": ["n"], "title": "Types"}),
    ))
    assert [o.get("error") for o in out] == ["unknown_table", None, "not_numeric", "unknown_column", None,
                                             "too_many_rows", "invalid_arguments", None]
    assert out[-1]["chart"] == "C1"


def test_finish_is_refused_until_a_query_has_returned_rows(store):
    chat = Script([
        [("finish", {"findings": "nothing to say yet"})],
        [("run_sql", {"sql": "SELECT count(*) AS n FROM requests WHERE year = 1999", "title": "Empty"})],
        [("finish", {"findings": "still nothing"})],
        [("run_sql", {"sql": "SELECT count(*) AS n FROM requests", "title": "All"})],
        [("finish", {"findings": "T2: total"})],
    ])
    ev = run(store, chat)
    # count(*) of nothing is a row holding 0 -- an answer, so the second finish is accepted.
    assert [(s["tool"], s["ok"]) for s in of(ev, "step")] == [("finish", False), ("run_sql", True), ("finish", True)]
    assert "no_evidence" in of(ev, "step")[0]["summary"]
    assert of(ev, "done")[0]["end"] == "finished"


def test_the_turn_limit_still_ends_in_a_briefing_from_what_was_found(store, monkeypatch):
    monkeypatch.setattr(deep, "MAX_TURNS", 3)
    chat = Script([[("run_sql", {"sql": f"SELECT count(*) AS n FROM requests WHERE year >= {2020 + k}",
                                 "title": f"From {2020 + k}"})] for k in range(10)])
    ev = run(store, chat)
    assert len(of(ev, "step")) == 3
    assert any("Turn limit (3)" in d["text"] for d in of(ev, "note"))
    assert of(ev, "done")[0]["end"] == "turn_limit" and of(ev, "token")


def test_repeated_calls_and_unparsed_arguments_are_refused(store):
    same = ("run_sql", {"sql": "SELECT count(*) AS n FROM requests", "title": "All"})
    chat = Script([[same], [same], [same], [("run_sql", {"__unparsed__": "{bad"})], [("finish", {"findings": "T1: the total count"})]])
    ev = run(store, chat)
    oks = [(s["tool"], s["ok"], s["summary"][:16]) for s in of(ev, "step")]
    assert oks[2][1] is False and "repeated_call" in oks[2][2]
    assert oks[3][1] is False and "invalid_argument" in oks[3][2]
    assert of(ev, "done")[0]["end"] == "finished"


def test_an_unreachable_model_is_an_error_not_a_hang(store):
    ev = run(store, Script([llm.LLMError("Ollama unavailable")]))
    assert [e for e, _ in ev][-1] == "error" and "did not answer" in of(ev, "error")[0]["text"]


def test_a_model_failure_mid_research_still_writes_from_the_results(store):
    chat = Script([[("run_sql", {"sql": "SELECT count(*) AS n FROM requests", "title": "All"})],
                   llm.LLMError("deadline")], writer=f"{N} requests (T1).")
    ev = run(store, chat)
    assert any("failed mid-research" in d["text"] for d in of(ev, "note"))
    assert of(ev, "done")[0]["end"] == "model_error"


def test_two_unparseable_tool_calls_end_the_research(store):
    chat = Script([[("run_sql", {"sql": "SELECT count(*) AS n FROM requests", "title": "All"})],
                   llm.ModelOutputError("XML syntax error"), llm.ModelOutputError("XML syntax error")])
    ev = run(store, chat)
    assert of(ev, "done")[0]["end"] == "malformed"


def test_the_map_filter_goes_through_the_same_guard_as_the_map(store):
    a = deep.DeepResearch(store, None, "q")
    async def go(*calls):
        return [await a.call("map_filter", {"where": w, "label": "Map it"}) for w in calls]
    out = asyncio.run(go("1=1; DROP TABLE requests", "rid IN (SELECT rid FROM texts)", "year = 1999",
                         "service_name = 'Streets'"))
    assert out[0]["error"] == "SQLRejected" and out[1]["error"] == "SQLRejected"
    assert out[2] == {"matching": 0, "on_map": 0, "note": "the predicate matches no requests"}
    assert out[3]["matching"] == 250


# -- grounding -----------------------------------------------------------------------

@pytest.mark.parametrize("text,known,ungrounded", [
    ("There were 1,234 requests.", {1234.0}, []),
    ("There were 1,235 requests.", {1234.0}, ["1,235"]),
    ("Median 2.5 days, mean 3.14.", {2.5, 3.1416}, []),
    ("About 42% were open.", {0.4213}, []),               # a 0-1 share written as a percentage
    ("About 42.1 percent were open.", {0.4213}, []),
    ("Nearly 1.2 million calls.", {1_234_567.0}, []),
    ("It fell by 312.", {-312.0}, []),                    # the size of a negative change
    ("It rose by 312.", {100.0, 412.0}, ["312"]),         # arithmetic the writer was told not to do
    ("In 2019, 5 types; district 14 led; see SR-STRT-25-012345 on 2025-08-12, Jun 15-17 (T3).", set(), []),
    ("Requests rose 18% from 2023.", {100.0}, ["18%"]),
    ("Louisville's 311 line took 4,512 calls.", {4512.0}, []),               # the service's name is not a figure
])
def test_grounding_flags_numbers_no_tool_returned(text, known, ungrounded):
    assert deep.ground(text, known)["ungrounded"] == ungrounded


def test_numbers_in_the_question_are_not_flagged():
    assert deep.ground("Over the 90 days asked about, 77 requests.", {77.0}, exempt_text="last 90 days")["ungrounded"] == []


def test_the_writer_sees_at_most_25_rows_a_table(store):
    a = deep.DeepResearch(store, None, "q")
    asyncio.run(a.call("run_sql", {"sql": "SELECT rid, requested_date FROM requests ORDER BY rid", "title": "Many"}))
    ev = a.evidence()
    assert "(25 of 500 rows)" in ev and ev.count("SR-TEST-25-") == 25


def test_the_writer_is_told_which_year_is_partial(store):
    a = deep.DeepResearch(store, None, "Which years had the most illegal dumping reports?")
    hi = store.date_range[1]
    prompt = a.write_messages()[0]["content"]
    assert f"{hi.year} is the only partial year (through {hi}); {hi.year - 1} and every earlier year are complete" in prompt
    # ...and so is the research agent, whose findings the writer repeats.
    schema = deep.research._plan_schema(store)
    assert f"{hi.year} is the only partial year (through {hi});\n{hi.year - 1} and every earlier year are complete" in schema


def test_system_prompt_carries_the_schema_rules_and_turn_budget(store):
    sys_msg = deep.DeepResearch(store, None, "q").messages()[0]["content"]
    assert "NULL status is NOT open" in sys_msg and "count(DISTINCT rid)" in sys_msg
    assert f"at most {deep.MAX_TURNS} turns" in sys_msg and "IN SQL" in sys_msg
    # Every tool's schema is strict and validated before it runs.
    assert all(t["function"]["parameters"]["additionalProperties"] is False for t in deep.TOOLS)


def test_without_the_extension_search_falls_back_to_word_regexps_with_the_same_counts(store, monkeypatch, tmp_path):
    monkeypatch.setattr(store_mod, "FTS_EXTENSION_DIR", str(tmp_path / "no-extensions"))
    plain = Store(store.path)
    if plain.text_engine != "regexp":
        pytest.skip("this environment has the fts extension in DuckDB's default directory")
    for q in ("rats alley", "flooded basement"):
        assert plain.search_text(q)["matches"] == store.search_text(q)["matches"] == 100


def test_the_endpoints_are_registered_and_the_page_modules_revalidate():
    (main,) = load("backend.main")
    paths = {getattr(r, "path", None) for r in main.app.routes}
    assert {"/api/research/ask", "/api/research/deep", "/api/insights/aging", "/api/insights/hotspots",
            "/api/insights/equity", "/api/insights/brief"} <= paths
    if not main.FRONTEND_DIR.is_dir():
        pytest.skip("no frontend directory here (the image has one)")
    from fastapi.testclient import TestClient
    r = TestClient(main.app).get("/static/js/app.js")      # no lifespan: no store, no model needed
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache" and r.headers.get("etag")
