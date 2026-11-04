"""Wildfire Atlas backend: the SQL fence, the map queries, the ask pipeline.

Runs against a small synthetic Parquet built in tmp_path, so it never needs
the 2.3M-row download or a model. Skips if DuckDB/sqlglot are not installed
(they are listed in demos/requirements.txt).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("sqlglot")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wildfire-atlas" / "backend"))

import analyst  # noqa: E402
from atlas import Atlas, Filters, h3_res_for_zoom  # noqa: E402
from sqlguard import MAX_ROWS, SQLRejected, guard_select, guard_where  # noqa: E402

N = 1000


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    path = tmp_path_factory.mktemp("wf") / "fires.parquet"
    con = duckdb.connect()
    # Deterministic synthetic fires spread over the lower 48. h3_* are fake but
    # bin-shaped: a few distinct values per resolution.
    con.execute(f"""
        COPY (
          SELECT i AS fod_id,
                 CASE WHEN i % 7 = 0 THEN 'Fire ' || i END AS name,
                 1992 + (i % 29) AS year,
                 DATE '1992-01-01' + INTERVAL (i % 365) DAY AS discovery_date,
                 1 + (i % 12) AS month, 1 + (i % 365) AS discovery_doy,
                 NULL::DATE AS cont_date,
                 CASE i % 3 WHEN 0 THEN 'Human' WHEN 1 THEN 'Natural'
                      ELSE 'Missing data/not specified/undetermined' END AS cause_class,
                 CASE i % 3 WHEN 0 THEN 'Arson/incendiarism' WHEN 1 THEN 'Natural'
                      ELSE 'Missing data/not specified/undetermined' END AS cause,
                 (i % 50) * 10.0 + 0.1 AS acres, 'B' AS size_class,
                 25.0 + (i % 24) AS lat, -124.0 + (i % 57) AS lon,
                 CASE WHEN i % 2 = 0 THEN 'CA' ELSE 'OR' END AS state,
                 'County' AS county, 'FS' AS agency, 'Unit' AS unit_name, 'USFS' AS owner,
                 (577164439745200127 + (i % 5))::UBIGINT AS h3_3,
                 (590675238627311615 + (i % 9))::UBIGINT AS h3_4,
                 (599682438370066431 + (i % 17))::UBIGINT AS h3_5,
                 (603651415656710143 + (i % 33))::UBIGINT AS h3_6
          FROM range({N}) t(i)
        ) TO '{path}' (FORMAT parquet)""")
    return Atlas(path)


# -- the SQL fence --------------------------------------------------------------

@pytest.mark.parametrize("sql", [
    "DROP TABLE fires",
    "DELETE FROM fires",
    "INSERT INTO fires SELECT * FROM fires",
    "COPY fires TO '/tmp/x.csv'",
    "ATTACH '/tmp/x.db' AS x",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_parquet('/app/data/fires.parquet')",
    "SELECT * FROM 'data/fires.parquet'",
    "SELECT * FROM fires; DROP TABLE fires",
    "SELECT * FROM duckdb_settings()",
    "SELECT getenv('HOME')",
    "SELECT * FROM other_table",
    "SELECT * FROM main.fires",
    "PRAGMA database_list",
    "SET enable_external_access = true",
    "SELECT * FROM fires WHERE year = ?",
])
def test_guard_rejects(sql):
    with pytest.raises(SQLRejected):
        guard_select(sql)


@pytest.mark.parametrize("sql", [
    "SELECT state, count(*) FROM fires GROUP BY state",
    "WITH big AS (SELECT * FROM fires WHERE acres > 1000) SELECT state, count(*) FROM big GROUP BY 1",
    "SELECT year, sum(acres) FROM fires WHERE cause = 'Natural' GROUP BY year ORDER BY year",
])
def test_guard_accepts_plain_selects_and_caps_them(sql):
    out = guard_select(sql)
    assert f"LIMIT {MAX_ROWS}" in out


def test_guard_keeps_a_smaller_limit_and_caps_a_larger_one():
    assert guard_select("SELECT * FROM fires LIMIT 10").endswith("LIMIT 10")
    assert guard_select("SELECT * FROM fires LIMIT 100000").endswith(f"LIMIT {MAX_ROWS}")


@pytest.mark.parametrize("where", [
    "1=1 UNION SELECT * FROM fires",
    "year = 2020; DROP TABLE fires",
    "year IN (SELECT year FROM read_csv('/etc/passwd'))",
    "TRUE GROUP BY state",
    "TRUE ORDER BY acres LIMIT 1",
])
def test_map_filter_must_be_a_bare_predicate(where):
    with pytest.raises(SQLRejected):
        guard_where(where)


def test_map_filter_accepts_a_predicate():
    assert guard_where("state = 'CA' AND year >= 2010") == "state = 'CA' AND year >= 2010"
    assert guard_where("") == ""


def test_database_itself_cannot_read_files_even_past_the_guard(atlas):
    """The second fence: SQL that never went through sqlguard still cannot
    reach the filesystem or turn external access back on."""
    with pytest.raises(duckdb.Error):
        atlas.run("SELECT * FROM read_csv('/etc/passwd')")
    with pytest.raises(duckdb.Error):
        atlas.run("SET enable_external_access = true")


# -- map queries -------------------------------------------------------------------

def test_zoom_switches_bins_to_points():
    assert h3_res_for_zoom(3.0) == 3
    assert h3_res_for_zoom(5.0) == 4
    assert h3_res_for_zoom(6.5) == 5
    assert h3_res_for_zoom(8.0) == 6
    assert h3_res_for_zoom(8.6) is None
    assert h3_res_for_zoom(10.0) is None


def test_bins_count_every_fire_in_view(atlas):
    d = atlas.fires(Filters(), None, zoom=3.0)
    assert d["mode"] == "bins" and d["res"] == 3
    assert sum(d["count"]) == d["total_fires"] == N
    assert all(isinstance(c, str) and int(c, 16) for c in d["cell"])


def test_points_are_filtered_and_bbox_bound(atlas):
    f = Filters(cause_classes=["Human"], states=["CA"], year_min=2000, year_max=2010)
    d = atlas.fires(f, (-124.5, 24.0, -100.0, 50.0), zoom=11)
    assert d["mode"] == "points"
    assert d["total_fires"] == len(d["id"]) > 0
    assert all(-124.5 <= x <= -100.0 for x in d["lon"])
    assert set(d["cls"]) == {0}  # Human
    assert d["acres"] == sorted(d["acres"], reverse=True)


def test_model_filter_is_applied_and_viewer_input_is_bound(atlas):
    all_ = atlas.fires(Filters(), None, zoom=3.0)["total_fires"]
    ca = atlas.fires(Filters(where="state = 'CA'"), None, zoom=3.0)["total_fires"]
    assert 0 < ca < all_
    # A viewer-supplied value with SQL in it is a parameter, not SQL.
    assert atlas.fires(Filters(states=["CA' OR '1'='1"]), None, zoom=3.0)["total_fires"] == 0
    with pytest.raises(SQLRejected):
        Filters(where="1=1; DROP TABLE fires").sql()


def test_timeline_ignores_the_year_range(atlas):
    t = atlas.timeline(Filters(year_min=2000, year_max=2000))
    assert t["year"][0] == 1992 and t["year"][-1] == 2020
    assert sum(t["count"]) == N


def test_fire_detail(atlas):
    f = atlas.fire(7)
    assert f["fod_id"] == 7 and f["name"] == "Fire 7"
    assert atlas.fire(10**9) is None


# -- the ask pipeline -----------------------------------------------------------------

def test_parse_plan_tolerates_fences_and_prose():
    p = analyst.parse_plan('Sure!\n```json\n{"title": "T", "sql": "SELECT 1 FROM fires", "map_where": ""}\n```')
    assert p["sql"] == "SELECT 1 FROM fires" and p["title"] == "T"
    with pytest.raises(ValueError):
        analyst.parse_plan("I cannot help with that")


def test_summary_sees_the_result_table_only_and_capped():
    rows = [[f"S{i}", i] for i in range(80)]
    msg = analyst.summary_messages("q?", "SELECT ...", ["state", "fires"], rows)[0]["content"]
    assert "S49 | 49" in msg and "S50 | 50" not in msg
    assert "(50 of 80 rows)" in msg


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


def _events(atlas, model, question="Which states?"):
    import main  # noqa: E402 -- imports FastAPI; only needed for the pipeline

    async def collect():
        out = []
        async for chunk in main.answer(atlas, question, model):
            ev = chunk.split("\n")[0].removeprefix("event: ")
            data = json.loads(chunk.split("\n")[1].removeprefix("data: "))
            out.append((ev, data))
        return out

    return asyncio.run(collect())


def test_ask_runs_guarded_sql_and_streams_a_summary(atlas):
    model = FakeModel([json.dumps({"title": "By state", "map_where": "state = 'CA'",
                                   "sql": "SELECT state, count(*) AS fires FROM fires GROUP BY state ORDER BY state"})])
    ev = _events(atlas, model)
    result = next(d for e, d in ev if e == "result")
    assert result["columns"] == ["state", "fires"]
    assert result["rows"] == [["CA", N // 2], ["OR", N // 2]]
    assert "LIMIT" in result["sql"] and result["map_where"] == "state = 'CA'"
    assert "".join(d["text"] for e, d in ev if e == "token").strip() == "Briefing text."
    assert ev[-1][0] == "done"
    # The summary prompt carried the result rows -- and no others.
    summary_prompt = model.seen[-1][0]["content"]
    assert "CA | 500" in summary_prompt and "Fire 7" not in summary_prompt


def test_ask_repairs_once_after_a_rejected_query(atlas):
    model = FakeModel([
        json.dumps({"title": "x", "sql": "DROP TABLE fires", "map_where": ""}),
        json.dumps({"title": "x", "sql": "SELECT count(*) AS n FROM fires", "map_where": ""}),
    ])
    ev = _events(atlas, model)
    assert any(e == "status" and d["stage"] == "repair" for e, d in ev)
    assert next(d for e, d in ev if e == "result")["rows"] == [[N]]
    # The repair turn told the model what was wrong.
    assert "only SELECT" in model.seen[1][-1]["content"]


def test_ask_gives_up_after_two_bad_queries(atlas):
    bad = json.dumps({"title": "x", "sql": "SELECT * FROM nope", "map_where": ""})
    ev = _events(atlas, FakeModel([bad, bad]))
    assert ev[-1][0] == "error" and not any(e == "result" for e, _ in ev)


def test_ask_reports_an_unreachable_model_instead_of_hanging(atlas):
    """Found live: an exception from the model call ended the SSE stream with
    no event at all, leaving the page on 'Writing SQL...' forever."""
    async def down(messages, options, on_token=None):
        raise RuntimeError("connection refused")

    ev = _events(atlas, down)
    assert ev[-1][0] == "error" and "did not answer" in ev[-1][1]["text"]


def test_ask_retries_once_on_a_cold_model_500(atlas, monkeypatch):
    import httpx
    import main

    real_sleep = asyncio.sleep
    monkeypatch.setattr(main.asyncio, "sleep", lambda _s: real_sleep(0))
    ok = FakeModel([json.dumps({"title": "n", "sql": "SELECT count(*) AS n FROM fires", "map_where": ""})])
    calls = {"n": 0}

    async def cold(messages, options, on_token=None):
        calls["n"] += 1
        if calls["n"] == 1:
            req = httpx.Request("POST", "http://localhost:11434/api/chat")
            raise httpx.HTTPStatusError("500", request=req, response=httpx.Response(500, request=req))
        return await ok(messages, options, on_token)

    ev = _events(atlas, cold)
    assert next(d for e, d in ev if e == "result")["rows"] == [[N]]
    assert ev[-1][0] == "done"


def test_every_model_call_uses_the_small_prompt_batch():
    """Ollama 0.40.3 on GB10 crashes qwen3.6:35b on 1024+-token prompts at the
    default num_batch=512 (measured; see main.NUM_BATCH). Pin what is sent."""
    import httpx
    import main

    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "{}"}, "done": True,
                                         "prompt_eval_count": 1, "eval_count": 1})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await main.ollama_chat(http, [{"role": "user", "content": "x"}], {"json": True, "num_predict": 5})

    asyncio.run(go())
    assert sent[0]["options"]["num_batch"] == 256
    assert sent[0]["think"] is False and sent[0]["format"] == "json"
    assert "json" not in sent[0]["options"]
