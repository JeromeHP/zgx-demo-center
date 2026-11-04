"""Natural-language question -> DuckDB SQL -> grounded summary.

Two model calls per question, both to host Ollama:
  1. plan: the question becomes JSON {title, sql, map_where}. `sql` answers the
     question as a small table; `map_where` is the predicate that lights up the
     matching fires on the map. Both go through sqlguard before anything runs.
  2. summary: the model sees the question, the SQL, and the RESULT TABLE ONLY
     (capped at SUMMARY_ROWS). It never sees the 2.3M underlying rows, so every
     number it writes is one it was handed -- the rule the whole suite runs by.

`chat` is injected so the tests can drive this with a fake model.
"""

from __future__ import annotations

import datetime as _dt
import decimal
import json
from typing import Any, Awaitable, Callable

SUMMARY_ROWS = 50

SCHEMA = """Table `fires` -- US wildfires 1992-2020 (USFS FPA-FOD, 6th edition), one row per fire.
  fod_id          BIGINT   unique id
  name            VARCHAR  fire name (often NULL for small fires)
  year            INTEGER  1992..2020
  discovery_date  DATE
  month           INTEGER  1..12, month of discovery
  discovery_doy   INTEGER  day of year
  cont_date       DATE     containment date (often NULL)
  cause_class     VARCHAR  'Human' | 'Natural' | 'Missing data/not specified/undetermined'
  cause           VARCHAR  general cause; one of: {causes}
                           (lightning fires are cause_class='Natural', cause='Natural')
  acres           DOUBLE   final fire size in acres
  size_class      VARCHAR  A (<0.25ac) B (0.25-10) C (10-100) D (100-300) E (300-1000) F (1000-5000) G (5000+)
  state           VARCHAR  two-letter postal code, e.g. 'CA', 'OR', 'AK'
  county          VARCHAR  county name (may be NULL)
  agency          VARCHAR  reporting agency code: FS, BLM, NPS, FWS, BIA, ST/C&L, ...
  unit_name       VARCHAR  reporting unit, e.g. 'Plumas National Forest'
  owner           VARCHAR  land owner description
  lat, lon        DOUBLE   point of origin (WGS84)"""

REGIONS = ("Regions, when asked: West = AZ CA CO ID MT NV NM OR UT WA WY; "
           "Southeast = AL AR FL GA KY LA MS NC SC TN VA; "
           "Pacific Northwest = OR WA ID; Southwest = AZ NM NV UT; Great Plains = KS NE ND SD OK TX.")

PLAN_PROMPT = """You turn questions about US wildfire history into DuckDB SQL.

{schema}

{regions}

Reply with ONE JSON object and nothing else:
{{"title": "<short title for the answer, under 60 chars>",
  "sql": "<one DuckDB SELECT over `fires` that answers the question as a small table>",
  "map_where": "<a SQL boolean predicate over `fires` columns selecting the fires the question is about, or empty string>"}}

Rules:
- Only the table `fires`. Plain SELECT. No semicolons. Literal values, no `?` placeholders.
- Aggregate when the question asks about totals, trends, rankings or comparisons (GROUP BY, ORDER BY).
- When listing individual fires, include name, year, state, acres and order by acres DESC.
- Keep result tables under 50 rows. Round acres with round(x).
- In DuckDB `/` is FLOAT division. For decades or other buckets use integer division: (year // 10) * 10 AS decade.
- map_where must not contain GROUP BY, ORDER BY, LIMIT or subqueries.

Examples:
Q: Which states burned the most acreage in 2020?
{{"title": "Acres burned by state, 2020", "sql": "SELECT state, count(*) AS fires, round(sum(acres)) AS acres FROM fires WHERE year = 2020 GROUP BY state ORDER BY acres DESC LIMIT 15", "map_where": "year = 2020"}}
Q: Largest lightning fires in Oregon since 2010
{{"title": "Largest lightning fires in Oregon, 2010-2020", "sql": "SELECT name, year, round(acres) AS acres, unit_name FROM fires WHERE state = 'OR' AND cause = 'Natural' AND year >= 2010 ORDER BY acres DESC LIMIT 20", "map_where": "state = 'OR' AND cause = 'Natural' AND year >= 2010"}}
Q: Human-caused fires by month in California
{{"title": "Human-caused fires by month, California", "sql": "SELECT month, count(*) AS fires, round(sum(acres)) AS acres FROM fires WHERE state = 'CA' AND cause_class = 'Human' GROUP BY month ORDER BY month", "map_where": "state = 'CA' AND cause_class = 'Human'"}}
"""

REPAIR_PROMPT = """That SQL could not run: {error}
Fix it and reply with the corrected JSON object only."""

SUMMARY_PROMPT = """You are a wildfire analyst briefing an emergency-management audience.

Question: {question}
SQL that was run: {sql}
Result ({shown} of {total} rows):
{table}

Write 3-5 plain sentences answering the question. Use ONLY numbers that appear in the
result above -- do not estimate, extrapolate, or add outside facts. If the result is empty
or cannot answer the question, say so in one sentence. The record covers 1992-2020 only:
when comparing decades, say that the 1990s means 1992-1999 and the 2020s means 2020 alone,
so neither is a full decade. Note that the record ends in 2020 if the question implies "today".
No headings, no bullet points, no markdown."""


Chat = Callable[[list[dict], dict], Awaitable[dict]]


def plan_messages(question: str, causes: list[str]) -> list[dict]:
    system = PLAN_PROMPT.format(schema=SCHEMA.format(causes="; ".join(f"'{c}'" for c in causes)),
                                regions=REGIONS)
    return [{"role": "system", "content": system}, {"role": "user", "content": question.strip()}]


def parse_plan(text: str) -> dict:
    """Pull {title, sql, map_where} out of the model's reply. Tolerates a code
    fence or prose around the object; raises ValueError if there is none."""
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s.split("\n", 1)[1] if "\n" in s else s
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("model reply contained no JSON object")
    obj = json.loads(s[start:end + 1])
    if not isinstance(obj, dict) or not str(obj.get("sql", "")).strip():
        raise ValueError("model reply had no `sql` field")
    return {"title": str(obj.get("title") or "Answer")[:80],
            "sql": str(obj["sql"]).strip(),
            "map_where": str(obj.get("map_where") or "").strip()}


def _cell(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, decimal.Decimal):
        return float(round(v, 2))
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat()
    return v


def jsonable_rows(rows: list[tuple]) -> list[list]:
    return [[_cell(v) for v in r] for r in rows]


def format_table(columns: list[str], rows: list[list], limit: int = SUMMARY_ROWS) -> str:
    """Pipe table of the first `limit` result rows -- the only data the summary
    model is shown."""
    head = " | ".join(columns)
    body = "\n".join(" | ".join("" if v is None else str(v) for v in r) for r in rows[:limit])
    return head + ("\n" + body if body else "\n(no rows)")


def summary_messages(question: str, sql: str, columns: list[str], rows: list[list]) -> list[dict]:
    shown = min(len(rows), SUMMARY_ROWS)
    return [{"role": "user", "content": SUMMARY_PROMPT.format(
        question=question.strip(), sql=sql, shown=shown, total=len(rows),
        table=format_table(columns, rows))}]
