"""Research chatbot, quick mode: question -> DuckDB SQL -> grounded summary.

Ported from wildfire-atlas/backend/analyst.py. Two model calls per question:
  1. plan: the question becomes JSON {title, sql, map_where}. `sql` answers the
     question as a small table; `map_where` is the predicate that lights up the
     matching requests on the map. Both go through sqlguard before anything runs.
  2. summary: the model sees the question, the SQL, and the RESULT TABLE ONLY
     (capped at SUMMARY_ROWS). It never sees the underlying rows, so every
     number it writes is one it was handed -- the rule the whole suite runs by.

What is 311-specific is the schema and the caveats. This data has traps a
plain reading falls into (info calls that never close, agency mostly blank,
dates without times, a third of rows with no location); they are in the plan
prompt so the SQL avoids them and in the summary prompt so the briefing says so.

`chat` is injected so the tests can drive this with a fake model.
"""

from __future__ import annotations

import datetime as _dt
import decimal
import json
from typing import Any

from backend.catalog import GROUP_NAMES

SUMMARY_ROWS = 50

SCHEMA = """Table `requests` -- Louisville Metro 311 service requests, one row per request.
Loaded: {date_min} to {date_max} ({rows} requests).
  rid               VARCHAR  service request id, e.g. 'SR-STRT-25-012345'
  requested_date    DATE     day the request was made (the source has NO time of day)
  year              SMALLINT year of requested_date
  month             TINYINT  1..12, month of requested_date
  closed_date       DATE     day it was closed; NULL while open
  days_to_close     INTEGER  closed_date - requested_date in days; NULL while open
  status            VARCHAR  'OPEN' | 'CLOSED', as of {as_of} (when the city last republished the data{as_of_detail}).
                             Age of an OPEN request: date_diff('day', requested_date, DATE '{as_of}').
                             days_to_close is NULL for open requests -- never average it to get an age.
  service_name      VARCHAR  request type; one of: {services}
  service_group     VARCHAR  coarse group; one of: {groups}
  info_only         BOOLEAN  TRUE for NSR "non-service requests": questions answered on the call.
                             They are logged, never worked, and stay OPEN forever.
  agency            VARCHAR  responsible agency -- NULL on ~89% of rows; NULL means "not recorded"
  channel           VARCHAR  how it arrived, e.g. 'Call Center'; often NULL (not recorded)
  description       VARCHAR  free text from the caller / call-taker (contact details masked); often NULL
  address           VARCHAR  street address or intersection, upper case; NULL when not given
  zip               VARCHAR  5-digit ZIP
  council_district  TINYINT  Metro Council district 1..26; NULL when not recorded
  lat, lon          DOUBLE   location (WGS84); NULL when the request has no usable location"""

PLAN_PROMPT = """You turn questions about Louisville's 311 service requests into DuckDB SQL.

{schema}

Reply with ONE JSON object and nothing else:
{{"title": "<short title for the answer, under 60 chars>",
  "sql": "<one DuckDB SELECT over `requests` that answers the question as a small table>",
  "map_where": "<a SQL boolean predicate over `requests` columns selecting the requests the question is about, or empty string>"}}

Rules:
- Only the table `requests`. Plain SELECT. No semicolons. Literal values, no `?` placeholders.
- Aggregate when the question asks about totals, trends, rankings or comparisons (GROUP BY, ORDER BY).
- Answer every part of the question, each measure in its own column, and rank by the measure the
  question names first. Extra measures come from FILTER, e.g. count(*) FILTER (WHERE status = 'OPEN') AS still_open.
- Comparing years: keep them apart, one column per year, e.g. count(*) FILTER (WHERE year = 2025) AS y2025,
  count(*) FILTER (WHERE year = 2026) AS y2026 -- and note that the latest year is not complete.
- When listing individual requests, include rid, requested_date, service_name, status, address and order by requested_date DESC.
- Keep result tables under 50 rows. Round averages with round(x, 1).
- Backlogs, open counts and close times are about real work: add `NOT info_only` unless the question is about info calls.
- Close times: use days_to_close with status = 'CLOSED'. Prefer median(days_to_close) over avg -- a few very old requests skew the mean.
- Match request types by exact service_name from the list above. Match words in free text with
  regexp_matches(description, '(?i)\\brats?\\b') -- a plain ILIKE '%rat%' also matches "separate" and "rate".
- Grouping by council_district: add `council_district IS NOT NULL`.
- In DuckDB `/` is FLOAT division. Weeks: date_trunc('week', requested_date). Day of week: dayname(requested_date).
- map_where must not contain GROUP BY, ORDER BY, LIMIT or subqueries.

Examples:
Q: Which council districts had the most illegal dumping reports?
{{"title": "Illegal dumping reports by council district", "sql": "SELECT council_district, count(*) AS requests FROM requests WHERE service_name = 'Illegal Dumping' AND council_district IS NOT NULL GROUP BY council_district ORDER BY requests DESC LIMIT 26", "map_where": "service_name = 'Illegal Dumping'"}}
Q: Which request types take longest to close?
{{"title": "Median days to close by request type", "sql": "SELECT service_name, count(*) AS closed, median(days_to_close) AS median_days FROM requests WHERE status = 'CLOSED' AND NOT info_only GROUP BY service_name HAVING count(*) >= 50 ORDER BY median_days DESC LIMIT 20", "map_where": ""}}
Q: How did missed trash pickups trend by month?
{{"title": "Missed solid-waste pickups by month", "sql": "SELECT month, count(*) AS requests FROM requests WHERE service_name = 'Solid Waste Missed Services' GROUP BY month ORDER BY month", "map_where": "service_name = 'Solid Waste Missed Services'"}}
Q: Show recent reports that mention rats
{{"title": "Recent requests mentioning rats", "sql": "SELECT rid, requested_date, service_name, status, address, description FROM requests WHERE regexp_matches(description, '(?i)\\\\brats?\\\\b') ORDER BY requested_date DESC LIMIT 25", "map_where": "regexp_matches(description, '(?i)\\\\brats?\\\\b')"}}
"""

REPAIR_PROMPT = """That SQL could not run: {error}
Fix it and reply with the corrected JSON object only."""

SUMMARY_PROMPT = """You are a city-services analyst briefing Louisville Metro staff and residents.

Question: {question}
SQL that was run: {sql}
Result ({shown} of {total} rows):
{table}

Write 3-5 plain sentences answering the question. Use ONLY numbers that appear in the
result above -- do not estimate, extrapolate, or add outside facts. If the result is empty
or cannot answer the question, say so in one sentence.
Caveats to state when they apply to THIS answer:
- The data loaded covers requests made {date_min} to {date_max}; open/closed status is as of {as_of}.
- Dates have no time of day, so nothing can be said about hours.
- "Agency" is blank on most requests, so agency counts cover only requests where it was recorded.
- Requests with no location are not on the map and drop out of district or ZIP breakdowns.
- Info calls (NSR) are questions, not work; they are never closed.
No headings, no bullet points, no markdown."""


def _plan_schema(store) -> str:
    return SCHEMA.format(
        date_min=store.date_range[0], date_max=store.date_range[1], rows=f"{store.rows:,}", as_of=store.as_of,
        as_of_detail=_as_of_detail(store),
        services="; ".join(f"'{s['name']}'" for s in store.services),
        groups="; ".join(f"'{g}'" for g in GROUP_NAMES),
    )


def _as_of_detail(store) -> str:
    """'; 2025 rows as of 2026-11-11, 2026 rows as of 2026-11-08' when layers differ."""
    by = getattr(store, "as_of_by_layer", {}) or {}
    if len(set(by.values())) <= 1:
        return ""
    return "; " + ", ".join(f"{layer.rsplit('_', 1)[-1]} rows as of {d}" for layer, d in sorted(by.items()))


def plan_messages(question: str, store) -> list[dict]:
    system = PLAN_PROMPT.format(schema=_plan_schema(store))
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
    model is shown. Long free text is clipped so 50 descriptions cannot crowd
    out the question."""
    def show(v):
        s = "" if v is None else str(v)
        return s if len(s) <= 160 else s[:157] + "..."
    head = " | ".join(columns)
    body = "\n".join(" | ".join(show(v) for v in r) for r in rows[:limit])
    return head + ("\n" + body if body else "\n(no rows)")


def summary_messages(question: str, sql: str, columns: list[str], rows: list[list], store) -> list[dict]:
    shown = min(len(rows), SUMMARY_ROWS)
    return [{"role": "user", "content": SUMMARY_PROMPT.format(
        question=question.strip(), sql=sql, shown=shown, total=len(rows),
        table=format_table(columns, rows), date_min=store.date_range[0], date_max=store.date_range[1],
        as_of=store.as_of)}]
