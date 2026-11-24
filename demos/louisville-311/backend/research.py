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

Phase 3 loaded 2010-2026: five record systems, and each lacks something.
Close dates exist only from 2022 (and partly Jun-Dec 2019); OPEN before 2022
is a frozen export, not a backlog; 2010-2019 types are old codes mapped onto
today's; resident text starts in 2020; a time of day exists only before mid
2019. The `coverage` table holds those facts per year, and the rules below make
the SQL respect them and the briefing say so.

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
Loaded: {date_min} to {date_max} ({rows} requests). {last_year} is the only partial year (through {date_max});
{prior_year} and every earlier year are complete (2019 has two gaps, below). From five record systems ("eras"):
'A' 2010-2016, 'B' 2017 to 2019-06-14, 'C' 2019-06-18 to 2019-12-18, 'D' 2020-2021, 'E' 2022 on.
  rid               VARCHAR  service request id, e.g. 'SR-STRT-25-012345' (plain numbers before mid 2019).
                             Before mid 2019 a repeat call about the same request added a row with the same
                             rid: there a row is a call; count(DISTINCT rid) counts requests
  era               VARCHAR  'A'..'E' as above
  requested_date    DATE     day the request was made
  requested_hour    TINYINT  0..23, local hour it was made -- ONLY 2010 to mid 2019 (eras A, B); NULL after
  year              SMALLINT year of requested_date
  month             TINYINT  1..12, month of requested_date
  closed_date       DATE     day it was closed. NULL while open -- and NULL for EVERY request of 2010 to
                             mid 2019 and of 2020-2021: those systems' exports have no close dates
  days_to_close     INTEGER  closed_date - requested_date in days; NULL while open or not recorded.
                             Hand-off types (Streets, Traffic Signals, Street Signs, Sidewalks/Curbs, Street
                             Lights, Drainage and Sewer, KYTC, Solid Waste Missed Services, Solid Waste
                             Container Request, Animal Issue) close the day they are passed to the department,
                             so their days_to_close is ~0 and says nothing about when the repair was done
  status            VARCHAR  'OPEN' | 'CLOSED' | NULL. From 2022: as of {as_of} (when the city last
                             republished the layer{as_of_detail}). Before 2022 the layers are frozen exports
                             (last edited 2022-06-18): CLOSED is kept, and a request the old system left
                             open is NULL (not known) -- there is no backlog before 2022.
  status_raw        VARCHAR  the status exactly as that year's system recorded it
                             Age of an OPEN request: date_diff('day', requested_date, DATE '{as_of}').
                             days_to_close is NULL for open requests -- never average it to get an age.
  service_name      VARCHAR  request type in TODAY's categories; one of: {services}
                             Older years' types are mapped onto today's (see type_mapping).
                             'Other (legacy type)' = an old type with no counterpart today.
  service_name_raw  VARCHAR  the type exactly as filed that year: 2010-2019 short codes such as
                             'HIGH GRASS WEEDS', 'STREET POTHOLE', 'SNOW REMOVAL'
  type_mapping      VARCHAR  'as_filed' | 'crosswalk' (an old code mapped to today's type) | 'no_modern_type'
  service_group     VARCHAR  coarse group; one of: {groups}
  info_only         BOOLEAN  TRUE for NSR "non-service requests": questions answered on the call.
                             They are logged, never worked, and stay OPEN forever.
  agency            VARCHAR  responsible agency -- NULL on most rows; NULL means "not recorded"
  channel           VARCHAR  how it arrived, e.g. 'Call Center'; often NULL (not recorded)
  description       VARCHAR  free text from the caller / call-taker (contact details masked). NULL for EVERY
                             request before 2020 (those systems kept no resident text) and often after
  address           VARCHAR  street address or intersection, upper case; NULL when not given
  zip               VARCHAR  5-digit ZIP
  council_district  TINYINT  Metro Council district 1..26 AS RECORDED at the time; NULL when not recorded
                             (and for all of Jun 2019 - 2021). District lines were redrawn for 2023.
  district_now      TINYINT  the district under TODAY's lines, from the request's location (all years)
  lat, lon          DOUBLE   location (WGS84); NULL when the request has no usable location
  geo_quality       VARCHAR  'source' (located by the city) | 'address_match' | 'street_match' (2019-2021
                             requests located from their address) | 'placeholder' | 'none'

Table `coverage` -- one row per year: year, era, requests, first_day, last_day, and SHARES (0..1, e.g. 0.52 means
52% -- not booleans) of that year's requests with each field: has_closed_date, has_description, located_by_city, located_by_address,
has_recorded_district, type_as_filed, type_crosswalked, type_legacy_only, has_time_of_day, info_calls,
repeat_call_rows (the share of rows that are a repeat call under an earlier request's rid)."""

# The SQL rules both research modes follow (quick: one plan call; deep: the agent's run_sql).
RULES = """- Only the tables `requests` and `coverage`. Plain SELECT. No semicolons. Literal values, no `?` placeholders.
- Aggregate when the question asks about totals, trends, rankings or comparisons (GROUP BY, ORDER BY).
- Answer every part of the question, each measure in its own column, and rank by the measure the
  question names first. Extra measures come from FILTER, e.g. count(*) FILTER (WHERE status = 'OPEN') AS still_open.
- Comparing two or three years: one column per year, e.g. count(*) FILTER (WHERE year = 2025) AS y2025,
  count(*) FILTER (WHERE year = 2026) AS y2026. A trend over many years: one row per year (GROUP BY year
  ORDER BY year). The latest year is not complete; 2019 is missing Jun 15-17 and Dec 19-31.
- Close times and open backlogs exist only from 2022: add `year >= 2022` to any query about days_to_close,
  closed_date, status or open requests. If the question asks about earlier years, still answer from 2022 on.
- NULL status is NOT open: it means the record does not say. "Still open" is always status = 'OPEN'. Asked
  how many requests from a year before 2022 are open, count status = 'OPEN' for that year (it is 0) and
  let the briefing say the old system's export does not record it.
- Types across years: service_name is comparable across all years. For a kind of request that has no type
  today (snow removal, smoke detectors), match the old code: regexp_matches(service_name_raw, '(?i)snow').
  A plain substring, no \\b: old codes run words together ('NSNOW REMOVAL' is snow removal too).
- Free-text searches (description) only cover 2020 on.
- "How many requests" across years before and after mid 2019: count(DISTINCT rid) is requests, count(*) is
  calls; before mid 2019 repeat calls share a rid. Say which one the answer counts.
- Council districts: use district_now (today's lines, every year) with `district_now IS NOT NULL`.
  council_district is the district as recorded at the time and is missing for Jun 2019 - 2021: use it
  only when the question asks for the district as recorded. A query that does not group or compare by
  district has no district filter: about a quarter of requests have no district, and its counts include them.
- Hour of day: requested_hour, which exists only for 2010 to mid 2019; say so.
- Limit years with `year` (year BETWEEN 2010 AND 2018), never with `era`: eras do not follow calendar years
  (2019 is split between B and C).
- When listing individual requests, include rid, requested_date, service_name, status, address and order by requested_date DESC.
- Keep result tables under 50 rows. Round averages with round(x, 1).
- Backlogs, open counts and close times are about real work: add `NOT info_only` unless the question is about info calls.
- "What data is there for year X / which years have close dates": SELECT from `coverage`.
- Close times: use days_to_close with status = 'CLOSED'. Prefer median(days_to_close) over avg -- a few very old requests skew the mean.
- Match request types by exact service_name from the list above. Match words in free text with
  regexp_matches(description, '(?i)\\brats?\\b') -- a plain ILIKE '%rat%' also matches "separate" and "rate".
- Grouping by council_district (as recorded): add `council_district IS NOT NULL`.
- In DuckDB `/` is FLOAT division. Weeks: date_trunc('week', requested_date). Day of week: dayname(requested_date)."""

PLAN_PROMPT = """You turn questions about Louisville's 311 service requests into DuckDB SQL.

{schema}

Reply with ONE JSON object and nothing else:
{{"title": "<short title for the answer, under 60 chars>",
  "sql": "<one DuckDB SELECT over `requests` that answers the question as a small table>",
  "map_where": "<a SQL boolean predicate over `requests` columns selecting the requests the question is about, or empty string>"}}

Rules:
""" + RULES + """
- map_where must not contain GROUP BY, ORDER BY, LIMIT or subqueries.

Examples:
Q: Which council districts had the most illegal dumping reports?
{{"title": "Illegal dumping reports by council district", "sql": "SELECT council_district, count(*) AS requests FROM requests WHERE service_name = 'Illegal Dumping' AND council_district IS NOT NULL GROUP BY council_district ORDER BY requests DESC LIMIT 26", "map_where": "service_name = 'Illegal Dumping'"}}
Q: Which request types take longest to close?
{{"title": "Median days to close by request type", "sql": "SELECT service_name, count(*) AS closed, median(days_to_close) AS median_days FROM requests WHERE status = 'CLOSED' AND NOT info_only GROUP BY service_name HAVING count(*) >= 50 ORDER BY median_days DESC LIMIT 20", "map_where": ""}}
Q: How did missed trash pickups trend by month?
{{"title": "Missed solid-waste pickups by month", "sql": "SELECT month, count(*) AS requests FROM requests WHERE service_name = 'Solid Waste Missed Services' GROUP BY month ORDER BY month", "map_where": "service_name = 'Solid Waste Missed Services'"}}
Q: How have high weeds and grass complaints changed since 2010?
{{"title": "High weeds and grass requests by year", "sql": "SELECT year, count(*) AS requests FROM requests WHERE service_name = 'High Weeds/Grass' GROUP BY year ORDER BY year", "map_where": "service_name = 'High Weeds/Grass'"}}
Q: Show recent reports that mention rats
{{"title": "Recent requests mentioning rats", "sql": "SELECT rid, requested_date, service_name, status, address, description FROM requests WHERE regexp_matches(description, '(?i)\\\\brats?\\\\b') ORDER BY requested_date DESC LIMIT 25", "map_where": "regexp_matches(description, '(?i)\\\\brats?\\\\b')"}}
"""

REPAIR_PROMPT = """That SQL could not run: {error}
Fix it and reply with the corrected JSON object only."""

# The caveats both research modes state when they apply (quick: the summary; deep: the writer).
CAVEATS = """Caveats to state when they apply to THIS answer:
- The data loaded covers requests made {date_min} to {date_max}; open/closed status is as of {as_of}.
  {last_year} is the only partial year (through {date_max}); {prior_year} and every earlier year are complete.
- The city changed record systems in 2017, mid 2019, 2020 and 2022. Before 2022 there are no close dates
  (except part of Jun-Dec 2019) and OPEN is a frozen export, not a backlog; types before mid 2019 are old
  codes mapped onto today's types; descriptions start in 2020; 2020-2021 locations come from the address.
  Year-to-year changes can partly reflect these system changes. 2019 is missing Jun 15-17 and Dec 19-31.
- A time of day exists only for 2010 to mid 2019.
- "Agency" is blank on most requests, so agency counts cover only requests where it was recorded.
- Requests with no location are not on the map and drop out of district or ZIP breakdowns.
- Info calls (NSR) are questions, not work; they are never closed.
- Hand-off types (Streets, Traffic Signals, Street Signs, Sidewalks/Curbs, Street Lights, Drainage and Sewer,
  KYTC, Solid Waste Missed Services, Solid Waste Container Request, Animal Issue): a close time is the day the
  request was passed to the department, not the day it was fixed -- a median of 0 days means "handed off the
  same day". Say so whenever the answer gives their close times.
- Before 2022 a request's open/closed state is not known when status is NULL: never call those "open".
"""

SUMMARY_PROMPT = """You are a city-services analyst briefing Louisville Metro staff and residents.

Question: {question}
SQL that was run: {sql}
Result ({shown} of {total} rows):
{table}

Write 3-5 plain sentences answering the question. Use ONLY numbers that appear in the
result above -- do not estimate, extrapolate, or add outside facts. If the result is empty
or cannot answer the question, say so in one sentence.
""" + CAVEATS + """No headings, no bullet points, no markdown."""


def _plan_schema(store) -> str:
    return SCHEMA.format(
        rows=f"{store.rows:,}", **date_args(store),
        as_of_detail=_as_of_detail(store),
        services="; ".join(f"'{s['name']}'" for s in store.services),
        groups="; ".join(f"'{g}'" for g in GROUP_NAMES),
    )


def _as_of_detail(store) -> str:
    """'; 2022 rows as of 2026-06-08, 2023 rows as of 2026-11-11, ...' for the layers whose
    status is current (republished since 2023); the frozen pre-2022 layers are described
    in the schema instead of listed one by one."""
    by = getattr(store, "as_of_by_layer", {}) or {}
    live = {layer: d for layer, d in by.items() if d.year >= 2023}
    if len(set(live.values())) <= 1:
        return ""
    def year(layer):
        tail = layer.rsplit("_", 1)[-1]
        return tail if tail.isdigit() else layer
    return "; " + ", ".join(f"{year(layer)} rows as of {d}" for layer, d in sorted(live.items(), key=lambda kv: year(kv[0])))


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
        table=format_table(columns, rows), **date_args(store))}]


def date_args(store) -> dict:
    """The record's dates, for SCHEMA and CAVEATS in both modes. Both name the one partial year and
    the complete year before it: told only "{last_year} is partial; every earlier year is complete",
    the deep agent still called the top row of a by-year ranking (2025) "a partial year through
    November" in about 4 answers of 9, and the writer repeated it."""
    hi = store.date_range[1]
    return {"date_min": store.date_range[0], "date_max": hi, "as_of": store.as_of,
            "last_year": hi.year if hi else "the latest year", "prior_year": hi.year - 1 if hi else "the year before"}
