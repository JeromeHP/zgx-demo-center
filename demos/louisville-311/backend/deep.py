"""Research deep mode: an agent loop over read-only tools, then a grounded briefing.

Quick mode (research.py) is two model calls: one query, one summary. Deep mode
lets the model work the question the way an analyst would -- look up the exact
type name or old code, query, search what residents wrote, check a surprising
number, chart the result, set the map -- for up to MAX_TURNS model calls. A
separate streamed call then writes the briefing from the tool results alone.

Every number in that briefing is checked against what the tools returned
(`grounding`). A number no tool produced is flagged on screen, not shown as
fact: the suite's rule ("numbers come only from tool results",
wildfire-atlas/backend/analyst.py) made checkable.

The tools are fences, not conveniences:
  run_sql          sqlguard.guard_select, the sealed in-memory store, 8 s timeout
  search_text      the BM25 index built at load (store.search_text); model SQL
                   cannot reach the index or its table
  distinct_values  an allowlist of columns, bound parameters
  make_chart       charts a table the agent already has -- it cannot add numbers
  map_filter       sqlguard.guard_where, the same check the map endpoint applies
  finish           refused until at least one query has returned rows

Loop guardrails are the planner's (agent/planner.py, from PII): arguments
validated against each tool's JSON Schema with errors returned as data, three
identical calls refused, one nudge for a turn with no tool call, one retry for
a tool call Ollama could not parse, results capped before they go back in.

`chat` is injected (an OllamaChat-style callable), so tests drive this with a
scripted fake.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import AsyncIterator

import jsonschema

from backend import research
from backend.llm import LLMError, MODEL_LABEL, ModelOutputError
from backend.sqlguard import SQLRejected, district_filter_note, guard_select, guard_where, stray_district_filter
from backend.store import DISTINCT_COLUMNS, QueryTimeout

logger = logging.getLogger("louisville-311.deep")

MAX_TURNS = int(os.environ.get("DEEP_MAX_TURNS", "8"))
THINK = os.environ.get("DEEP_THINK", "0") == "1"
MODEL_ROWS = 30          # rows of a result the agent sees
UI_ROWS = 200            # rows the browser gets
WRITER_ROWS = 25         # rows per table the writer sees
TOOL_RESULT_CHARS = 6000
MAX_CHARTS = 3
SAMPLING = {"temperature": 0.2, "top_p": 0.9, "num_predict": 1500}
WRITE_OPTIONS = {"temperature": 0.2, "num_predict": 800}


def _fn(name, description, properties, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required), "additionalProperties": False}}}


TABLE_ID = {"type": "string", "pattern": r"^T\d{1,2}$"}
YEAR = {"type": "integer", "minimum": 2000, "maximum": 2100}

TOOLS = [
    _fn("run_sql", "Run ONE read-only DuckDB SELECT over the tables `requests` and `coverage`. Returns a table id "
        "(T1, T2, ...), the columns, and up to 30 rows.", {
            "sql": {"type": "string", "minLength": 10, "maxLength": 4000},
            "title": {"type": "string", "minLength": 3, "maxLength": 160,
                      "description": "what the table shows, e.g. 'Illegal dumping by year'"}},
        ["sql", "title"]),
    _fn("search_text", "Full-text search of what residents and call-takers wrote (descriptions exist from 2020 on). "
        "Stemmed, and every word must appear. Returns the match count, counts by year, type and district, the "
        "best-matching examples, and a map_where predicate for map_filter.", {
            "query": {"type": "string", "minLength": 2, "maxLength": 100,
                      "description": "one to eight content words, e.g. 'needles syringe'"},
            "service_name": {"type": "string", "maxLength": 60, "description": "limit to one request type"},
            "year_from": YEAR, "year_to": YEAR},
        ["query"]),
    _fn("distinct_values", "List the values a column takes, most common first, with request counts and the years "
        "they occur. Use it to find an exact type name or an old 2010-2019 code before filtering on it.", {
            "column": {"type": "string", "enum": list(DISTINCT_COLUMNS)},
            "contains": {"type": "string", "maxLength": 60, "description": "case-insensitive substring"}},
        ["column"]),
    _fn("make_chart", "Chart a table you already have. kind 'line' for years, months or dates on x; 'bar' for "
        "categories (at most 30 rows). y: one to three numeric columns of that table.", {
            "table": TABLE_ID, "kind": {"type": "string", "enum": ["bar", "line"]},
            "x": {"type": "string", "maxLength": 60},
            "y": {"type": "array", "items": {"type": "string", "maxLength": 60}, "minItems": 1, "maxItems": 3},
            "title": {"type": "string", "minLength": 3, "maxLength": 160}},
        ["table", "kind", "x", "y", "title"]),
    _fn("map_filter", "Light up the requests the question is about on the map. `where` is a SQL boolean predicate "
        "over `requests` columns -- no GROUP BY, ORDER BY, LIMIT or subqueries.", {
            "where": {"type": "string", "minLength": 3, "maxLength": 600},
            "label": {"type": "string", "minLength": 3, "maxLength": 160}},
        ["where", "label"]),
    _fn("finish", "Stop researching and hand over to the writer. `findings`: the points the answer should make, "
        "each citing the table id it comes from (e.g. 'T2: district 4 had the most').", {
            "findings": {"type": "string", "minLength": 3, "maxLength": 4000}},
        ["findings"]),
]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}

SYSTEM_PROMPT = """You are the research analyst for Louisville Metro's 311 service requests. You answer ONE question by
working with read-only tools over the city's whole 311 record; a writer then turns your results into the answer.

How to work:
- Plan the 2-5 queries the question needs. You may call several tools in one turn.
- Unsure of an exact type name or an old code? distinct_values first (e.g. column service_name_raw, contains 'SNOW').
- What residents wrote: search_text. Descriptions exist from 2020 on; its counts are requests whose text has every word.
- Compute every number the answer needs IN SQL: differences, shares, per-year changes, rankings. The writer may only
  repeat numbers your tools returned -- it cannot do arithmetic.
- A surprising result (0 rows, a jump at a change of record system) gets a second query or a look at `coverage`
  before you rely on it.
- A trend or ranking of 3 or more rows: make_chart from that table. Then map_filter for the requests the question
  is about, when they can be mapped.
- Then call finish, citing table ids. You have at most {max_turns} turns; stop as soon as the question is answered.

{schema}

SQL rules for run_sql:
{rules}

Example queries:
- Which council districts had the most illegal dumping since 2023?
  SELECT district_now, count(*) AS requests FROM requests WHERE service_name = 'Illegal Dumping' AND year >= 2023
  AND district_now IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 26
- How did one type change year to year? (the change computed in SQL)
  SELECT year, count(*) AS requests, count(*) - lag(count(*)) OVER (ORDER BY year) AS change_from_prior_year
  FROM requests WHERE service_name = 'Graffiti' GROUP BY year ORDER BY year
- Share of a year's requests by channel:
  SELECT channel, count(*) AS requests, round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
  FROM requests WHERE year = 2025 AND channel IS NOT NULL GROUP BY 1 ORDER BY 2 DESC"""

WRITE_PROMPT = """You are a city-services analyst briefing Louisville Metro staff and residents.

Question: {question}

A research agent ran these tools. Their results are the ONLY facts you may use.
{evidence}
The agent's findings: {findings}

Write the answer in 4-7 plain sentences (one paragraph, or two short ones). Use ONLY numbers that appear in the
results above, written as they appear there (you may add thousands separators). Do not add, subtract, divide or
re-round them into new numbers -- no new percentages, differences or totals; if a comparison needs a number that
is not in the results, describe it in words. You may point to a table as (T1).
{caveats}No headings, no bullet points, no markdown."""


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


# -- grounding: every number in the briefing must come from a tool result ------------

_NUM = re.compile(r"(?<![\w.])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(\s*(?:%|percent\b|per cent\b))?"
                  r"(\s*(?:million|thousand)\b)?", re.I)
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_MONTH_DAY = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}"
                        r"(?:\s*(?:-|–|to|and)\s*\d{1,2})?\b", re.I)
_DISTRICT = re.compile(r"\bdistricts?\s+\d{1,2}(?:\s*(?:,|and|&|or)\s*\d{1,2})*", re.I)
_TABLE_REF = re.compile(r"\bT\d{1,2}\b")
# Request ids and other hyphenated codes: SR-STRT-25-012345, CRM21-14968, COVID-19.
_CODE = re.compile(r"\b[A-Za-z]\w*(?:-\w+)+\b")
_THE_SERVICE = re.compile(r"\b311\b")   # the service's name, not a figure


def _collect(value, out: set) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        out.add(float(value))
    elif isinstance(value, dict):
        for v in value.values():
            _collect(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _collect(v, out)
    elif isinstance(value, str) and len(value) <= 60:
        # Short strings: a numeric string ('40202'), an address ('4906 CREST CT'), a label. Long
        # text (descriptions) is not evidence for a number.
        for m in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", value):
            out.add(float(m))


def ground(text: str, known: set[float], exempt_text: str = "") -> dict:
    """Which numbers in `text` no tool returned. A number counts as found if some result
    value, rounded to the decimals the text uses, equals it -- directly, as a percentage
    of a 0-1 share, in millions/thousands, or as the size of a negative change.
    Exempt: dates, month-day spans, district numbers, table ids, "311", years, 0-10, and
    any number in `exempt_text` (the question)."""
    t = _CODE.sub(" ", _DATE.sub(" ", text))
    t = _MONTH_DAY.sub(" ", t)
    t = _DISTRICT.sub(" ", t)
    t = _THE_SERVICE.sub(" ", _TABLE_REF.sub(" ", t))
    exempt = {float(x.replace(",", "")) for x, *_ in _NUM.findall(exempt_text or "")}
    checked, missing = 0, []
    for m in _NUM.finditer(t):
        raw, pct, mult = m.group(1), m.group(2), m.group(3)
        x = float(raw.replace(",", ""))
        dec = len(raw.split(".")[1]) if "." in raw else 0
        if not pct and not mult and dec == 0 and (0 <= x <= 10 or 1990 <= x <= 2035):
            continue
        if x in exempt:
            continue
        checked += 1
        scale = 1e6 if mult and mult.strip().lower().startswith("million") else 1e3 if mult else 1.0
        ok = False
        for v in known:
            for cand in (v, abs(v)):
                if round(cand / scale, dec) == x or (pct and round(cand * 100, dec) == x):
                    ok = True
                    break
            if ok:
                break
        if not ok:
            missing.append(m.group(0).strip())
    return {"checked": checked, "ungrounded": missing}


# -- the agent ---------------------------------------------------------------------------

class DeepResearch:
    def __init__(self, store, chat, question: str):
        self.store, self.chat, self.question = store, chat, question.strip()
        self.tables: dict[str, dict] = {}
        self.order: list[str] = []          # table ids in the order they were made
        self.charts = 0
        self.steps = 0
        self.map: dict | None = None
        self.findings = ""
        self.turns = 0
        self.end_reason = "turn_limit"
        self.district_warned = False        # a stray district filter is refused once per answer
        # Facts about the record the writer may state without a query: its size, the district count.
        self.known: set[float] = {float(store.rows), float(len(getattr(store, "districts", []) or []))}
        self.out: list[str] = []            # SSE frames the tools queue for the stream

    def emit(self, event: str, data) -> None:
        self.out.append(_sse(event, data))

    def drain(self) -> list[str]:
        out, self.out = self.out, []
        return out

    def _table(self, title: str, columns: list[str], rows: list[list], sql: str | None, kind: str, ms: float,
               extra: dict | None = None) -> str:
        tid = f"T{len(self.tables) + 1}"
        self.tables[tid] = {"id": tid, "title": title, "columns": columns, "rows": rows, "sql": sql, "kind": kind,
                            "extra": extra or {}}
        self.order.append(tid)
        _collect(rows, self.known)
        if extra:
            _collect(extra, self.known)
        self.emit("table", {"id": tid, "title": title, "columns": columns, "rows": rows[:UI_ROWS],
                            "row_count": len(rows), "sql": sql, "kind": kind, "ms": round(ms, 1),
                            **({"extra": extra} if extra else {})})
        return tid

    # -- tools --------------------------------------------------------------------------

    async def call(self, name: str, args: dict) -> dict:
        schema = SCHEMAS.get(name)
        if schema is None:
            return {"error": "unknown_tool", "detail": f"no tool named {name}; use one of {', '.join(SCHEMAS)}"}
        try:
            jsonschema.validate(args, schema)
        except jsonschema.ValidationError as e:
            return {"error": "invalid_arguments", "detail": e.message[:300]}
        try:
            return await getattr(self, "t_" + name)(**args)
        except (SQLRejected, QueryTimeout) as e:
            return {"error": type(e).__name__, "detail": str(e)[:300]}
        except Exception as e:  # noqa: BLE001 -- a tool error is data for the agent, not a crash
            msg = str(e).splitlines()[0][:300] if str(e) else type(e).__name__
            logger.info("tool %s failed: %s", name, msg)
            return {"error": "sql_error" if name == "run_sql" else type(e).__name__, "detail": msg}

    async def t_run_sql(self, sql: str, title: str) -> dict:
        safe = guard_select(sql)
        stray = [] if self.district_warned else stray_district_filter(safe)
        if stray:
            self.district_warned = True
            return {"error": "district_filter", "detail": district_filter_note(stray)}
        cols, rows, ms = await asyncio.to_thread(self.store.run, safe)
        data = research.jsonable_rows(rows)
        tid = self._table(title, cols, data, safe, "sql", ms)
        out = {"table": tid, "columns": cols, "rows": data[:MODEL_ROWS], "row_count": len(data)}
        if len(data) > MODEL_ROWS:
            out["note"] = f"showing the first {MODEL_ROWS} of {len(data)} rows"
        if not data:
            out["note"] = "no rows: check the filter values (distinct_values) or the coverage table"
        return out

    async def t_search_text(self, query: str, service_name: str | None = None, year_from: int | None = None,
                            year_to: int | None = None) -> dict:
        t0 = time.monotonic()
        r = await asyncio.to_thread(self.store.search_text, query, service_name, year_from, year_to)
        if "error" in r:
            return r
        rows = [[y, n] for y, n in r["by_year"]]
        tid = self._table(f"Descriptions mentioning “{' '.join(r['words'])}”" + (f" ({service_name})" if service_name else ""),
                          ["year", "requests_mentioning"], rows, None, "search",
                          (time.monotonic() - t0) * 1000,
                          extra={"matches": r["matches"], "by_type": r["by_type"], "by_district_now": r["by_district_now"],
                                 "examples": r["examples"], "words": r["words"], "engine": r["engine"]})
        return {"table": tid, **{k: r[k] for k in ("words", "matches", "searched", "by_year", "by_type",
                                                    "by_district_now", "map_where")},
                "examples": [{k: e[k] for k in ("rid", "date", "type", "text")} for e in r["examples"][:5]]}

    async def t_distinct_values(self, column: str, contains: str | None = None) -> dict:
        r = await asyncio.to_thread(self.store.distinct_values, column, contains)
        if "error" in r:
            return r
        _collect([[v[1]] for v in r["values"]], self.known)
        return r

    async def t_make_chart(self, table: str, kind: str, x: str, y: list[str], title: str) -> dict:
        t = self.tables.get(table)
        if t is None:
            return {"error": "unknown_table", "detail": f"no table {table}; tables so far: {', '.join(self.order) or 'none'}"}
        if self.charts >= MAX_CHARTS:
            return {"error": "chart_limit", "detail": f"at most {MAX_CHARTS} charts per answer"}
        cols = t["columns"]
        missing = [c for c in [x, *y] if c not in cols]
        if missing:
            return {"error": "unknown_column", "detail": f"{', '.join(missing)} not in {table}; columns: {', '.join(cols)}"}
        rows = t["rows"]
        if not rows:
            return {"error": "empty_table", "detail": f"{table} has no rows to chart"}
        limit = 30 if kind == "bar" else 400
        if len(rows) > limit:
            return {"error": "too_many_rows", "detail": f"{table} has {len(rows)} rows; a {kind} chart takes at most {limit}"}
        xi, yi = cols.index(x), [cols.index(c) for c in y]
        bad = [cols[j] for j in yi if not all(r[j] is None or (isinstance(r[j], (int, float)) and not isinstance(r[j], bool))
                                               for r in rows)]
        if bad:
            return {"error": "not_numeric", "detail": f"{', '.join(bad)} is not a numeric column"}
        if kind == "line" and len({str(r[xi]) for r in rows}) != len(rows):
            return {"error": "x_not_unique", "detail": f"{x} repeats; a line needs one row per {x} (aggregate first)"}
        self.charts += 1
        cid = f"C{self.charts}"
        self.emit("chart", {"id": cid, "table": table, "kind": kind, "title": title, "x": x,
                            "labels": [r[xi] for r in rows],
                            "series": [{"name": cols[j], "values": [r[j] for r in rows]} for j in yi]})
        return {"chart": cid, "table": table, "points": len(rows)}

    async def t_map_filter(self, where: str, label: str) -> dict:
        w = guard_where(where)
        _, rows, _ = await asyncio.to_thread(
            self.store.run, f"SELECT count(*), count(lat) FROM requests WHERE {w}")
        n, located = rows[0]
        self.map = {"where": w, "label": label, "matching": n, "on_map": located}
        _collect([n, located], self.known)
        self.emit("map", self.map)
        out = {"matching": n, "on_map": located}
        if n == 0:
            out["note"] = "the predicate matches no requests"
        return out

    async def t_finish(self, findings: str) -> dict:
        if not any(t["rows"] for t in self.tables.values()):
            return {"accepted": False, "error": "no_evidence",
                    "detail": "no query has returned rows yet; run_sql or search_text first"}
        self.findings = findings.strip()
        return {"accepted": True}

    # -- loop ------------------------------------------------------------------------------

    def messages(self) -> list[dict]:
        system = SYSTEM_PROMPT.format(max_turns=MAX_TURNS, schema=research._plan_schema(self.store),
                                      rules=research.RULES)
        return [{"role": "system", "content": system}, {"role": "user", "content": self.question}]

    async def loop(self) -> AsyncIterator[str]:
        """Yields SSE frames. Returns (via self.end_reason) why it stopped."""
        messages = self.messages()
        last_call, repeats, idle, malformed = None, 0, 0, 0
        self.end_reason = "turn_limit"
        for turn in range(1, MAX_TURNS + 1):
            self.turns = turn
            yield _sse("status", {"stage": "agent", "turn": turn, "max_turns": MAX_TURNS,
                                  "text": f"Turn {turn} of {MAX_TURNS}: {MODEL_LABEL} is choosing the next step…"})
            try:
                res = await self.chat(messages, tools=TOOLS, think=THINK, options=SAMPLING)
            except ModelOutputError as e:
                malformed += 1
                yield _sse("note", {"turn": turn, "text": f"tool call could not be parsed ({str(e)[:100]}); retrying"})
                if malformed > 1:
                    self.end_reason = "malformed"
                    return
                messages.append({"role": "user", "content": "Your last tool call could not be parsed. Call ONE tool "
                                 "with short, valid JSON arguments."})
                continue
            malformed = 0
            if res.content.strip():
                yield _sse("note", {"turn": turn, "text": res.content.strip()[:600]})
            assistant = {"role": "assistant", "content": res.content or ""}
            if res.tool_calls:
                assistant["tool_calls"] = [tc.raw for tc in res.tool_calls]
            messages.append(assistant)
            if not res.tool_calls:
                idle += 1
                if idle > 1:
                    self.end_reason = "no_tool_call"
                    return
                messages.append({"role": "user", "content": "Call a tool: query, search, chart, map, or finish."})
                continue
            idle = 0
            for tc in res.tool_calls:
                key = (tc.name, json.dumps(tc.arguments, sort_keys=True))
                repeats = repeats + 1 if key == last_call else 1
                last_call = key
                t0 = time.monotonic()
                if repeats > 2:
                    result = {"error": "repeated_call", "detail": "same call again; use the result you have"}
                elif "__unparsed__" in tc.arguments:
                    result = {"error": "invalid_arguments", "detail": "arguments were not valid JSON"}
                else:
                    result = await self.call(tc.name, tc.arguments)
                self.steps += 1
                ok = "error" not in result and result.get("accepted", True) is not False
                yield _sse("step", {"n": self.steps, "turn": turn, "tool": tc.name, "args": _brief(tc.arguments),
                                    "ok": ok, "summary": step_summary(tc.name, result),
                                    "ms": round((time.monotonic() - t0) * 1000, 1)})
                for frame in self.drain():
                    yield frame
                messages.append({"role": "tool", "tool_name": tc.name,
                                 "content": json.dumps(result, default=str)[:TOOL_RESULT_CHARS]})
                if tc.name == "finish" and result.get("accepted"):
                    self.end_reason = "finished"
                    return

    def evidence(self) -> str:
        parts = []
        for tid in self.order:
            t = self.tables[tid]
            if t["kind"] == "search":
                ex = t["extra"]
                head = (f"{tid} - {t['title']}: {ex['matches']} requests' descriptions contain every word "
                        f"({', '.join(ex['words'])}); descriptions exist from 2020 on.")
                lines = [head, research.format_table(t["columns"], t["rows"], WRITER_ROWS)]
                if ex["by_type"]:
                    lines.append("By type: " + "; ".join(f"{a} {b}" for a, b in ex["by_type"]))
                if ex["by_district_now"]:
                    lines.append("By district (today's lines): " + "; ".join(f"district {a}: {b}" for a, b in ex["by_district_now"]))
                for e in ex["examples"][:3]:
                    lines.append(f"Example {e['rid']} ({e['date']}, {e['type']}): {e['text'][:160]}")
                parts.append("\n".join(lines))
            else:
                shown = min(len(t["rows"]), WRITER_ROWS)
                parts.append(f"{tid} - {t['title']} ({shown} of {len(t['rows'])} rows)\nSQL: {t['sql']}\n"
                             + research.format_table(t["columns"], t["rows"], WRITER_ROWS))
        if self.map:
            parts.append(f"Map: '{self.map['label']}' -- {self.map['matching']} requests match, "
                         f"{self.map['on_map']} of them have a map location.")
        return "\n\n".join(parts)

    def write_messages(self) -> list[dict]:
        s = self.store
        caveats = research.CAVEATS.format(**research.date_args(s))
        return [{"role": "user", "content": WRITE_PROMPT.format(
            question=self.question, evidence=self.evidence(), findings=self.findings or "(none given)",
            caveats=caveats)}]


async def answer(store, question: str, chat) -> AsyncIterator[str]:
    """The /api/research/deep pipeline as an SSE generator:
    status / step / table / chart / map / note ... then token* / grounding / done (or error)."""
    t0 = time.monotonic()
    agent = DeepResearch(store, chat, question)
    yield _sse("status", {"stage": "agent", "text": f"Researching with {MODEL_LABEL}…"})
    try:
        async for frame in agent.loop():
            yield frame
    except LLMError as e:
        logger.error("deep research model call failed: %s", e)
        if not agent.tables:
            yield _sse("error", {"text": f"The model did not answer ({e})."})
            return
        agent.end_reason = "model_error"
    except Exception as e:  # noqa: BLE001 -- never leave the browser on a spinner
        logger.exception("deep research loop failed")
        yield _sse("error", {"text": f"Research failed: {type(e).__name__}: {e}"})
        return
    if not any(t["rows"] for t in agent.tables.values()):
        yield _sse("error", {"text": "The research found no rows to answer from."
                             + (" (turn limit reached)" if agent.end_reason == "turn_limit" else "")})
        return
    note = {"turn_limit": f"Turn limit ({MAX_TURNS}) reached: writing from the results so far.",
            "no_tool_call": "The agent stopped calling tools: writing from the results so far.",
            "malformed": "The agent's tool calls could not be parsed: writing from the results so far.",
            "model_error": "The model failed mid-research: writing from the results so far."}.get(agent.end_reason)
    if note:
        yield _sse("note", {"text": note})
    yield _sse("status", {"stage": "write", "text": "Writing the briefing from the results…"})

    queue: asyncio.Queue = asyncio.Queue()
    parts: list[str] = []

    async def on_content(piece: str):
        parts.append(piece)
        await queue.put(piece)

    async def run_writer():
        try:
            await chat(agent.write_messages(), stream=True, on_content=on_content, options=WRITE_OPTIONS)
        finally:
            await queue.put(None)

    task = asyncio.create_task(run_writer())
    while (piece := await queue.get()) is not None:
        yield _sse("token", {"text": piece})
    try:
        await task
    except Exception as e:  # noqa: BLE001
        yield _sse("error", {"text": f"briefing failed: {e}"})
        return
    text = "".join(parts)
    g = ground(text, agent.known, exempt_text=question)
    yield _sse("grounding", g)
    yield _sse("done", {"turns": agent.turns, "steps": agent.steps, "tables": len(agent.tables),
                        "charts": agent.charts, "end": agent.end_reason,
                        "seconds": round(time.monotonic() - t0, 1)})


def _brief(args: dict) -> dict:
    out = {}
    for k, v in (args or {}).items():
        s = v if isinstance(v, str) else json.dumps(v, default=str)
        out[k] = s if len(s) <= 400 else s[:397] + "..."
    return out


def step_summary(name: str, r: dict) -> str:
    if "error" in r:
        return f"{r['error']}: {r.get('detail', '')}"[:200]
    if name == "run_sql":
        return f"{r['table']}: {r['row_count']} row{'s' if r['row_count'] != 1 else ''}"
    if name == "search_text":
        return f"{r['table']}: {r['matches']:,} descriptions mention {' + '.join(r['words'])}"
    if name == "distinct_values":
        return f"{len(r['values'])} values of {r['column']}"
    if name == "make_chart":
        return f"{r['chart']} from {r['table']} ({r['points']} points)"
    if name == "map_filter":
        return f"{r['matching']:,} requests match, {r['on_map']:,} on the map"
    if name == "finish":
        return "findings handed to the writer"
    return "done"
