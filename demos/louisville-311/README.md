# Louisville 311 Service Desk

Louisville Metro's own 311 service requests — **every year from 2010 to 2026, 2.4 million requests**
from the city's open-data FeatureServer — worked by local AI agents on an offline street map. The
agents work 2025 (the replay year) and 2026 (the live backlog), 55 request types; Research covers all
seventeen years. Demo Center port **8100**. Five tabs:

- **Dispatch — the triage agent.** Replay a real day: requests arrive in the city's own order (on a
  simulated clock; the source has dates only). The agent classifies each one from its description,
  **blind** to the type the city filed (then scored against it, as agreement, not accuracy), sets a
  priority above the playbook's hazard-phrase floor, checks nearby open requests for duplicates and
  routes it by the playbook. A person reviews what changes who does the work, every P1 and every
  sensitive case; hands-free mode gives each a countdown and a fail-safe decision.
- **Plan — a planner agent per crew program.** Every request type has a playbook (owner, mode, SLA,
  on-site time, hazard phrases). OR-Tools drafts tomorrow's routes for the program's SIMULATED
  crews; the agent handles the exceptions — hotspot sweeps, P1s (overtime, locks, escalation),
  deferrals with reasons — and briefs each crew. Inspections book follow-ups, large-item pickups
  fill appointment slots, partner work becomes packets. A gate refuses an incomplete plan; the plan
  is shown against first-come-first-served on the same crews; a supervisor approves, overrides or
  sends it back. What-if re-solves with more crews or longer shifts in seconds.
- **Playbooks** — every type's rules and its real history, editable by a supervisor (saved to the
  untracked `runtime/`; every run pins the version it used).
- **Insights — for the director.** Three questions answered by SQL, no model in the numbers, every
  figure shown with its query: **how old is the open backlog** (the live backlog Dispatch works, by age;
  older requests still open in the records counted apart, with the types that go stale), **where are
  requests rising** (H3 cells, the last 13 weeks against the same weeks a year earlier, shown only if
  they rise beyond chance after correcting for the ~300 areas compared, with the call-center vs
  no-channel split — a rise with no channel recorded can be an inspection sweep), and **which districts
  wait longer for the same kinds of requests** (each closed request ranked against the same type and
  year citywide; a district is called slower or faster only if it is 2+ points off and the interval
  excludes zero). The briefing is labelled AI-written and told to describe, not diagnose. The local model writes a director's briefing from these figures; its
  numbers are checked against them.
- **Research** — plain-English questions over 2010–2026, two ways (below). **Quick**: one checked
  SQL query, the map filtered to the answer, a briefing from the result. **Deep**: an agent works the
  question with tools — SQL, a full-text index over residents' descriptions, value look-ups, charts,
  the map — for up to 8 turns, then a briefing whose every number is checked against what the tools
  returned. The prompt knows what each year's record system kept and the briefing says so: "how many
  2015 requests are still open?" gets 0 and an explanation, not 2,800.

The citizen side:

- **Citizen notes.** The 311 data's `status_notes` column is empty on every row; residents are told
  nothing. Every request now gets a note written from the plan's facts — the day a crew or
  inspector is planned, the booked appointment, the partner it went to, or, honestly, that it is
  past its target and why it was not on the next day's routes. The model can rewrite a note warmer
  or in **Spanish**; the rewrite is shown only if it keeps every date and agency verbatim, adds no
  number and never says the problem is fixed (the plan says when work is planned, not done).
  Otherwise the template stands and the UI says which check failed. Notes never quote the
  resident's own words.
- **Report an issue.** A booth visitor types a complaint and an address (matched against the
  city's own geocoded addresses, offline) or clicks the map. It jumps the model queue, is triaged
  like any request, is checked against the real open requests nearby — "already reported:
  SR-LID-26-159436" — and gets its note.
- **Booth loop.** Hands-free, unattended: replay a curated day, plan every program, approve on
  countdowns, send partner packets, write notes, hold, next day. A live cycle is a real model run, and
  each one is recorded. In **Auto** (the default) the booth plays a recording of a real earlier cycle
  only when the model does not answer a one-token probe, bannered over the map with the date, the
  hardware and the model it was recorded with, and goes back to live as soon as the model answers.
  **Live** and **Recorded** force either. Nothing in a recording can be changed (the API refuses).
  Three recordings, one per curated day, ship in `config/recordings/`.

The city publishes no crew, shift or work-order data: crews and depots are simulated and say so
everywhere. Everything else is the city's record. Measured numbers are in `PROGRESS.md`.

## How a question is answered

```
question ──► qwen3.6:35b ──► {title, sql, map_where} ──► sqlguard ──► DuckDB ──► result table
                 ▲                                           │                         │
                 └──────── one repair round on rejection ────┘                         ▼
                                                   qwen3.6:35b ◄── question + SQL + ≤50 result rows
                                                        │
                                                        ▼
                                                streamed briefing
```

**Deep mode** (`backend/deep.py`) gives the model tools instead of one shot:

| Tool | What it does | Its fence |
|---|---|---|
| `run_sql` | one SELECT over `requests` / `coverage`; returns a table id (T1, T2…) and ≤ 30 rows | `sqlguard.guard_select`, the sealed store, 8 s timeout |
| `search_text` | BM25 full-text search of descriptions (English stemmer, every word must match): count, by year / type / district, the best examples | the index's table and functions are not model-queryable |
| `distinct_values` | a column's values with counts and years — exact type names, old codes | an allowlist of columns, bound parameters |
| `make_chart` | a bar or line chart **of a table the agent already has** | it cannot add a number |
| `map_filter` | lights up the requests the question is about | `sqlguard.guard_where`, as the map endpoint |
| `finish` | hands its findings to the writer | refused until a query has returned rows |

Up to 8 model calls, the planner's guardrails (schema-checked arguments with errors returned as data,
repeated calls refused, one nudge, one retry for an unparseable call). Then a separate, streamed call
writes the briefing from the tool results alone, and `deep.ground()` checks every number in it
against those results — directly, as a percentage of a share, in millions, or as the size of a
change. A number no tool returned is underlined as unverified, not hidden. The text index is built
at startup before the store is sealed (2.4 s for 737k descriptions; the `fts` extension is installed
into the image at build time, so nothing downloads at runtime).

The same two fences as the wildfire demo stand between model-written SQL and the data:
`backend/sqlguard.py` (one `SELECT` over allowed tables, no file/settings/table functions, no
placeholders, `LIMIT ≤ 500`, map filters must be bare predicates) and the database itself
(`store.py` loads the Parquet into memory, then turns external access off and locks the
configuration).

The plan prompt (`backend/research.py`) carries the traps this data sets for a plain reading,
so the SQL avoids them and the briefing states them:

| Trap | What the prompt says |
|---|---|
| NSR "info calls" (45k in 2025) are questions, logged and never closed | exclude `info_only` from backlogs and close times |
| `agency_responsible` is blank on 89% of rows | NULL means "not recorded", not "no agency" |
| The source has no time of day | dates only; nothing about hours |
| OPEN/CLOSED is true as of the city's last republish, not the end of the year | status "as of" that date; an open request's age is `date_diff` to it |
| A third of rows have no usable location | they drop out of district/ZIP breakdowns and off the map |
| `ILIKE '%rat%'` matches "separate" | word-boundary `regexp_matches` |
| Five record systems, 2010–2026 | a `coverage` table per year; the rules below |
| No close dates before 2022 (except part of Jun–Dec 2019) | close times and backlogs only `year >= 2022` |
| 2010–2021 layers are frozen 2022 exports | their "OPEN" is stored as NULL (not known); `status_raw` keeps it |
| 2010–2019 types are ~300 old codes | `service_name` is today's type (crosswalked); `service_name_raw` the code |
| Hand-off types close the day they reach the department | a median of 0 days means "handed off", and the briefing says so |
| District lines were redrawn for 2023 | `district_now` (today's lines, from the location) across years |
| Resident text starts in 2020; a time of day exists only before mid 2019 | stated in the schema and the briefing |

## The data

`config/sources.yaml` lists every Louisville 311 layer from 2010 to 2026: 18 layers, 2,408,646 rows,
five record systems. All are built. Only 2025 (the replay year) and 2026 (the live backlog) carry
`agents: true`; every agent query goes through the store's `agent_requests` view, so the history
can never leak into a replay or a backlog.

| Era | Years | What it kept, and what the build does |
|---|---|---|
| A | 2010–2016 | ~100 short type CODES a year; time of day (wall clock stored as UTC, read as such); no close dates; a catalogue line instead of a description (dropped) |
| B | 2017 – Jun 14 2019 | the same codes, true UTC times, status codes (WOCOM, CASE…); no close dates |
| C | Jun 18 – Dec 18 2019 | today's types (in `service_subtype`); close dates for what had closed; no descriptions; a third located — the rest geocoded |
| D | 2020–2021 | today's types plus a "CRM" catch-all; descriptions; no coordinates and no close dates — geocoded from the address; staff-name fields never read |
| E | 2022–2026 | today's schema |

- **Types.** `config/service_crosswalk.csv` maps the 299 old names onto today's types (84.5% of
  legacy rows; the rest — CRM, snow removal, internal referrals — have no type today and keep
  their code). Drafted once by `scripts/draft_crosswalk.py` with the local model from each code's
  catalogue line, departments and samples; then every row checked by hand (56 changed; the `note`
  says why). A new old name with 50+ rows fails the build.
- **Geocoding.** An address the city located in any year locates the same address in a year that
  has none: exact (`address_match`), else the nearest house number on the street within 100
  (`street_match`). Era D: 99.6% of rows with an address. Held out on 2025: 91.6% of its addresses
  are found from the other years, median error 0 m, 99.7% within 100 m. Offline; never the agents' layers.
- **`district_now`.** Today's district from the location, by majority vote of the 2025–26 records'
  districts per H3 cell; 95.6% agreement on held-out 2025 rows. The map's district filter uses it.

`backend/build/fetch.py` pages each layer from ArcGIS (1000 rows a query): every ObjectId in one
call, cut into 1000-id range queries, each of which must come back complete. 2025 fetches in
~12 s. `backend/build/build_dataset.py` then maps the era's schema onto one `requests` table,
adds H3 cells (res 7–10), and writes `data/requests.parquet` (~4 s).

Three things the raw data needs, done once at build:

- **Placeholder coordinates removed.** The source puts every request it has no location for on
  one point (38.2834688, −85.7406571): 53,951 rows in 2025, every info call and 7.7k requests
  logged without an address. Drawn as-is that is the biggest "hotspot" in Louisville, and it is
  fake. Any point shared by ≥ 500 rows that nearly all lack an address is treated as a
  placeholder: those rows keep their record but lose their coordinates, and the map reports
  them ("+ 54,432 matching with no map location") instead of drawing them.
- **Contact details masked.** Phone numbers and email addresses in the free text become
  `[phone]` / `[email]` (1,546 values in 1,225 descriptions in 2025). Names are not guessed at.
- **Dates fixed to Louisville's calendar.** The source stores local midnight as epoch ms
  (04:00Z under EDT, 05:00Z under EST); the build converts through `America/New_York`.

Known upstream quirks: one `service_request_id` appears twice in 2025 (182,488 distinct ids);
`council_district` has `0`, `10, 4` and NULL values (parsed to 1–26 or NULL).

## What came from Wildfire

This demo was built on `wildfire-atlas/` rather than from scratch:

| Wildfire | Here | Change |
|---|---|---|
| `frontend/vendor/` (MapLibre, deck.gl, pmtiles, basemaps, h3-js) | same, unchanged | — |
| Dockerfile, compose, `start.sh`, `.gitignore`, `.dockerignore` | same | port 8100, `config/` in the image, `tzdata` |
| `fetch_data.sh` helpers (pinned go-pmtiles, glyphs, in-image build as the operator's uid) | same | a Louisville z15 extract (34 MB) instead of the US z11 one (907 MB) |
| `atlas.py` (in-memory load + seal, cursor timeout, bins/points) | `store.py` | city-scale H3 levels, point budget, unmapped count |
| `sqlguard.py` | `sqlguard.py` | an allowed-tables set |
| `analyst.py` + `main.answer()` | `research.py` + `main.answer()` | 311 schema, traps and caveats |
| `main.ollama_chat` / `chat_with_retry` | `llm.py` | plain `qwen3.6:35b` tag, `keep_alive` |
| `sources/` seam | `sources/` | the 2026 weekly feed will be its first real source |
| `test_wildfire_{backend,demo}.py` | `test_metro311_{backend,demo,build}.py` | same assertions, plus build tests |

Not taken: `Modelfile.fire` / `fire-analyst`. This demo uses the plain `qwen3.6:35b` tag with
no `num_ctx`, so it shares the one resident copy with PII and Grant Machine.

## Layout

```
config/sources.yaml          every 311 layer, its era, and whether it is built
backend/main.py              FastAPI: map, timeline, request detail, research SSE, health, metrics
backend/store.py             DuckDB store and map queries
backend/sqlguard.py          the SQL fence
backend/research.py          research prompts (schema, shared SQL rules and caveats) and result formatting
backend/deep.py              research deep mode: tool loop, writer, number grounding
backend/insights.py          leadership insights: backlog aging, where requests are rising, type-adjusted district response
backend/llm.py               host Ollama client (no num_ctx; num_batch only if OLLAMA_NUM_BATCH is set)
backend/catalog.py           request types -> map groups
backend/pii_mask.py          phone/email masking
backend/build/               fetch.py, eras.py (adapters A-E), address.py, build_dataset.py (at install, in the image)
config/service_crosswalk.csv old type names -> today's types (checked; the build enforces it)
scripts/draft_crosswalk.py   drafted the crosswalk once with the local model (never run at install)
frontend/index.html + js/    app, map, timeline, research, insights, chart, state, sse, util (no build step)
scripts/fetch_data.sh        install-time data: assets | requests | basemap
scripts/bench.py             one comparable report per machine (research, triage, planning, insights)
scripts/amd_check.sh         build + install + tests + bench on a new box (the AMD run)
backend/agent/recording.py   booth cycles recorded and played back (the model-unreachable fallback)
config/recordings/           shipped booth recordings, one per curated day
reports/                     bench reports: the GB10 baseline, and each new box's
```

## Install and run

From the Demo Center: **Install**, then **Load Demo**. By hand:

```bash
docker compose build
bash scripts/fetch_data.sh          # assets, 311 requests 2010-2026, basemap (~5 min; needs internet)
./start.sh -d                       # http://<host>:8100
```

Re-running `fetch_data.sh requests` after the city's weekly republish picks up status changes.

## Running on AMD

The demo has no GPU code: the model is host Ollama over HTTP, so the AMD path is the same code on
x86_64. Every pinned wheel exists for x86_64 (checked with `pip download --platform`), and the image
fetches DuckDB's `fts` extension for its own platform at build time. What is unknown is speed. On the
AMD machine, after `git pull`:

```bash
bash demos/louisville-311/scripts/amd_check.sh     # --dry-run prints the steps
```

It prints the box (arch, ROCm, Ollama), pulls `qwen3.6:35b` if missing (guarded), builds the image,
installs the data if absent, starts the demo, runs the test suite in the image, and runs
`scripts/bench.py`. Send back `reports/amd_check_<stamp>.log` and `reports/metro311_bench_amd-rocm_<date>.json`;
compare with `reports/metro311_bench_nvidia-cuda_*.json`.

If booth cycles run long on the slower model, these knobs (compose `environment:`) change the booth
without a code change:

| Knob | Default | What it does |
|---|---|---|
| `BOOTH_SAMPLE` | 60 | requests replayed per cycle (fewer = shorter triage) |
| `BOOTH_TRIAGE_TIMEOUT_S` | 900 | a cycle's triage is abandoned after this |
| `BOOTH_PLAN_TIMEOUT_S` | 900 | ...and its planning |
| `BOOTH_HOLD_S` | 25 | the finished day stays on screen this long |
| `DEEP_MAX_TURNS` | 8 | deep research's turn budget |
| `AGENT_LLM_DEADLINE_S` | 180 | wall-clock bound per agent model call |

## Tests

```bash
python -m pytest tests/test_metro311_demo.py tests/test_metro311_build.py -q   # anywhere
docker run --rm -v "$PWD/..:/demos" louisville-311-demo:latest sh -c \
  "pip install -q pytest && cd /demos && python -m pytest tests/test_metro311_*.py -q"
```

The backend tests need DuckDB and skip without it; the image has it.

## Credits

Data: Louisville Metro Government / LOJIC, "Louisville Metro KY - Metro 311 Service Requests",
under Louisville Metro's open-data terms of use
(https://louisville-metro-opendata-lojic.hub.arcgis.com/pages/terms-of-use-and-license).
Basemap © OpenStreetMap contributors (ODbL), via Protomaps. Libraries: see
`frontend/vendor/LICENSES.md`.
