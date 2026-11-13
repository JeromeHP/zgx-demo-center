# Louisville 311 Service Desk

Louisville Metro's own 311 service requests — **2025 and 2026, about 350,000 requests, 55
request types**, from the city's open-data FeatureServer — worked by local AI agents on an offline
street map. Demo Center port **8099**. Four tabs:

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
- **Research** — plain-English questions become checked SQL over the record, with the map filtered
  to the answer (Phase 1, below).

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
  countdowns, send partner packets, write notes, hold, next day. Every cycle is a real model run.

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

## The data

`config/sources.yaml` lists every Louisville 311 layer from 2010 to 2026 (18 layers, about
2.4M rows, five schema eras). 2025 (the replay year) and 2026 (the live backlog) are enabled;
Phase 3 adds the older eras.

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
| Dockerfile, compose, `start.sh`, `.gitignore`, `.dockerignore` | same | port 8099, `config/` in the image, `tzdata` |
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
backend/research.py          research prompts and result formatting
backend/llm.py               host Ollama client (num_batch 256, no num_ctx)
backend/catalog.py           request types -> map groups
backend/pii_mask.py          phone/email masking
backend/build/               fetch.py, eras.py, build_dataset.py (run at install, in the image)
frontend/index.html + js/    app, map, timeline, research, state, sse, util (no build step)
scripts/fetch_data.sh        install-time data: assets | requests | basemap
```

## Install and run

From the Demo Center: **Install**, then **Load Demo**. By hand:

```bash
docker compose build
bash scripts/fetch_data.sh          # assets, 311 requests, basemap (~1 min; needs internet)
./start.sh -d                       # http://<host>:8099
```

Re-running `fetch_data.sh requests` after the city's weekly republish picks up status changes.

## Tests

```bash
python -m pytest tests/test_metro311_demo.py tests/test_metro311_build.py -q   # anywhere
docker run --rm -v "$PWD/..:/demos" louisville-311-demo:latest sh -c \
  "pip install -q pytest && cd /demos && python -m pytest tests/test_metro311_backend.py tests/test_metro311_build.py -q"
```

The backend tests need DuckDB and skip without it; the image has it.

## Credits

Data: Louisville Metro Government / LOJIC, "Louisville Metro KY - Metro 311 Service Requests",
under Louisville Metro's open-data terms of use
(https://louisville-metro-opendata-lojic.hub.arcgis.com/pages/terms-of-use-and-license).
Basemap © OpenStreetMap contributors (ODbL), via Protomaps. Libraries: see
`frontend/vendor/LICENSES.md`.
