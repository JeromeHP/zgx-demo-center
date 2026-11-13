# Progress Log

Plans agreed in the planning sessions of 2026-11-13. Order chosen with the user: **port Wildfire
first, then triage**; then, after Phase 1 feedback ("we are still missing the agentic pieces that
allow for triaging, scheduling and planning around addressing issues of each type"), the agentic
layer became Phase 2, ahead of the older eras.

| Phase | Scope | Status |
|---|---|---|
| 0 | Preflight | done |
| 1 | Wildfire port: 2025 data, map, research chatbot (quick mode), registration | done |
| 2A | Agent foundations: 2026 backlog, per-type playbooks, simulated crews, model lane, agent LLM client, solver | done |
| 2B | Triage agent + day replay + review queue + agreement scoring | **done** |
| 2C | Program planner agents + scheduling (route/inspection/appointment/sweep/transfer) + approval + what-if | next |
| 2D | Citizen status notes, visitor "report an issue", hands-free booth loop | |
| 3 | Older eras 2010–2024: adapters A–D, crosswalk, Era D geocoding, districts, FTS | |
| 4 | Research deep mode (agent loop, text search, charts) + leadership insights | |
| 5 | Hardening: recorded booth replay, AMD ROCm run | |

## Phase 0 — Preflight (2026-11-13)

| Check | Result | Status |
|---|---|---|
| Layer inventory | 18 per-year layers, 2010–2026, ~2.4M rows, 5 schema eras (`config/sources.yaml`) | Pass |
| Page size | `maxRecordCount` 1000 (asking for 2000 returns 1000 + `exceededTransferLimit`); ~0.65 s a page | Pass — fetch is id-range chunks of 1000, 4 workers |
| Timestamps | Era E and Era D store **local midnight only** (04:00Z / 05:00Z in 2025; 23:00Z offsets in 2020). No time of day anywhere | Pass — dates are DATEs; replay times within a day must be labelled simulated (Phase 2) |
| Coordinates | 53,951 of 182,489 (2025) on ONE placeholder point; 481 at 0,0; none outside the county | Pass — build detects and strips placeholders |
| `SR-XXXX-` id prefix | Encodes the **request type** (`SR-PARK` = Maintenance + Parks Maintenance), not the department | Noted — not a routing ground truth |
| Ollama context | `qwen3.6:35b` resident at 262,144 tokens (`ollama ps`); research prompt ~1.9k tokens | Pass — no `num_ctx` sent |
| DuckDB `fts` on aarch64 | `INSTALL fts` + `LOAD fts` OK on duckdb 1.2.2 in the image (downloads, so Phase 3 does it in the Dockerfile) | Pass |
| OR-Tools on aarch64 | `ortools-9.15.6755-cp312-...manylinux_2_28_aarch64.whl` | Pass (Phase 4) |
| Port 8099 | free in every hand-maintained copy; nothing listening | Pass |
| Triage call timing | not measured yet | Deferred to Phase 2, where it is used |

## Phase 1 — Wildfire port (2026-11-13)

Built on `wildfire-atlas/` (README, "What came from Wildfire"):

- **Copied unchanged:** `frontend/vendor/`. **Copied and re-pointed:** Dockerfile, compose,
  `start.sh`, ignores, `fetch_data.sh` helpers.
- **Ported:** `atlas.py` → `store.py`, `sqlguard.py`, `analyst.py` + `main.answer()` →
  `research.py` + `main.answer()`, `ollama_chat` → `llm.py`, `sources/`, and both test files.
- **New:** `backend/build/` (ArcGIS pager, era E adapter, build with placeholder detection and
  masking), `catalog.py`, `pii_mask.py`, and the frontend split into ES modules.
- **Registered** everywhere the Wildfire commit `e2a167b` touched: install_plans, install.py,
  the launcher (card, install row, every port/health/path/memory/load-time map, the modal,
  `DEMO_KEY_BY_ID`), sync_ui, sync_metrics, the UI audit, RUNBOOK, demos/README,
  HARDWARE_PROFILES, iframe-test, lockdown-tailnet's count. Also added to `OLLAMA_DEMOS`
  (same model as PII and Grant, which are in it).
- **Separate fix:** Wildfire's install step now pulls `qwen3.6:35b` guarded, like PII's
  (`ollama list | grep -q … || ollama pull`).

Decisions made while building:

- **Map points are coloured by status, not by request group.** The dataviz rule caps a scatter
  at three categorical hues for colour-blind separation; 7 groups would fail it. Open/closed
  (`#d95926` / `#3987e5`) validated all-pairs on a dark surface (protan ΔE 26.8). Groups are a
  filter instead. Hexes use a one-hue blue ramp, not Wildfire's multi-hue ember ramp.
- **Point budget.** From zoom 11, a view with ≤ 8,000 matching requests is drawn as points, so a
  research answer ("open illegal dumping") shows every request, not hexes.
- **Status "as of".** OPEN/CLOSED is true as of the city's last republish (2026-11-11 for the
  2025 layer), read from the FeatureServer `editingInfo` into MANIFEST.json. The prompt gives
  the model that date for ages; briefings state it. Found when "how old is the backlog?" made
  the model average `days_to_close` over open requests (always NULL).
- **"Answer every part" rule.** "10 most common types, and how many are still open?" was first
  ranked by the open count. A general rule (each measure its own column, rank by the first one
  asked) fixed it without copying the question into the few-shots. The starter chips are
  deliberately not the few-shot examples.

**Verification:**
```
$ bash scripts/fetch_data.sh requests
metro_311_2025: 182,489 rows in 11.8s
requests.parquet: 182,489 rows (128,057 geolocated, 53,951 on placeholder points) in 4.0s
$ bash scripts/fetch_data.sh basemap
basemap.pmtiles: 32 MB          (z15, 5,558 tiles, 8 s)

$ python -m pytest tests -q                                  # host zgx env
466 passed, 22 skipped
$ docker run ... pytest tests/test_metro311_backend.py tests/test_metro311_build.py tests/test_wildfire_backend.py
107 passed                                                   # incl. wildfire's, same session: no module collisions
$ bash scripts/audit_ui_standard.sh                          # PASS (6/6)
$ python3 scripts/sync_ui.py --check && python3 scripts/sync_metrics.py --check   # all current

$ curl -s :8099/api/health
{"service": "louisville-311", "status": "healthy", "requests_loaded": 182489, ...}
  county view: res-7/8 bins, 128,057 in view, 54,432 unmapped, DuckDB 4 ms
  downtown z15: 2,891 points, 6 ms · Graffiti at z11.5: points (point budget)
  /api/map?where=1=1;DROP TABLE requests  -> 400 "exactly one statement is allowed"
```

Live research questions (qwen3.6:35b, warm unless noted):

| Question | Time | Result |
|---|---|---|
| Which ZIP codes report the most high weeds and grass? | 12.4 s (cold: model load) | 40211 (582), 40212 (477), 40210 (437) … |
| Which council districts have the most open street and sidewalk requests? | 2.6 s | D4 179, D6 165, D8 135 |
| What are the 10 most common request types, and how many are still open? | 3.7 s | total + still_open columns (after the rule above) |
| Median days to close a graffiti report, by council district | 3.8 s | 25 districts, 0–31 days |
| Show recent requests that mention flooding | 4.7 s | word-boundary regex; also matches "flood light" (a real ambiguity) |
| Which weekdays get the most large-item pickup appointments? | 2.5 s | Monday 4,603 … Saturday 2,515 |
| Which request types had the biggest open backlog at the end of the year, and how old is it? | 3.9 s | `date_diff` ages (after the "as of" change) |

Browser, headless Chromium driven over CDP: question typed into the page → result table,
streamed briefing, map filter chip, 506 open illegal-dumping points redrawn, timeline
re-filtered, **no JS errors**. Throughput ~96 tok/s; the shared model stayed resident at its
262k context (no reload).

**Acceptance:** Install steps run (each `fetch_data.sh` step run by hand; the full web install
from the launcher was not exercised because :8085/:8086 were not running on this box during the
session). Health is `healthy` on :8099; the 2025 row count equals `returnCountOnly`; bins switch
to points; a research question streams `result → token → done` and filters the map;
`/api/metrics` counts tokens; every suite check passes.

### Open items going into Phase 2

- Exercise **Install** and **Load Demo** from the launcher once `run_demos.sh` is up.
- Measure a single triage call vs. a batch of 6 (Phase 0's deferred item) before fixing the
  replay pacing.
- Replay arrival order within a day: the source has no times, so order by ObjectId and label
  any within-day clock as simulated.

## Phase 2A — Agent foundations (2026-11-13)

**Data.**
- 2026 is enabled (`metro_311_2026`, the weekly drop). The store holds 349,492 requests, 2025-01-01..2026-11-08.
- Status is "as of" per layer: both layers were republished 2026-11-11.
- The live backlog is 33,253 open work requests: 13,551 still open from 2025 and 19,702 from 2026.
- Build fixes:
  - 2,796 descriptions that were the literal string "undefined" (a JS null from the city's form) are now NULL.
  - Masking extended to licence plates after a plate word (2,769) and stated names ("resident's name is …", 267).

**Playbooks** (`config/playbooks.yaml`, `backend/playbooks.py`).
- All 55 types have a playbook. Each carries a definition taken from real descriptions, so triage classifies the way the city files.
- Each playbook also sets the program, mode, owners (from the recorded agency where there is one), close semantics, default priority, SLA by priority, on-site minutes, follow-up days and cue phrases.
- Modes: 14 route, 19 inspection, 1 appointment, 3 sweep, 10 transfer, 1 outreach, 7 info.
- Supervisor edits are whitelisted, validated (SLA can't shrink from P1 to P4; cues are phrases, never regex), versioned, and written atomically to `runtime/playbook_overrides.json`, with an audit line in `runtime/audit.jsonl`.
- Runs pin a version.
- **The key finding behind `close`:** the data dictionary says `closed_date` applies to the SR, not its work order. Hand-off types close the same day (Streets 98.7%), so their fix time is not in the data. The Playbooks tab says so instead of showing "0 days".

**Crews** (`config/crews.yaml`, `backend/crews.py`).
- 9 programs, 33 crews and 4 depots, all `simulated: true` and named "SIM …" everywhere.
- What-if builds an adjusted copy and never writes the file.

**Model.**
- `backend/llm.py` ports PII's `OllamaChat` (tools, schema `format`, thinking, tool-call parsing, deadline, retries only before streaming).
- `backend/lane.py` is one priority queue in front of the one model: research 0, a clicked plan 1, triage 2, background 3. FIFO within a level; a cancel releases the slot.
- **num_batch, measured:** alternating `num_batch` 256 and the default reloaded the shared 22 GB model on every switch (9–10 s). A 1,889-token prompt at the default batch ran clean on Ollama 0.34.0. So `num_batch` is no longer sent (opt-in `OLLAMA_NUM_BATCH`) and the demo shares one resident runner with PII and Grant (KNOWN-ISSUES updated).
- **Triage timing** (Phase 0's deferred item): a batch of 6 structured requests takes 6.9 s, i.e. 1.1 s each. One request alone takes 1.6 s.

**Scheduling** (`backend/dispatch/`).
- Travel model: haversine × 1.35 at 22/35 mph, plus 4 min to park.
- OR-Tools routing: per-crew depots, a shift-minutes dimension, priority/overdue drop penalties, locks and overtime.
- Greedy insertion + 2-opt as the fallback.
- FIFO baseline.
- Radius hotspot clustering for sweeps.
- Zone-day appointment slots.
- On 200 real open code-enforcement stops with 6 crews:

  | Solver | Wall | Jobs | Travel |
  |---|---|---|---|
  | OR-Tools (deterministic, repeatable) | 1.9 s | 78 | 296 min |
  | Greedy | 0.05 s | 75 | 423 min |
  | FIFO | 0.01 s | 68 | 633 min |

- 1,044 open illegal-dumping reports form 136 hotspots of 3 or more (the largest has 28).

**Agent plumbing.**
- `agent/world.py` is the leak-proof view: agent columns are separate from the truth columns only the scorer reads.
- `agent/rules.py` sets the priority floor from cue phrases.
- `agent/dedupe.py` is an H3 neighbour index that is type-agnostic for blind items.
- `agent/events.py` is PII's EventLog.

**UI.** A tab strip and a **Playbooks** tab: all 55 types with mode, owner, default priority, SLA, on-site time, real history (median/80th percentile for resolution types; "hand-off · 99% same day" for the rest) and open count, plus an edit drawer and the recent-edits list.

**Infrastructure.**
- `./runtime:/app/runtime` is the one read-write mount (untracked, created by `start.sh`, owned by the operator through `user:`).
- `./config` is mounted read-only.
- Added `ortools==9.15.6755` and `jsonschema`.

**Research re-checked over 2025–2026.** All answers are correct.
- "Monthly 2026 vs 2025" first summed both years per month. A rule (one column per year via FILTER, latest year incomplete) fixed it, and the briefing now notes that November 2026 is partial.

**Verification:**
```
host:  python -m pytest tests -q            -> 484 passed, 23 skipped
image: pytest tests/test_metro311_*.py tests/test_wildfire_backend.py   -> 152 passed
       (new: test_metro311_playbooks, _solver, _lane; wildfire's in the same session)
UI audit PASS; sync_ui/sync_metrics --check current
Playbooks tab in headless Chromium: 55 rows, drawer edit, no JS errors
```

## Phase 2B — Triage agent, replay, review, score (2026-11-13)

**How a replayed day runs** (`agent/sessions.py`):
1. The day's requests are taken in the city's own order, optionally as an evenly spaced sample.
2. The work open when the day began is loaded (14,970 cases on 2025-08-12) and rules-scored, along with a SIMULATED queue of the last 3 days of hand-offs, for duplicate checks and for 2C.
3. Requests stream onto a SIMULATED clock (dates only in the source).
4. Info calls and requests with no usable description are triaged by the rules on the spot. The rest go to the model in batches of 6, **blind** to the filed type.
5. Review items wait in a queue while the stream carries on. **Hands-free** gives each one a 12 s countdown, then applies the fail-safe: keep the filed type, keep P1, never merge, and outreach always waits for a person.

**The triage agent** (`agent/triage.py`).
- One structured call per 6 requests; thinking off; every list capped.
- **What the model sees:** the city's own type catalogue with definitions, the P1–P4 rubric, and per request the description, address, district, hazard-cue floor and up to 3 nearby open requests.
- **What it never sees:** request ids (the SR prefix encodes the type), the filed type of a blind request, close dates, agency, status, or anything after the day. `test_metro311_sessions` plants each of these and checks every prompt.
- **Gates.** A request is reviewed when the re-type **changes who does the work**. Trash vs Solid Waste Violation is the same inspector, so that is only noted; Streets vs KYTC goes to review. A request is also reviewed when:
  - it is P1;
  - confidence is low;
  - it is a sensitive type;
  - it is a possible duplicate the rules could not settle;
  - the agent asks for review;
  - the agent goes below a P1 hazard floor (a P2 floor just raises it quietly).

**Measured (live, qwen3.6:35b):**

| Replay | Time | Model s/request | Type agrees with city (blind) | Top-2 | Review |
|---|---|---|---|---|---|
| 2025-08-12, 60 sample | 52 s | 1.24 | 66.7% (n=39) | 76.9% | 13 after tuning (19 before) |
| 2025-03-11, 120 sample | 85 s | 1.27 | 62.3% (n=61) | 77.0% | 25 of 120 (79 work requests) |
| 2025-01-15 ice storm, 60, hands-free | 62 s | 1.22 | 100% (n=50) | 100% | 2, both cleared by countdown |

Many disagreements are the agent applying the city's own definitions. Examples:
- A pothole on the I-265 on-ramp filed as Streets is KYTC.
- A declining back-yard tree filed as Trees is Exterior.

Agreement is reported as such, never as accuracy.

**Fixes found by running it:**
- A staff name in a call-taker note ("assign to …") reached the screen. Masking now covers "assign to / spoke with / forwarded to <Name>" but keeps departments ("forwarded to Public Works").
- A stray Chinese word appeared in one reason; the prompt now asks for plain English.
- The agent's reasons cited the prompt's labels ("N1"); they are now rewritten to the clickable request refs.
- Routing agreement is low on small samples because it scores the *agent's* type. The playbooks themselves cover 98.1% of the agency the city recorded for the filed type, after adding C&R Property Maintenance to High Weeds.

**UI.** A **Dispatch** tab:
- replay controls (an ordinary Tuesday, the busiest day, the ice storm, plus the live backlog), sample size and hands-free;
- the simulated clock and a progress bar;
- score tiles (agreement, top-2, routing, waiting for a person, P1s, model time);
- four lanes: Review, Routed, Duplicates, Info calls;
- review cards with filed → agent type, priority and reason, hazard chips, the duplicate candidate, and Accept / Keep filed / Merge / Not a duplicate / change type / change priority;
- countdown bars when hands-free;
- the map in work mode: review orange, routed blue, others gray, a white ring for P1.

**Verification:**
```
image: pytest tests/test_metro311_*.py tests/test_wildfire_backend.py  -> 179 passed
       (new: test_metro311_triage 18, test_metro311_sessions 9, incl. the leakage test)
Dispatch tab in headless Chromium: 60-request replay of 2025-08-12, no JS errors
```
