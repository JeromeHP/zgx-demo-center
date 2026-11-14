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
| 2B | Triage agent + day replay + review queue + agreement scoring | done |
| 2C | Program planner agents + scheduling (route/inspection/appointment/sweep/transfer) + approval + what-if | done |
| 2D | Citizen status notes, visitor "report an issue", hands-free booth loop | **done** |
| 3 | Older eras 2010–2024: adapters A–D, crosswalk, geocoding, today's districts, coverage (FTS moved to 4) | done |
| 4 | Research deep mode (agent loop, text search incl. DuckDB FTS, charts) + leadership insights | **done** |
| 5 | Hardening: recorded booth replay, AMD ROCm run | next |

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

## Phase 2C — Planner agents, scheduling per type, approval, what-if (2026-11-13)

**One plan per crew program per day** (`agent/plan.py`).
- The work is every routed request whose playbook names the program and that has a location. Unlocated requests are counted, not dropped.
- Each request type's playbook **mode** is scheduled its own way:

  | Mode | How it's scheduled |
  |---|---|
  | route | a stop |
  | inspection | a stop, plus a follow-up booked `follow_up_days` later |
  | appointment | zone-day slots; only today's become stops, the rest are booked for later |
  | sweep | ≥ 3 reports within 200 m become one stop |
  | transfer | partner packets with SLA tracking |
  | outreach | always a person |

**The planner agent** (`agent/planner.py`, PII's loop).
- OR-Tools drafts the routes first. The agent's tools are `program_brief`, `list_candidates`, `cluster_hotspots`, `adjust` (sweep/unsweep, defer + `defer_rule`, lock, escalate + `escalate_rule`, overtime), `solve`, `compare_baseline`, `write_briefing` (its own call, route data only, never residents' text) and `submit_plan`.
- **`submit_plan` is gated.** It is refused until the plan is solved on its latest version, every P1 is on a route or escalated, every due job left off has a reason, and the baseline and briefings are current.
- **Guardrails:** 16 turns, refusal of repeated calls, schema-checked arguments with errors returned as data, and a retry with a nudge for an unparseable tool call.
- **If the agent can't finish, a labelled fixed pipeline does.** "Fixed pipeline" when it planned alone; "finished the agent's plan" when the agent got most of the way. A plan that was complete at the turn limit stays the agent's and says so.

**The supervisor.**
- **Approve** commits the plan to the requests: scheduled with crew, stop and time; booked; or escalated.
- **Override** applies changes and re-solves with no model.
- **Send back** re-plans with a note, at most twice.
- **Hands-free** approves after a 20 s countdown.
- **What-if** re-solves a copy with ±crews or ±shift minutes, holding the agent's decisions fixed: deterministic, about 0.1–2 s, nothing saved. "Re-plan with these crews" runs the agent on them.
- Every decision goes to `runtime/audit.jsonl`.

**Live, qwen3.6:35b. Replay 2025-08-12 (60 triaged), then "Plan every program" for 2025-08-13:**
all 9 programs in **133 s**; the first draft in 2.2 s.

| Program | Who | Time | P1 served (FIFO) | Driving / request (FIFO) | Notes |
|---|---|---|---|---|---|
| Code enforcement (9,363 open) | agent | 45.9 s | 84/197 + 113 escalated (8) | 3.1 (9.3) | 87 follow-up inspections |
| Health & air quality | agent | 10.7 s | 7/7 (2) | 4.5 (11.6) | |
| Bulk pickup & dumping | agent | 14–20 s | 1/1 (1) | 1.4 (6.7) | 57 hotspot sweeps; 564 appointments booked for later days |
| Roads | agent | 7.7 s | 2/2 (2) | 5.0 (9.7) | simulated hand-off queue |
| Parks / Signs / Collection / Animal / Vector | agent | 6–16 s | all | equal or better | |

On the **live 2026 backlog** (33k open): bulk & dumping took 13.3 s and served 174 requests vs FIFO's 52 (6/6 P1 vs 1/6, 0.7 vs 6.7 min driving per request); +1 truck → 209 (0.54 s). Code enforcement took 39.6 s, P1 24/24 vs 1/24. Roads took 30.4 s, P1 52/56 with 4 escalated and overtime added.

**Found by running it, and fixed:**
- Hotspot ids built from the H3 cell suffix collided: res-9 cells end in padding digits, and a colliding sweep stop **silently dropped another cluster's requests, P1s included**. Ids are now positional; a regression test checks every request is still accounted for.
- The agent invented causes ("not routable, location issue") for escalations. Tool results now state the only real one (the shifts are full), and the prompt forbids inventing others.
- A briefing told a crew to "start with the P1" when the optimized route began elsewhere. Briefings now follow route order.
- Escalating 100+ P1s one at a time cannot fit in the turn budget, so `escalate_rule` was added (by type/priority, after solving).
- A malformed tool call from the model ("XML syntax error" in Ollama's parser) was treated as the model being down; it is now one retried turn.
- What-if deltas were applied to the config default instead of the plan's own crews ("+1" added 7); they are now relative to the plan.
- Large-item slots were reduced to 15 per zone-day (60/day; the city averaged ~75/day).

**UI.** A **Plan** tab:
- the program list with open, P1 and due counts and plan status;
- "Plan every program";
- the agent timeline (each turn and tool, with results);
- a plan panel: the plan vs first-come-first-served (wins highlighted), what-if, Approve / Send back with a note, a hands-free countdown, crew cards with briefings and timed stops, deferrals with reasons, escalations, and follow-up and appointment counts;
- a partner-agency and outreach panel with "Send packets";
- the map: all routes in one hue, the selected crew in orange with numbered stops, a white ring for P1, large dots for sweeps, and depots labelled SIM (dataviz rule: identity by label, not by more hues).

**Verification:**
```
image: pytest tests/test_metro311_*.py tests/test_wildfire_backend.py  -> 198 passed; host suite 484 passed, 26 skipped
       (new: test_metro311_planner 18 -- gate, P1 escalation, sweeps, follow-ups, appointments,
        fallback, turn cap, malformed calls, approve/override/what-if)
Plan tab in headless Chromium: plan, approve, route view; no JS errors; audit line written
```

## Phase 2D — Citizen notes, "report an issue", booth loop (2026-11-13)

**Citizen notes** (`agent/comms.py`).
- The city's `status_notes` column is empty on every row. Every request now gets a note written from the plan's facts.
- **What a note says, by state:**

  | State | Note |
  |---|---|
  | scheduled | crew or inspector date; inspection follow-up date; sweep size |
  | booked | appointment date |
  | escalated | supervisor at the owning agency |
  | transferred | partner and its target date |
  | queue | target date; when overdue, says so and why (the crews' shifts were full) |
  | duplicate | the earlier report's number |
  | review | being reviewed |

- **What a note never does:**
  - quote the resident's own text;
  - claim a hand-off job is "fixed";
  - quote close-time history in a replay, where it would come from the future and is biased toward fast cases.
- **The model rewrite.** The model can rewrite a note warmer, or in **Spanish**. `check()` shows the rewrite only if every date and agency in the note survives verbatim (in the target language's date form), it adds no number, and it never says fixed / repaired / resolved (or the Spanish equivalents). Otherwise the template stands, and the UI shows the failed check and the rejected text.
- **What running it showed:**
  - The model always dropped a leading "Request VISIT-0001:", so the number moved to a header, like an SMS or email subject.
  - Offering the model translated dates the note did not state led it to add them, which the check caught; now only the note's own dates are offered.
  - Live, 6 Spanish rewrites of plan notes passed in 4.3 s.

**Report an issue** (`SessionManager.complaint`).
- A booth visitor's text is masked, then located against the city's own geocoded addresses: the exact address, else the nearest house number on the street (offline, no geocoder). Otherwise a map click is used, with the district from the nearest record.
- The report jumps the model queue (lane 0) and is triaged like any request, but with no filed type to compare (never scored).
- It is checked against the real open backlog nearby and answered with a note.
- **Live tests:**
  - "Couch and tires in the alley" at 408 Louis Coleman Jr Dr: Illegal Dumping P2, *already reported as SR-LID-26-159436*, to review, 1.3–2 s.
  - A map click on the I-65 ramp gave KYTC.
  - A dead deer gave Animal Services P2.

**Booth loop** (`agent/booth.py`). Each cycle:
1. replay a curated day (60 requests) hands-free;
2. plan every program;
3. each plan approves on a 20 s countdown;
4. send the partner packets and write the notes;
5. hold for 25 s;
6. move to the next day.

Errors are counted and the loop carries on. Browsers follow it: the page re-attaches to each new session (`booth_next`), switches to Plan when planning starts and back to Dispatch on a new day.

**Acceptance run:** 31 minutes unattended (12:59–13:30).

| Measure | Result |
|---|---|
| Full cycles | **7**, through all three curated days, 218–271 s each |
| Booth errors | **0** |
| Container exceptions | **0** |
| Container memory | steady at 349–489 MB |
| Hands-free approvals | 62 |
| Plans by the agent (sessions still in memory) | 38 of 42 |
| Plans by the labelled fixed pipeline | 4 of 42, mostly code enforcement on the 9k-backlog days, where the agent sometimes uses all 16 turns |
| Plan time | median 13.7 s, max 88.8 s |

**UI.**
- Dispatch:
  - a **Report an issue** form with address autocomplete from the city's records, "pick on the map" (verified with a real mouse click), a result card with the duplicate and the note, and En español / Rewrite warmer;
  - the **Booth loop** toggle and status;
  - "what the resident is told" on request cards.
- Plan: **Citizen updates** after approval (one note of each kind), with En español / Rewrite warmer and a pass count.
- Fixed:
  - the plan table compared cells as strings (it marked "Crew time 101%" as a win; P1 had no highlight);
  - replayed events of other programs overwrote the selected plan's routes.

**Verification:**
```
image: pytest tests/test_metro311_*.py tests/test_wildfire_backend.py  -> 222 passed
       (new: test_metro311_comms 22 -- templates, the rewrite check in en/es, polish fallback;
        sessions +3 -- visitor report located/masked/deduped/answered, booth cycles with the model down)
host:  python -m pytest tests -q  -> 505 passed, 26 skipped;  UI audit PASS;  sync checks current
```

### Open items
- ~~Exercise **Install / Load Demo from the launcher**~~ (done below).
- ~~Code enforcement on very large backlogs sometimes needs all 16 turns~~ (fixed below).
- Phase 3: older eras (2010–2024).

## After Phase 2 — launcher install, planner turn budget (2026-11-13)

**Install and Load Demo from the launcher, on a clean slate.** The demo was taken down, `data/` moved
aside and the image deleted, then:

| Step | Result |
|---|---|
| `docker compose build --no-cache` (a box with no cache) | 24 s; pip, the ortools aarch64 wheel and tzdata from nothing |
| Launcher **Install** (headless Chromium driving :8085, the real button) | 46 s, 5/5 steps exit 0: model check, build, glyphs, 349,492 requests (= the server's counts), basemap 32 MB |
| Card before / after | "Needs Setup" → "Installed" |
| **Load Demo** | live in 10–11 s (launcher records 10.1 s; the card says ~10–20 s) |
| **Launch** | opens :8099 in the launcher's shell; health `healthy` |
| **Stop**, then **Load Demo** again | Installed → Live, 11 s |
| Files | none in `data/` owned by root; `runtime/` (playbook edits, audit log) untouched; no JS errors |

Nothing needed fixing. (`data/.gitkeep` went with the moved folder; restored from git.)

**Why the planner ran out of turns.** The booth's four fallback plans were not slow; they were stuck:
- `missing()` listed 8 unreached P1s and never the total, so the agent escalated 8 a turn: 14 turns of
  "escalate 8, solve" against 65–110 P1s, each re-solve showing 8 more.
- `escalate_rule {"type": "all", "priority": "P1"}` matched no type called "all", silently.
- On the ice-storm roads plan, `defer_rule {"type": "Streets P2"}` (priority written into the type) was
  applied, matched nothing, and was re-sent for 16 turns while `submit_plan` was refused.

**Fixed:**
- Escalate rules are now rules: evaluated against the current solution like defer rules, so a re-solve
  that drops a different P1 is still covered. Rules change no routes, so they need no new solve.
- The gate gives the total ("110 P1 job(s) not on any route (first 8: …)") and, above 3, says to use one
  `escalate_rule`.
- A rule's `type` is read the way it was meant: "all"/"any" = every type, "Streets P2" = type + priority,
  any case. An unknown type is an error the agent sees, with the valid types; never a silent no-op.
  Every rule reports how many jobs it covers ("covers 110 job(s)"); 0 is visible at once.
- An escalate rule needs a priority or a type (escalating every leftover is not a plan).
- The brief carries `suggested_first_adjust`: the computed adjust that would complete the drafted plan
  (escalate the P1s that do not fit; one catch-all reason for the rest). The agent may take it, change it,
  or do better.
- Approval marks rule-covered jobs `escalated`, so citizen notes say "passed to a supervisor".

**Measured (live, qwen3.6:35b), the three cases that had failed, 3 runs each:**

| Plan | Before | After (3 runs) |
|---|---|---|
| Code enforcement 2025-08-13 (9,367 open) | 16 turns, fixed pipeline, 88.8 s | agent, 6 / 4 / 4 turns, 29 / 18 / 22 s |
| Code enforcement 2025-03-12 | 16 turns, fixed pipeline | agent, 4 / 5 / 5 turns, 19 / 25 / 22 s |
| Roads 2025-01-16 (ice storm) | 16 turns, fixed pipeline | agent, 3 / 4 / 4 turns, 14 / 16 / 14 s |

**Booth, 3 cycles:** 25 of 25 plans by the agent (was 38 of 42), 0 errors, 0 container exceptions, cycles
179–194 s (was 218–271 s), memory 352–427 MB.

**Verification:**
```
image: pytest tests/test_metro311_*.py tests/test_wildfire_backend.py  -> 226 passed
       (new in test_metro311_planner: the "type all" and "Streets P2" shapes, a rule that survives a
        re-solve, the gate's total, the suggested adjust finishing in one turn)
```

**Port: 8099 → 8100.** Pushing master was refused: GitHub's master had three new commits adding
*Mission Continues*, registered on 8099 the same day (both demos took "the next free slot after
wildfire"). Louisville 311 had never been published, so it moved: 8100 in the install plan, launcher
(card, install row, port map, modal), RUNBOOK, demos/README, iframe-test, compose, Dockerfile,
`start.sh`, `main.py` and the demo test. Earlier entries above say 8099; that was true when written.

## Phase 3 — 2010–2026: the older eras (2026-11-13)

**What the 16 older layers actually hold** (profiled from every row, not the field lists):

| Era | Years | Rows | Found |
|---|---|---|---|
| A | 2010–2016 | 715k | ~100 type codes a year; a time of day — **local wall clock stored as UTC** (requests peak at "07–18Z"); `closed_datetime` present and empty in every year; "description" is the type's catalogue line, one per code |
| B | 2017 – Jun 14 2019 | 284k | the same codes; true UTC times (peak 11–22Z); status codes (WOCOM, CASE, PCKUP…); no close dates. 2017 was listed as era A in Phase 0; its fields are B's |
| C | Jun 18 – Dec 18 2019 | 96k | today's types in `service_subtype`; close dates only for the 29% closed by the export; no description field; a third located |
| D | 2020–2021 | 446k | today's types plus "CRM" (60k, a catch-all of unrelated requests); descriptions; **no coordinates, no close dates**; staff names in two fields |
| E | 2022–2024 | 518k | today's schema |

The 2010–2021 layers were last edited 2022-06-18 (frozen exports); 2022–2024 are still republished.
Before mid 2019 a repeat call about the same request adds a row under its number (111k rows in era A,
28k in B), so there a row is a call.

**Built** (`build_dataset.py`, layer by layer into DuckDB; 2,408,646 rows in 57 s):
- **Adapters A–D** (`eras.py`). Era A's clock is read as wall clock: read as UTC it put the morning
  rush at 3–4 AM and moved late calls to the previous day — caught by the first Research answer
  ("61k requests at 4 AM") and confirmed per layer (2010–16 all wall clock, 2017–19 all UTC). Catalogue
  lines are not descriptions (dropped). Staff-name fields are never read.
- **Type crosswalk** (`config/service_crosswalk.csv`, 299 names). Exact names map to themselves; 10
  aliases; the local model drafted the other 289 in 217 s from each code's catalogue line, departments
  and samples; then every row was checked by hand — **56 changed**, each with its reason in `note`,
  e.g. ABANDON VEHICLE → Parking Concern, not Waiver Tow (abandoned cars on the street are filed as
  Parking Concern today: 609 vs 0); "Utility" → Utilities, not the NSR info type (the samples are
  downed lines and sinkholes); the 79 old "N…" codes (departments "N-METRO AGENCIES", "NON SERVICE")
  are info calls. 84.5% of legacy rows map to a type today; 33 names (165k rows, mostly CRM and
  internal referrals) have none and keep their code. The build fails on a new name with 50+ rows.
- **Status.** A frozen export's OPEN is stored as NULL (not known), with `status_raw` kept — 71% of
  Jun–Dec 2019 says OPEN. The map draws those points neutral grey ("status not recorded").
- **Geocoding** (`address.py`, shared with the agents' address lookup). Era D: 99.6% of rows with an
  address located (94.6% exact address, the rest the nearest house number on the street); era C: the
  unlocated third, 34% of its addressed rows. **Held out on 2025:** 91.6% of its numbered addresses are
  found from the other years, median error 0 m, 90th percentile 0.2 m, 99.7% within 100 m.
- **`district_now`**: today's lines from the location (majority vote of the 2025–26 records per H3
  cell); 95.6% agreement on held-out 2025 rows. The map's district filter uses it.
- **`coverage`** table: per year, the share with close dates, descriptions, a city location, an
  address location, a recorded district, a crosswalked type, a time of day, info calls, repeat calls.
- The 10 most-shared points per era were inspected: the 2025 placeholder (313,836 rows, removed);
  1200 Story Ave (the meatpacking plant behind years of odor complaints, real); street-level points
  for addresses with no house number (e.g. 657 dead-animal reports on "N HURSTBOURNE PKY") — the city's
  own geocode, left as is.

**The agents see none of it.** `sources.yaml` marks 2025–26 `agents: true`; the store creates an
`agent_requests` view over those layers before sealing, and every `World` query reads it. Measured
unchanged: replay 2025-08-12 backlog **14,970**, hand-off queue **143**, blind 39 of 1,237; live backlog
**33,253**. The sessions test plants 2020 rows that are OPEN with no close date — exactly what would
read as "open when the day began" — and checks no prompt, backlog or live queue gets one.

**Research over 17 years.** The schema and rules now carry the eras: close times and backlogs only
`year >= 2022`; NULL status is not open; `service_name` is today's type, `service_name_raw` the code;
`district_now` across years; `count(DISTINCT rid)` for requests before mid 2019; hand-off types'
"0 days" means handed off (a Phase 1 gap: "median 0 days to close a pothole" went unexplained); limit
years with `year`, never `era`. Golden set: 12 trend questions with reference SQL run straight on the
Parquet:

| Run | Score | Misses |
|---|---|---|
| 1 | 10/12 | "2015 still open" counted NULL status (2,800) — fixed; snow removal: word boundary skipped the "NSNOW" info code (a defensible reading) |
| 2, 3 | 11/12 | snow removal (same reading) |
| 4 | 11/12 | 2010–2018 scoped by `era` (adds H1 2019) — fixed |
| 5 | **12/12** | median answer 3.7 s, max 4.1 s |

**UI.** The timeline spans 2010–2026 by month with a hairline at each change of system, and its
hover says what that period recorded. Request detail shows the old code and its mapping, "located
from the address", today's district, "not recorded by that system", and the first call's hour.
Two trend starter chips. No new hues (grey is the neutral already used for "other").

**Measured:**

| | Before (2025–26) | After (2010–2026) |
|---|---|---|
| Rows | 349,492 | 2,408,646 |
| Store load | not logged | 0.5 s (healthy 2 s after start) |
| Container memory | 350–490 MB | 1.1 GiB |
| County map (DuckDB time) | 4 ms | 9 ms (17 ms end to end; street points 83 ms, timeline 19 ms) |
| Launcher Install, clean (all steps) | 46 s | 299 s (requests step 287 s: fetch 18 layers, then a 57 s build) |
| Data on disk | ~150 MB | 326 MB |

**Moved to Phase 4:** DuckDB FTS — its only consumer is deep mode's text-search tool; regexp search
over 2.4M rows answers in under 5 s end to end today.

**For the user's review** (the crosswalk was checked by Claude, not yet by a person): the mappings
the model was unsure of that were kept as drafted, by rows — CRM (60k, no type today), OPEN REFERRAL
(26k, none), ROW OBSTR OTHER (18k, none: "DO NOT USE"), TRAFFIC CONCERN (10k, none: speed and
parking mixed), OVERGROWTH (7k → High Weeds/Grass; today's right-of-way overgrowth splits Streets 154 /
High Weeds 129), REPORT LITTERER (6k → Litter Issue). All 48 are `confidence` medium/low in the CSV.

**Verification:**
```
image: pytest tests/test_metro311_*.py tests/test_wildfire_backend.py  -> 240 passed
       (new: era A-D adapters from real records, address keys, a multi-era build -- crosswalk,
        geocode, district_now, coverage, agent layers untouched -- an unlisted code failing the build,
        old-era rows never reaching the agents, a pre-Phase-3 build still loading, the research rules)
host:  python -m pytest tests -q  -> 587 passed, 29 skipped;  UI audit PASS;  sync checks current
launcher: clean Install (18 layers) -> Load Demo -> healthy, 2,408,646 requests, no JS errors
```

## Phase 4 — Research deep mode, full-text search, leadership insights (2026-11-14)

**Deep mode** (`backend/deep.py`, `POST /api/research/deep`). Quick mode stays as it was (one query,
one summary). Deep mode is an agent loop of up to 8 model calls over six tools — `run_sql`,
`search_text`, `distinct_values`, `make_chart`, `map_filter`, `finish` — then a separate streamed call
writes the briefing from the tool results alone.
- **Fences.** `run_sql` goes through `sqlguard.guard_select` and the sealed store; `map_filter` through
  `guard_where`; `make_chart` can only draw a table the agent already has; `finish` is refused until a
  query has returned rows. The loop reuses the planner's guardrails (schema-checked arguments, errors
  as data, repeated calls refused, one nudge, one retry for an unparseable call).
- **Grounding.** `deep.ground()` checks every number in the briefing against the tool results:
  directly, as a percentage of a 0–1 share, in millions/thousands, or as the size of a negative change.
  Dates, month-day spans, district numbers, table ids, years, 0–10, "311" and numbers in the question
  are exempt. A number no tool returned is underlined on screen as unverified, never hidden.
- **Prompts share one source.** `research.RULES` and `research.CAVEATS` were lifted out of the quick
  prompts verbatim (checked byte-for-byte), so both modes follow the same SQL rules and state the
  same caveats. Two schema fixes from the golden runs: the last loaded year is named as the partial
  one (the agent called 2025 "incomplete"), and `coverage` columns are stated to be shares, not
  booleans (the agent read `has_description` as a flag and reported 100%).

**Full-text search** (`store.py`). A `texts` table (one row per request with a description) and a
DuckDB `fts` BM25 index (English stemmer, conjunctive) are built at startup, before the store is
sealed: 2.8 s for 736,812 descriptions. The extension is installed into the image at build time
(`/opt/duckdb_ext`, autoinstall off), so nothing downloads at runtime; without it, `search_text`
falls back to word regexps with the same counts on the test fixture. Model SQL cannot reach the
index (sqlguard denies `fts_` and `texts`). A full `search_text` call (count, by year/type/district,
ranked examples) takes 240–390 ms; the map gets a regexp predicate with its own count.

**Charts** (`frontend/js/chart.js`). Horizontal bars and lines in SVG, no library: categorical slots
1–3 (dark steps), validated on the panel surface `#131820` (worst adjacent CVD ΔE 9.4, all checks
PASS); bars start at zero with rounded data ends; selective labels (top five bars); a hover tooltip
on every mark (crosshair on lines); legend plus end labels only for 2+ series.

**Insights** (`backend/insights.py`, `/api/insights/{aging,hotspots,equity}`, a new Insights tab).
SQL only, each figure returned with the query that produced it; 0.04–0.26 s each, cached.

| Insight | Method | On the real data |
|---|---|---|
| Backlog aging | OPEN work requests (no info calls) from the 2022+ layers; age to each layer's republish date | 80,800 open, median age 865 days, 59,601 over a year; Street Lights 99.4% of open are over a year |
| Rising demand | H3 res-8 cells, last 91 days vs the same 91 days a year earlier, z = (r − b)/√(r + b), ≥ 20 recent | top: +102 near 1628 McCloskey Ave (district 6), mostly Exterior; located share 95.7% vs 95.1%, so like for like |
| District response | each closed request's mid-rank percentile within its type and year citywide (2023+, hand-off types excluded); district = mean − 50 points, 95% interval | 8 districts slower, 16 faster, 2 the same; district 24 has the 4th-slowest raw median but is faster than the city for the same requests |

The equity view also shows each district's share of the same requests still open (closed-only
ranking flatters a district with many slow cases still open). The director's briefing
(`POST /api/insights/brief`) is one streamed call over the three insights' figures, number-checked
with the same `deep.ground`: 4.3 s, 14–20 numbers, all traced. Its first draft called Street Lights'
2,646 year-old open requests "a near-total stall in service"; Street Lights is a hand-off type, so those
are requests never closed in the 311 system. The briefing's input now marks hand-off types and its
prompt says a long tail of old open requests is partly a records problem; the next draft said so.

**Also.** Static files are served `Cache-Control: no-cache` (an updated `app.js` importing a stale
cached module broke the page in a headless check; ETags keep it cheap). Starter chips fold away once
a question is asked.

**Research golden set, deep mode** (30 questions: the 12 trend questions of Phase 3 plus 18 new —
text search, multi-step comparisons, backlogs; reference SQL written by hand, run in one pass over the
same Parquet with a BM25 index built the way the store builds it; `scratchpad/golden_deep.py`):

| Run | Score | Median / max | Numbers in briefings: checked / not traced | Fixed after |
|---|---|---|---|---|
| 1 | 27/30 | 11.6 s / 19.3 s | 192 / 3 | the harness dropped briefing text in quiet mode; one reference was wrong (CRM is a 2020–21 code, the question asked before mid 2019) |
| 2 | 28/30 | 13.1 s / 24.2 s | 215 / 4 | `coverage` shares read as booleans (claimed 100% of 2020+ requests have text); 2025 called "incomplete"; 2 of 8 turns lost to an 80-character title limit; "311" flagged as a figure |
| 3 | **30/30** | **11.0 s / 25.5 s** | **229 / 6** | — |

The six untraced numbers in run 3 are the writer's own arithmetic (two percentages, a difference, a
rounded total) despite the prompt: exactly what the check exists for, and each is underlined on screen.
Quick mode re-run after the shared schema changes: **12/12**, median 3.9 s.

**Insight figures, checked twice.** `tests/test_metro311_insights.py` recomputes every figure in plain
Python from the fixture's rows (age buckets, the change test per cell, mid-rank percentiles with ties)
and requires agreement; a fixture district that closes everything 3× slower comes out "slower", and one
that files mostly slow types does not. On the real data, independent queries reproduce the backlog
(80,800), the top cell (299 vs 197) and districts 24, 5, 14 (−6.0 ± 0.8, +3.7 ± 0.3, +3.6 ± 0.7).

**Measured:**

| | Phase 3 | Phase 4 |
|---|---|---|
| Store load (incl. text index) | 0.5 s | 2.8 s (index 2.4 s) |
| Container memory | 1.1 GiB | 1.75 GiB |
| `search_text` (count + 3 breakdowns + ranked examples) | regexp, < 5 s | 240–390 ms |
| Insights (first call; then cached) | — | aging 0.04 s, hotspots 0.02 s, equity 0.17 s |
| Deep answer | — | median 11.0 s, max 25.5 s (30 questions) |

**Verification:**
```
image: pytest tests/test_metro311_*.py tests/test_wildfire_backend.py  -> 276 passed
       (new: test_metro311_deep 28 -- tool fences, recovery after a rejected query, the index unreachable
        from model SQL, text search vs a direct query and its regexp fallback, chart/map/finish rules,
        turn limit, model failure mid-research, grounding cases, endpoints + no-cache;
        test_metro311_insights 8 -- every figure against an independent computation, the briefing's check)
host:  python -m pytest tests -q  -> 587 passed, 31 skipped;  UI audit PASS;  sync checks current
browser: Research deep (trail, chart with crosshair, quotes, map filter, grounding line) and all three
         Insights views plus the briefing in headless Chromium: no JS errors
```

### Phase 4 follow-up — the Insights decisions (2026-11-14)

Five decisions put to the user after Phase 4; all five recommendations taken:

| # | Decision | Applied | Real data after |
|---|---|---|---|
| 1 | Which number is "the backlog" | Headline = the live backlog (the agents' layers, the set Dispatch works); requests filed 2022–24 still OPEN counted apart; the age chart is the live backlog | 33,253 live (median 244 days, 25,599 over 90 days); 47,547 older still open |
| 2 | "Rising faster than chance" overclaimed | Bonferroni bar for the number of cells compared (one-sided, family-wise 5%); only cells above it are shown | 322 compared, bar z ≥ 3.61, 7 shown (were 10); 5 cells fell as sharply as the dropped 3 rose |
| 3 | "Demand" may be the wrong word | View renamed "Where requests are rising"; each area shows call-center vs no-channel-recorded counts, a year apart | top area: call center 100 → 101, no channel recorded 97 → 198 |
| 4 | Naming districts slower/faster in public | A verdict needs ≥ 2 percentile points AND an interval excluding 0; caveat that the city norm is request-weighted | 7 slower, 15 faster, 4 about the same (were 8 / 16 / 2) |
| 5 | Briefing draws conclusions the figures do not support | Prompt: describe, do not explain causes; UI label "AI-written from the figures above" | see below |

Also: the busiest address and district per area were `mode()`, which picks arbitrarily among ties (one
area's address changed between runs); now most frequent, ties broken by value, stable across restarts.

**The briefing, honestly.** The number check passes every run (15–17 numbers, all traced), but it
cannot see a wrong label or scope, and the model made both: it called Illegal Dumping and Zoning
Concern hand-off types (the input tagged only the real ones), then attached all-years type totals to
the live backlog's over-a-year figure. The input is now two separate lists (hand-off types; types
worked to completion) with one number per type and its scope named, and the last draft gets both
right. What remains are wording slips ("due to" a records problem the input calls "partly" one) —
which is what the AI-written label is for.

```
image: 276 passed;  host: 587 passed, 31 skipped;  UI audit PASS;  sync checks current
```
