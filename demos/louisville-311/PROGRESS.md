# Progress Log

The full build plan (agents, phases, acceptance criteria) was agreed in the planning session of
2026-11-13. Order chosen with the user: **port Wildfire first, then triage.**

| Phase | Scope | Status |
|---|---|---|
| 0 | Preflight | done (triage timing deferred to Phase 2) |
| 1 | Wildfire port: 2025 data, map, research chatbot (quick mode), registration | **done** |
| 2 | Dispatcher triage agent + day replay + service-type scoring | next |
| 3 | All years 2010–2026: era adapters A–D, crosswalk, Era D geocoding, districts, FTS, duplicates | |
| 4 | Planner agent + OR-Tools crew routing (simulated crews) + supervisor approval | |
| 5 | Live 2026 feed (first real `sources/` implementation) + visitor-typed complaints | |
| 6 | Citizen assistant | |
| 7 | Research deep mode (agent loop, text search, charts) + leadership insights | |
| 8 | Hardening: booth replay loop, KNOWN-ISSUES, AMD ROCm run | |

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
