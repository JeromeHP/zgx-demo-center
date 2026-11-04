# Wildfire History Atlas

Every reported US wildfire from 1992 to 2020 — **2,303,566 records** from the USDA Forest
Service FPA-FOD database — on an interactive map, with plain-English questions answered by a
local LLM that writes the SQL. Demo Center port **8098**.

- **Zoomed out:** fires aggregate into H3 hexes coloured by count; **3D** extrudes them by acres
  burned.
- **Zoomed in** (zoom ≥ 8.6): each fire is a circle with its *real burned area*, coloured human
  vs. lightning vs. undetermined. Click one for its record.
- **Timeline:** acres burned per year, a draggable year range, and ▶ to play the record year by
  year.
- **Ask:** a question becomes DuckDB SQL (qwen3.6:35b via host Ollama, registered as
  `fire-analyst`). The SQL is checked, run, and shown. The map filters to the fires it
  selected, and a briefing is written **from the result table only**.

Everything is served from the container — libraries, basemap, fonts — so once installed the
demo needs no internet.

## How a question is answered

```
question ──► fire-analyst ──► {title, sql, map_where} ──► sqlguard ──► DuckDB ──► result table
                 ▲                                            │                          │
                 └──────── one repair round on rejection ─────┘                          ▼
                                                    fire-analyst ◄── question + SQL + ≤50 result rows
                                                         │
                                                         ▼
                                                 streamed briefing
```

Two fences stand between model-written SQL and the data:

1. **`backend/sqlguard.py`** parses the SQL (sqlglot) and allows exactly one `SELECT`. Every
   table must be `fires` or a CTE, no file, settings or table functions may appear, no `?`
   placeholders are allowed, and a `LIMIT ≤ 500` is forced. The map filter must be a bare
   predicate.
2. **The database itself.** `atlas.py` loads the Parquet into an *in-memory* table, then sets
   `enable_external_access = false` and `lock_configuration = true`. After startup, no query —
   guarded or not — can open a file, reach the network, or undo either setting.

Viewer-typed filters are always bound parameters. Only the model's `map_where` is SQL text, and
it is re-validated on every request.

## Layout

| Path | What |
|---|---|
| `backend/main.py` | FastAPI app: `/api/fires`, `/api/timeline`, `/api/fire/{id}`, `/api/ask` (SSE), `/api/health`, `/api/metrics`, `/api/sources`; serves `/tiles` + `/assets` |
| `backend/atlas.py` | DuckDB store, filters, H3 bins ↔ points by zoom |
| `backend/sqlguard.py` | the SQL fence |
| `backend/analyst.py` | prompts, plan parsing, summary prompt |
| `backend/build_dataset.py` | install-time: FPA-FOD SQLite → `data/fires.parquet` (+ H3 res 3–6) |
| `backend/sources/` | the seam the real-time layer plugs into (phase 2) |
| `scripts/fetch_data.sh` | install-time data: `assets`, `fires`, `basemap` (each idempotent) |
| `frontend/index.html` | the page; vendored libraries in `frontend/vendor/` (see `LICENSES.md`) |
| `data/` | generated at install, gitignored: `fires.parquet`, `tiles/basemap.pmtiles`, `assets/`, `MANIFEST.json` |

## Install and run

The Demo Center's **Install** button runs the steps in `install_plans.py["wildfire"]`:

1. `ollama pull qwen3.6:35b` (~22 GB; already present if Grant Machine is installed)
2. `ollama create fire-analyst -f Modelfile.fire` (8k context)
3. `docker compose build`
4. `fetch_data.sh assets` — glyphs and sprites (~14 MB)
5. `fetch_data.sh fires` — downloads the 224 MB FPA-FOD archive (SHA-256 pinned), builds
   `fires.parquet` inside the image (~20 s, 67 MB)
6. `fetch_data.sh basemap` — cuts the US out of the newest Protomaps planet build with
   go-pmtiles (pinned, checksummed) at maxzoom 11. Override with `BASEMAP_MAXZOOM=`. The
   measured size is written to `data/MANIFEST.json`.

Launch: `bash start.sh -d`. Stop: `docker compose down`.

Measured on the GB10 (2026-11-04): the Parquet loads in 0.2 s, map queries take 3–40 ms, and a
question takes 1–12 s end to end (the first one after a cold model load is the slow one).

## Known constraints

- **The record ends in 2020.** The UI says so permanently, and the briefing prompt tells the
  model to say so when asked about "now".
- **Ollama 0.40.3 crashes qwen3.6:35b on prompts of 1024+ tokens** at the default batch size.
  Every call here sends `num_batch: 256` (`main.NUM_BATCH`). See `KNOWN-ISSUES.md`.
- No perimeter layer yet. NIFC historic perimeters were planned as a secondary layer and are
  not built.

## Phase 2: real time

Live sources implement `sources.FireSource`. The **backend** polls them and caches the results
to `data/live/`; the browser never calls a third party. Every feature carries its fetched-at
time, and anything older than its poll interval is labelled stale — cached data is never shown
as live. Planned sources:

- NIFC WFIGS current incident locations and perimeters (public ArcGIS FeatureServer, no key —
  reachable from this box, verified 2026-11-04)
- NASA FIRMS VIIRS/MODIS near-real-time hotspots (needs a free `FIRMS_MAP_KEY`)

## Credits

- **Fire data:** Short, Karen C. 2022. *Spatial wildfire occurrence data for the United States,
  1992-2020 [FPA_FOD_20221014]*. 6th Edition. Fort Collins, CO: Forest Service Research Data
  Archive. https://doi.org/10.2737/RDS-2013-0009.6 — public domain.
- **Basemap:** © OpenStreetMap contributors (ODbL), via Protomaps. Glyphs and sprites from
  `protomaps/basemaps-assets`.
- **Libraries:** MapLibre GL JS, deck.gl, h3-js, PMTiles, @protomaps/basemaps — versions and
  licenses in `frontend/vendor/LICENSES.md`.
