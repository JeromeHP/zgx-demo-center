# Mission Continues

A two-minute booth demo of local AI in an operational decision. Two shelters need
supplies and two trucks are delivering them. The visitor closes a bridge, compares
two calculated responses, sets commander's intent, and approves a revised plan. Demo
Center port **8099**.

## Who owns what

| | Owns |
|---|---|
| **Simulation** (`backend/sim.py`) | Routes (Dijkstra over the road graph), the single simulation clock, arrival times, kit inventory and vehicle capacity, candidate generation and validation, every state change |
| **Local model** (phase 3) | Chooses one of the candidates the simulation already validated, and explains the trade-off in about 40 words |
| **Page** (`frontend/index.html`) | Draws the backend's snapshots and animates between them with the snapshot's own clock |

The model never supplies a time, route or count. Badges are rendered from simulation
data, never parsed out of model prose.

## The scenario

`scenario/town.json` holds every number: map geometry, speed, deadlines, kits,
capacities and pacing.

- Truck 1 takes 4 kits to North over the Mill Bridge.
- Truck 2 takes 4 kits to South over the Harbor Bridge.
- The reserve truck waits at the depot, which holds the remaining 4 kits.

If nobody closes the bridge, Truck 1 holds short of it and the scene waits there.
That is the scenario's valid decision point.

| Response | Calculated outcome (measured over the whole closure window) |
|---|---|
| Detour Truck 1 | North 1.6 to 5 min late. Reserve stays available. |
| Dispatch the reserve | North 1.4 to 3.1 min early. The reserve loads the depot's 4 kits and is committed. Truck 1's assignment is cancelled and it drives home with its 4 kits on board. |

The scenario file is bind-mounted read-only, so an edit takes effect on the next
launch without a rebuild. After any edit, run `tests/test_mission_sim.py`: it checks
that the tradeoff still holds wherever in the window the bridge is closed.

## API

| Route | |
|---|---|
| `GET /api/scenario` | Map geometry and labels |
| `GET /api/state` | Authoritative snapshot (revision, phase, clock, vehicles, deliveries, inventory, candidates) |
| `POST /api/close_bridge {revision}` | Close the bridge, pause the clock, generate the candidates |
| `POST /api/apply {revision, candidate}` | Apply a candidate atomically and resume the clock |
| `POST /api/reset` | Start the mission again. The revision keeps climbing, so pre-reset requests go stale. |
| `GET /api/events` | Recent mission events (for the presenter view) |
| `GET /api/health` | `{"service": "mission-continues", ...}`, which the container healthcheck greps for |

A request carrying an old revision gets **409 plus the current state**, and the page
simply resyncs. This is how a double-click, a second browser, or a response that
arrives after a reset is kept from changing the wrong mission.

## Install and run

The Demo Center's **Install** button runs `install_plans.py["mission"]`:

1. `ollama pull qwen3.6:35b`. Nothing is downloaded if Grant Machine or Wildfire is already installed.
2. `ollama create mission-advisor -f Modelfile.mission` (4k context, `num_batch 256`; see KNOWN-ISSUES.md).
3. `docker compose build`.

To launch: `bash start.sh -d`. To stop: `docker compose down`. There is no data
download, and the page loads no external assets, so the demo needs no internet once
it is installed.

## Status

| Phase | |
|---|---|
| 1 Storyboard | done |
| 2 Deterministic simulation and suite wiring | done. 2026-11-13: installed and launched on the ZGX Nano through the Demo Center API. |
| 3 Local AI | **not yet.** The recommendation is a rule-based stand-in, labelled on screen as `SAMPLE TEXT · NOT MODEL OUTPUT`. |
| 4 Booth polish | — |
| 5 Device rehearsal (unplugged, latency, 20 cycles, recording) | — |

Tests: `tests/test_mission_sim.py` (simulation) and `tests/test_mission_demo.py`
(suite invariants and the HTTP contract).
