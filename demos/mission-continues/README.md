# Mission Continues

A two-minute booth demo of local AI in an operational decision. Two shelters need
supplies and two trucks are delivering them. The visitor closes a bridge, compares
two calculated responses, sets commander's intent, and approves a revised plan. Demo
Center port **8099**.

## Who owns what

| | Owns |
|---|---|
| **Simulation** (`backend/sim.py`) | Routes (Dijkstra over the road graph), the single simulation clock, arrival times, kit inventory and vehicle capacity, candidate generation and validation, every state change |
| **Local model** (`backend/advisor.py`) | Chooses one of the candidates the simulation already validated, and explains the trade-off in about 40 words |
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

## The advisor

The model is `mission-advisor`, which is qwen3.6:35b on host Ollama. It is called
with `think: false`, temperature 0, `num_batch 256`, and a JSON schema whose
`candidate_id` is an enum of the offered IDs.

**What the model receives.** The prompt holds only facts the simulation computed:
- formatted arrival times
- for each candidate, whether all deliveries are on time, and whether the reserve
  stays available
- the commander's intent
- the selected situation reports (the chips)

It receives no coordinates or routes. The schema asks for `reason` *before*
`candidate_id`. With the ID first, the model committed before reasoning and picked
whichever candidate was listed first, every time.

**Validation before display** (`Advisor.validate`):
- the JSON parses and has exactly the expected fields
- the revision matches
- the candidate is one that was offered
- the prose is at most 60 words
- **every number in the prose, digits or spelled out, is one the model was given**

If validation fails, the model is slow (over `ADVISOR_TIMEOUT_S`, default 8 s), or
Ollama is down, the page shows a rule-based pick labelled **Calculated fallback ·
rule-based · not AI**, along with the reason. A reset during inference discards the
answer.

**Warm-up.** The model is loaded at startup, and again every time the bridge closes
(a 1-token call, near-free when it is already resident). Visitors spend several
seconds reading the consequence and comparing the cards, which is enough time to
reload a model that another demo evicted.

**Presenter view.** `http://<device>:8099/presenter`, for a laptop and never the booth
screen. It shows:
- model identity, and whether the endpoint is loopback
- latency and validation result
- the exact prompt and the raw response
- the network probe and how it works
- recent events

### Measured on the ZGX Nano (2026-11-13)

| | |
|---|---|
| Recommendation, warm | 0.9–1.5 s end to end (~640 prompt / ~70 output tokens, ~95 tok/s decode) |
| Cold model load | 7.6–8+ s. Can exceed the 8 s timeout, which is why the closure warm-up exists. |
| Model evicted → close bridge → pick intent 10 s later | loaded in time, answer from the model in 1.3 s |
| Model evicted → recommendation requested at once | labelled fallback at 8.0 s; the next request came from the model in 1.2 s |

All eight intent × chip combinations, validated, at temperature 0:

| Intent | Situation | Pick |
|---|---|---|
| On time | any | Reserve |
| Preserve | none | Detour |
| Preserve | medical | **Reserve** (the chip flips the pick) |
| Preserve | storm | Detour |
| Preserve | medical + storm | Detour: the storm risk outweighs. A judgment worth discussing at the booth. |

## Network status

`backend/netprobe.py` runs a TCP connect to three IP literals (no DNS, no payload)
every 10 s. That probe is the only traffic the demo sends off the box. The page says
**"External network disconnected"** only while every target has just failed, and it
always shows the time of the last check. Set the targets with
`MISSION_PROBE_TARGETS`. `MISSION_PROBE=off` disables the probe, and the page then says
"not checked".

## API

| Route | |
|---|---|
| `GET /api/scenario` | Map geometry and labels |
| `GET /api/state` | Authoritative snapshot (revision, phase, clock, vehicles, deliveries, inventory, candidates) |
| `POST /api/close_bridge {revision}` | Close the bridge, pause the clock, generate the candidates |
| `POST /api/apply {revision, candidate}` | Apply a candidate atomically and resume the clock |
| `POST /api/reset` | Start the mission again. The revision keeps climbing, so pre-reset requests go stale. |
| `POST /api/recommend {revision, intent, chips}` | Advisor recommendation (model or labelled fallback). 409 if stale, 422 if the intent or a chip is unknown. |
| `GET /api/status` | Local AI state (ready / cold / missing / unreachable) and the network probe |
| `GET /api/presenter` | Everything the presenter view shows |
| `GET /api/metrics` | Session token totals for the shared chrome |
| `GET /api/events` | Recent mission events |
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
| 3 Local AI | done. Advisor, validation, labelled fallback, network probe, presenter view. Clicked through end to end on the device over the Chrome DevTools Protocol, with no console errors. |
| 4 Booth polish | — |
| 5 Device rehearsal (unplugged, latency, 20 cycles, recording) | — |

Tests:
- `tests/test_mission_sim.py`: the simulation
- `tests/test_mission_advisor.py`: validation and fallback, against a mocked Ollama
- `tests/test_mission_demo.py`: suite invariants and the HTTP contract
