# Mission Continues

An AI dispatcher runs a small delivery fleet on a stylized city map. It watches every truck,
fixes small problems itself, and asks the human about the big ones. The visitor throws
problems at it. Demo Center port **8099**.

## The experience

- **The fleet:** 4 trucks, plus a spare waiting preloaded at the East Yard, delivering 14
  orders to ordinary businesses (Main St Grocery, Harbor Pharmacy, Riverside Café…). Each
  order has a delivery window; two are priority customers (★).
- **The city:** 40 intersections, a river crossed by three bridges, a fast ring road and
  slow downtown streets.
- **The agent watches.** A status line ("Watching 4 trucks · 14 deliveries left · all on
  time") runs from the simulation. The model is woken only when the simulation predicts a
  missed window or an event lands.
- **Things go wrong.** Two events are scheduled: a traffic jam on Eastgate Ave at 14:12,
  and Truck 4 breaking down at 14:28. The visitor can add more from the bottom bar: close a
  bridge, a downtown jam, two rush orders, or break down any truck.
- **The agent investigates on screen.** Each step appears in the feed: its thought, the
  tool it called, and what the simulation said would happen. The plan it is trying is
  previewed dashed on the map.
- **Graded autonomy, enforced by the app, not the model.** The agent may apply a plan
  itself only if it causes no missed window, leaves no order undelivered, does not use the
  spare truck, and adds at most 8 min of driving (`scenario/city.json` → `autonomy`).
  Anything else becomes a decision card: **Approve**, **Find another option** (the agent
  looks again, and never re-offers a rejected plan), or **Leave as is**. Alternatives the
  agent actually tried are offered alongside. A toggle turns automatic fixes off, so every
  change then waits for the human.
- **The clock pauses** while the agent thinks and while it waits for the human, so the
  plans on screen stay true.

A full shift with the scheduled story takes about 3½ minutes.

## Who owns what

| | Owns |
|---|---|
| `backend/sim.py` | The road graph and conditions (closures, jams), every truck's timeline, delivery windows, cases on each truck, events. One clock; every mutation bumps a revision that never decreases. |
| `backend/planner.py` | The agent's tools. Each one evaluates a candidate plan on a copy of the fleet and returns a plan id with its impacts (late deliveries, undelivered orders, extra driving, spare used). Also the autonomy policy, and the deterministic optimizer, which is a tool, the labelled fallback, and the device check's yardstick. |
| `backend/agent.py` | The dispatcher loop: up to 8 steps of `{thought, tool, args}` from the local model, validated, executed against the planner, results fed back. |
| `backend/main.py` | The watcher (scheduled events, deliveries, waking the agent), the feed, human decisions, the API. |
| `frontend/index.html` | Draws what the backend returns, animating trucks along the same timelines the backend uses. |

**The model never supplies a time, a route or a count.** It decides what to try, reads what
the simulation says happened, and decides what to apply or recommend.

## The agent's tools

| Tool | |
|---|---|
| `try_reroute {truck}` | Same stops, fastest roads under current traffic and closures |
| `try_resequence {truck}` | Best order for that truck's remaining stops |
| `try_reassign {stop, to_truck}` | Move one delivery (capacity is checked) |
| `try_dispatch_spare {stops}` | Send the preloaded spare from the East Yard |
| `try_optimize {use_spare}` | The route optimizer, with or without the spare |
| `apply {plan_id}` | Act. The app checks the policy; outside it, the request becomes a decision card. |
| `ask_human {plan_id, message}` | Recommend a plan to the human |

Each `try_` tool can build on an earlier plan (`on_plan`) to combine changes.

## Guardrails (all in the app, all tested)

- **The schema and the plan ids:** each step must be a known tool, and plan ids must come
  from this investigation.
- **No invented numbers:** every number in a thought or message, digits or spelled out,
  must appear in data the model was given. A step that fails is fed back to the model as an
  error.
- **Readable text:** plan ids and field names are rewritten into plain words for the
  visitor.
- **A real choice before spending the spare:** the agent cannot propose the spare without
  first looking at keeping it.
- **Listening to the human:** a rejected plan is refused if the agent offers it again.
- **A step budget:** every result says `steps_left`.
- **Fallback:** a timeout, three invalid steps, or no decision within 8 steps → the
  optimizer's best plan that the human has not rejected, labelled **Calculated fallback ·
  rule-based · not AI**. It is never applied without a human.

## Measured on the ZGX Nano (2026-11-13)

`scripts/agent_check.py` replays 11 whole shifts through the real service code against the
live model: the scheduled story plus a visitor event (each bridge closure, the downtown
jam, both rush orders, a breakdown of each truck), with a simulated human who approves
each proposal.

- **Outcome:** in every shift the agent matched the deterministic optimizer's on-time
  count.
- **Reliability:** 0 fallbacks and 0 guardrail rejections across 31 investigations.
- **Speed:** model steps median 0.91 s (p95 1.36 s); investigations median 2.9 s, slowest
  5.9 s.

Run it after any change to the prompt, the tools, the scenario, Ollama or the model.
`--quick` covers 4 stories in about a minute.

## API

| Route | |
|---|---|
| `GET /api/scenario` | Map, roads, menu |
| `GET /api/state` | Trucks (timelines), stops, conditions, KPIs, the agent's state and proposal |
| `GET /api/feed?after=N` | The agent's feed since item N; `epoch` changes on reset |
| `POST /api/event {revision, id, truck?}` | A visitor event from the menu |
| `POST /api/decision {revision, plan_id, verdict}` | `approve`, `reject` or `keep` |
| `POST /api/autonomy {enabled}` | Turn automatic fixes on or off |
| `POST /api/reset` | A new shift; older revisions go stale |
| `GET /api/status` | Local AI state and the network probe |
| `GET /api/presenter` | Everything the presenter view shows |
| `GET /api/metrics`, `/api/health` | The chrome's token meter; the container healthcheck |

A request with an old revision gets **409 plus the current state**, and the page resyncs.

## At the booth

- **Presenter view:** `http://<device>:8099/presenter`, for a laptop and never the booth
  screen. It shows the model and whether its endpoint is loopback, each step's raw model
  output, its validation result and the simulation's reply, the exact opening prompt, the
  network probe and recent events.
- **Network badge:** says "External network disconnected" only while a TCP probe to three
  IP literals fails, and always shows the time of the last check.
- **Attract loop:** a finished shift stays up for 40 s after it ends and then restarts. An
  unanswered decision card resets after 3 min. Both are measured from when that screen
  appeared, not from the last touch. Press `R` to reset.
- **Screen sizes:** built for 1920×1080. It works at 1366×768, but the map gets small.

## Install and run

`install_plans.py["mission"]`:

1. `ollama pull qwen3.6:35b`. Nothing is downloaded if Grant Machine or Wildfire is
   already installed.
2. `ollama create mission-advisor -f Modelfile.mission` (8k context, `num_batch 256`; see
   KNOWN-ISSUES.md).
3. `docker compose build`.

Launch with `bash start.sh -d`. The scenario is bind-mounted read-only, so edits apply on
the next launch. There is no data download, and the page loads no external assets.

## Tests

- `tests/test_mission_sim.py`: the simulation and planner, including the tuned story,
  capacity, closures, conservation of cases, and two regressions found by the device check
- `tests/test_mission_agent.py`: the agent loop, trust boundary, guardrails and fallback,
  against a scripted mock model
- `tests/test_mission_demo.py`: suite invariants, the HTTP contract, and two whole shifts
  end to end (auto-fix, then approval; rejection, then a new proposal)

## Not done (parked)

- An unplugged rehearsal of the network badge
- A recording of a shift
- A presenter script and a recovery guide
