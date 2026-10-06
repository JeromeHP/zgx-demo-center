# Port-of-Entry Vehicle Inspection Analyst

VLM-powered damage triage for finished vehicles offloaded from RoRo carriers at a port of
entry. One photo in, one structured inspection report out, with a recommended terminal
disposition: release, touch-up, body-shop hold, carrier claim, or reject.

Demo Center id **`vehicle`** · port **8097** · `mistral-small3.2` (24B, vision) via host Ollama.
Branded for **Stellantis**.

> **Compliance by Architecture:** imagery, inference and inspector output stay on the
> device. Zero cloud dependency.

## Origin

Vendored from [curtburk/automotive-vehicle-inspection-demo](https://github.com/curtburk/automotive-vehicle-inspection-demo)
@ `61f7c463679a28be084b164d2e786aaf6bbe5847` (Curtis Burkhalter). The Demo Center's rules
take precedence over upstream's wherever they disagree. What changed, and why:

| Upstream | Here | Why |
|---|---|---|
| vLLM in an NGC container, FP8 checkpoint, ~16 GB download | Thin `python:3.12-slim` client over host Ollama | NGC vLLM is NVIDIA-only, and a second vLLM cannot share the GPU with Maritime's. This is the Ballistics shape, so the demo runs on every hardware profile |
| Host port 8095, container port 8000, internal vLLM on 8090 | **8097**, bound directly under `network_mode: host` | 8095 is Grant Machine, 8000 is the shared Maritime/Pharmacy/PII port, and 8090 is Medical. Published ports would also bypass ufw (`tools/lockdown-tailnet.sh`) |
| `start.sh` prompts if :8091 is busy | No prompt | 8091 is Construction here, and the launcher runs `start.sh` through an SSE stream that a prompt would hang |
| Own header with HP chip, Google Fonts, "Powered by" a named device | Shared ZGX chrome (canonical HP logo, token and hardware meters), system fonts, device label from `/sysinfo` | `demos/ui/README.md`, the air-gap requirement, `scripts/audit_hardware_strings.sh` |
| Mercedes-Benz mark and 4 Mercedes samples | Stellantis mark; 31 openly licensed samples across all 14 Stellantis brands | Customer demo |
| `restart: unless-stopped`, bare `curl -f` healthcheck | `restart: "no"`, healthcheck greps `vehicle-inspection` | Maritime lessons: a crash loop hides the error, and a bare probe can be answered by another service |

**The port map lives in [`RUNBOOK.md`](../../RUNBOOK.md), not here.** `tests/test_port_map.py`
fails if the launcher, `install_plans.py` and the RUNBOOK disagree.

## Model: `mistral-small3.2`

A 24B vision model (Q4_K_M, ~15 GB in Ollama), run at **temperature 0**. Measured on
this box against the 31 bundled samples, each inspected twice:

| | `qwen3-vl:8b-instruct` | `mistral-small3.2` |
|---|---|---|
| Verdicts that changed between identical runs | 2 of 31 | **0 of 31** |
| Damage photos graded MAJOR or CRITICAL | 17 of 17 | 17 of 17 |
| Time per inspection | ~6 s | ~14 s |

It also guesses less about identity: on a photo where the badge is not visible it says
"make and model not identifiable" rather than naming the wrong car. It still misnames two
clean cars: the Lancia Ypsilon as a Fiat 500X and the Grecale as a Levante.

Rules this demo depends on, learned the hard way:

- **A non-thinking model only.** Ollama's `qwen3-vl:8b` is the thinking variant, and on
  Ollama 0.34 no flag stopped it (`reasoning_effort: "none"`, `think: false` on `/v1` or
  `/api/chat`). The reasoning ate the token budget and every report came back empty.
- **Temperature 0** (`INFERENCE_TEMPERATURE`). Upstream used 0.3, and the same showroom-clean
  photo came back NONE on one run and MAJOR on the next.
- **It over-reads reflections as damage.** Glossy dark paint and busy reflections draw
  "light scuffs" on cars that are clean. The bundled clean photos were chosen because they
  read clean on two consecutive runs. A black Grand Cherokee, a white C5 Aircross, a DS 7 and
  two Astras were swapped out for reading MINOR or MODERATE. Expect this with a customer's
  own photos. See `KNOWN-ISSUES.md`.

## Run

From the launcher: **Install** (pulls the model and builds the image), then **Load Demo**.
By hand:

```bash
ollama pull mistral-small3.2
cd ~/demos/automotive-vehicle-inspection
docker compose build
./start.sh -d                  # http://<host>:8097
docker compose down            # stop
```

`frontend/` and `sample-images/` are bind-mounted read-only, so HTML edits and new samples
take effect after a hard refresh. Backend changes need `docker compose up -d --build`.

## Endpoints

- `GET  /` serves the frontend.
- `GET  /api/health` returns `service`, `status` (`healthy` only when Ollama answers **and**
  the model is pulled), `model` and `inference_engine`.
- `GET  /api/metrics` returns session token totals for the shared chrome.
- `POST /api/inspect` takes a multipart form: `image`, `port`, `vessel`, `vin`.
- `POST /api/inspect_sample` takes a form: `sample` (a filename in `sample-images/`), `port`,
  `vessel`, `vin`.

## Samples

`sample-images/` holds **31 photos covering all 14 Stellantis brands**: Abarth, Alfa Romeo,
Chrysler, Citroën, Dodge, DS, Fiat, Jeep, Lancia, Maserati, Opel, Peugeot, Ram and Vauxhall.

- **14 clean photos**, one current model per brand.
- **17 damage photos** across 12 brands. Alfa Romeo and DS have none: no freely licensed
  photo of a damaged one could be verified.

The gallery filters by brand and by clean or damaged. It is built from
`sample-images/samples.json`, so adding a photo means adding a file and a manifest entry.

All photos come from Wikimedia Commons and Flickr (via Openverse) under CC BY or CC BY-SA,
and all were resized to 1024 px. Those licences **require attribution**, so the demo shows
each photo's author, licence and source when it is selected, and
`sample-images/CREDITS.md` lists them all. Every make and model was checked by eye against
the photo, not taken from titles or tags. Several tags were wrong, for example a Chevrolet
Aveo tagged "Citroën C3", so do the same for any photo you add.

**Known gaps.** The damage photos are mostly older vehicles and mostly MAJOR or CRITICAL.
Freely licensed photos of *minor* damage on a verifiable Stellantis car (light scratches,
scuffs, door dings) essentially do not exist. The TOUCH_UP path therefore has no bundled
example. Photos from a Stellantis yard or fleet would fill this gap, and would also be
better demo material than anything public.

## Swapping the OEM

1. Put the customer's approved mark at `frontend/oem-logo.png`. The page hides the slot when
   the file is absent; it never shows a placeholder.
2. Change the `alt="Stellantis"` text on that `<img>` in `frontend/index.html`.
3. Replace the photos in `sample-images/` and rewrite `samples.json` and `CREDITS.md` to
   match.

The prompt is brand-neutral. Its `VEHICLE_TYPE` example is a format
(`<make> <model> <body style>, <color>`), not a named car, so the model does not label
every vehicle as one brand.

## Prompt notes (from upstream's `tasks/lessons.md`)

`INSPECTION_PROMPT` in `backend/main.py` carries three load-bearing rules:

1. **Each severity tier lists explicit examples**, including "ANY cracked or broken lighting
   assembly" under MAJOR. Without them, the model called out a cracked headlight and still
   graded it MODERATE.
2. **A `SEVERITY ASSIGNMENT RULES` block makes the rubric a hard floor:** a finding that
   matches tier X means severity is at least X, and a single severe finding outranks many
   minor ones.
3. **CRITICAL uses photo-visible anchors** (crumpled sheet metal, a deformed bumper, more
   than 25% of the area, 3+ panels from one impact) and causal language ("consistent with
   impact"). Upstream's first version used invisible ones ("cracked frame members") that a
   photo cannot show.

`INSPECTOR_SUMMARY` forbids boilerplate negative findings ("no broken glass observed").
VLMs append these by default, and they contradict the report above them.

The output is **labeled plain-text lines, not JSON**. That is more reliable for VLM output,
and `parse_vlm_output` tolerates drift in casing and line order.

## License

Apache 2.0 (upstream).
