# Spectrum Duel — AI Electronic Warfare

**HP ZGX Nano (GB10) · native, no Docker · port 8089**

A synthetic X-band engagement in which two AI agents fight over the spectrum. A
**jammer** picks its technique and target frequency; a **TensorRT FP16 CNN**
classifies that technique off the live waterfall; a **defender** picks its
countermeasure from the classifier's verdict alone. `llama3.1:70b` writes the EW
officer's brief over the top.

It runs autonomously so it stays alive on an unattended table, and a rep can
escalate it live with the operator buttons.

## What you are looking at

The screen leads with **the loop**, not with the spectrum:

```
① ATTACK  →  ② SENSE  →  ③ DECIDE  →  ④ RESULT
what the      the 64×64    the counter   did the
jammer did    tile + the   chosen from   datalink
              verdict      the verdict   survive
```

Each stage lights as it fires, and a plain-language strip underneath narrates
what just happened ("Jammer up — a repeater copying our signal at 9.5 GHz" →
"Network read it as a repeater in 0.28 ms" → "Changing our waveform so the copy
stops matching — correct counter"). Nobody needs to be told how to read it.

The waterfall sits below that, and it **labels its own features** — your link in
cyan, the threat in red, a DRFM replica in orange, with a caption naming what
each one is. It earns its place as the *evidence* that the classification is
real rather than a random label generator, but it is no longer the thing you
have to decode before the demo means anything.

The thumbnail in stage ② is the literal 64×64 tile handed to the network,
shipped from the server — not a downscale of the display, which would drop a
3-bin spot tone and make the claim false.

**The most valuable panel is "Last Misread."** When the network names a threat
wrongly, the counter it picks is wrong and the link drops. That moment is frozen
— the tile it got wrong, what it said, what it should have said, and what the
mistake cost in seconds and Mbps — instead of scrolling past in three seconds.

## Why it needs a Nano

Three AI workloads run concurrently on one disconnected box:

| Workload | Where | Cost |
|---|---|---|
| 5-class jam classifier | TensorRT FP16 on GB10 | ~0.03 ms / tile |
| Jammer + defender policies | numpy, CPU | microseconds |
| EW officer brief | llama3.1:70b via Ollama | ~42 GB resident |

Plus live GPU telemetry from `nvidia-smi` / `pynvml`.

## What is real and what is simulated

The demo is explicit about this — turn on **Annotation Mode** in the header and
hover anything; every tooltip carries a green `REAL — measured on this device`
or amber `SIMULATED — synthetic RF` badge.

- **Simulated**: the RF physics, the emitters, the engagement geometry. All
  numpy, all on CPU.
- **Real**: the waveform classification (a genuine CNN, genuinely on the GPU),
  the LLM briefs, the inference latency, and the GPU telemetry.

## The classifier is load-bearing

The defender **never sees ground truth** — it reads only the CNN's output. Each
jam class has exactly one cheap right answer:

| Threat | Counter | Why |
|---|---|---|
| `BARRAGE` | Burn-through | Brute force answers brute force; no waveform trick helps |
| `SPOT` | Frequency agility | Hop out from under the tone faster than it can re-aim |
| `SWEPT` | Adaptive null / blanking | Blank each pass before it saturates the front end |
| `DRFM` | Waveform change | A coherent replica can only be beaten by changing shape |
| `CLEAR` | Hold | Nothing to counter — don't burn agility for free |

So a misclassification produces a genuinely wrong countermeasure and the link
pays for it, live and visibly. That is the most instructive moment in the demo,
and it happens on its own every few engagements — usually in the ~3 s after the
jammer switches, while the classifier's 64-row tile still straddles two
techniques.

That table is not asserted, it is **derived from the physics**. Re-derive it:

```bash
$HOME/miniforge3/envs/zgx/bin/python3 tools/counter_matrix.py
```

It measures link uptime for every (technique × countermeasure) pair and fails if
any disagrees with `COUNTER_FOR` in `ew_engine.py`. If you change the RF model,
run this, then retrain.

## The model — trained on this box, at install, in about a minute

There is no PyTorch in the `zgx` env, no ONNX, and `*.trt`/`models/` are
gitignored, so nothing can be shipped pre-built. `ew_train.py` therefore:

1. generates synthetic spectrograms from `ew_engine.py` — the *same* code that
   drives the live demo, so train and serve distributions cannot drift;
2. trains a small CNN in **pure numpy** (im2col convolutions, hand-written
   backprop, Adam) — 1–3 min depending on load;
3. hands the weights straight to the **TensorRT network-definition API** and
   serializes an FP16 engine — ~2 s.

Because the build runs under the same env python as the runtime,
build-TRT == runtime-TRT by construction. It is idempotent: an engine that still
deserializes under the current TensorRT is kept and the step exits immediately.

Typical result: **~93% test accuracy**, 5×5 confusion matrix printed at install.
Deliberately not 99% — jammer range varies, so distant emitters are genuinely
hard, and a classifier that is never wrong both reads as fake and removes the
demo's best moment.

## It never dies on stage

Three tiers, and the active one is always shown in the header:

| Tier | When | Shown as |
|---|---|---|
| `tensorrt-fp16` | engine loads, CUDA OK | TensorRT FP16 · GPU |
| `numpy-cpu` | no engine / no GPU, weights present | CPU fallback · numpy |
| `heuristic` | weights missing too | DEGRADED · heuristic |

Force a tier to demo it: `EW_FORCE_CPU=1`, or `EW_ENGINE_PATH=/nonexistent`.
If Ollama is unreachable the briefs fall back to a canned template and the duel
keeps running.

## Files

```
ew_engine.py          RF synthesis, SINR, both agents   (single source of truth)
ew_infer.py           classifier facade + 3 fallback tiers
ew_train.py           INSTALL-TIME: numpy training + TRT engine build
ew_demo.py            FastAPI app, sim thread, WebSockets, brief streaming
ew_demo.html          self-contained frontend (no CDN, no chart library)
ew_hw.py              GPU telemetry (verbatim copy of ai-vision/vision_hw.py)
tools/counter_matrix.py   re-derives the counter table from the physics
start_demo_8089.sh    launcher
models/               generated at install — gitignored
```

## Run it

```bash
bash ~/demos/ew-spectrum-duel/start_demo_8089.sh
curl -s localhost:8089/api/classifier          # active tier, latency, TRT version
tail -f ~/demos/logs/ew_spectrum_demo.log
```

Endpoints: `GET /`, `WS /ws/spectrum` (binary waterfall rows, ~5 KB/s),
`WS /ws/state` (JSON @10 Hz, ~30 KB/s — carries state, narration, the live
classifier tile at 2 Hz, and the misread card when one is captured),
`POST /api/scenario/{drfm|barrage|second_emitter|reset|autonomy}`,
`GET /api/status`, `GET /api/classifier`, `GET /api/events`.

Environment: `EW_PORT` (8089), `EW_OLLAMA_MODEL` (llama3.1:70b),
`EW_FORCE_CPU`, `EW_ENGINE_PATH`.
