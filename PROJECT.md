# HP ZGX Demo Center — project source of truth

## Location
- Workspace: `/workspace/zgx-demo-center` (git repo, branches: master + remote `louisville-311`)
- Demo code lives under `demos/`; each demo is its own subdirectory.

## How it runs
- `install.sh` (bash bootstrap: Python 3.12, miniforge, `zgx` conda env, `~/demos` symlink) → hands off to `install.py` (Python orchestrator over `install_plans.py`). Idempotent, ~10 min warm.
- `run_demos.sh` starts the launcher UI (port 8085) and the install/launch API (port 8086). Individual demos launch from the UI via the :8086 API (`docker compose up`).
- The `~/demos` symlink → `~/zgx-demo-center/demos` is **required**: every demo and script hardcodes `$HOME/demos/<demo>/...`. `ensure_demos_link.sh` creates it; if the checkout moves, re-create the link.

## Canonical demo list (single source of truth = `demos/install_plans.py`)

| Key | Name | Dir | Port | On disk? | In install_plans? |
|-----|------|-----|------|----------|-------------------|
| pharmacy | Clinical Drug Interaction Analysis | healthcare-pharmacy-containerized-docker | 8000 | yes | yes |
| pii | PII Redaction Agent | pii-demo-containerized-docker | 8000 | yes | yes |
| isr | Multi-Domain ISR Analyst | defense-isr | 8093 | yes | yes |
| spectrum | Spectrum Duel — AI Electronic Warfare | ew-spectrum-duel | 8089 | yes | yes |
| pipeline | Pipeline Pulse — O&G AI Monitoring | pipeline-pulse | 8088 | yes | yes |
| vision | AI Vision — Real-Time Object Detection | ai-vision | 8094 | yes | yes |
| grant | Grant Machine — Agentic Grant Writing | grant-machine | 8095 | yes | yes |
| vehicle | Port-of-Entry Vehicle Inspection | automotive-vehicle-inspection | 8097 | yes | yes |
| wildfire | Wildfire History Atlas | wildfire-atlas | 8098 | yes | yes |
| metro311 | Louisville 311 Service Desk | louisville-311 | 8100 | yes | yes |
| fraud | Fraud Sentinel — Private Pattern Detection | fraud-sentinel | 8091 | yes | yes |

On disk there are 12 demo dirs: the 11 above are all in `install_plans.py`; `Robotic-medical-AI-assistant` (port 8090) is listed in `demos/README.md` but NOT in `install_plans.py`, and `KNOWN-ISSUES.md` marks it disabled/blocked pending a Reachy Mini.

Ports: pharmacy + pii share 8000 (only one runs at a time). Launcher 8085, install API 8086, SearXNG optional on 8096.

## Ollama model sharing (guarded pulls)
- `qwen3.6:35b` shared by Grant, PII, Wildfire, Metro311, Vision (alert briefs)
- `llama3.1:70b` shared by Pipeline, Spectrum
- Each container demo registers its own tagged model (vehicle-inspector, fire-analyst, medical-mixtral)
- Pulls are guarded: `ollama list | grep -q ... || ollama pull` — a bare pull on a box that already has the tag can swap the build under the other demos sharing it.

## Hardware profiles
- `demos/zgx_hardware.py` — detects `nvidia-cuda`, `amd-rocm`, or `cpu-only`; never raises, never fabricates (`"unknown"` rather than a guess).
- This box: ZGX Nano GB10 (aarch64, 121.6 GB). Also targets AMD Strix Halo (ROCm).
- Overrides: `ZGX_HW_PROFILE`, `ZGX_DEVICE_LABEL`, `VISION_BACKEND`.

## Environment rules
- **Do NOT rename or move the `zgx` conda env.** Native demos (Pipeline Pulse, AI Vision, Spectrum Duel) and PII/pharmacy downloaders launch via the absolute path `~/miniforge3/envs/zgx/bin/python3`. Renaming it once cost a full day.
- Headless / tailnet access: no monitor, no kiosk Chromium. Servers bind `0.0.0.0`; Ollama `:11434` is unauthenticated; the install API `:8086` lets anyone who reaches it start/stop/tear down demos. `tools/lockdown-tailnet.sh` restricts to the tailnet.

## Conventions / cruft (from `.gitignore`)
Generated/runtime files not source, safe to treat as unnecessary: `__pycache__/`, `*.pyc`, `.pytest_cache/`, `*.log`, `nohup.out`, `models/` and weight files (`*.gguf`, `*.onnx`, `*.trt`, …) — downloaded at install time, never committed.

Found on last scan: 14 cruft files (7 `.pyc`, 5 `.pytest_cache`, 2 `*.log`) across `demos/__pycache__`, `demos/tests/__pycache__`, `demos/.pytest_cache`, `demos/logs/`.

## Key docs
- `demos/README.md` — overview, architecture, demo table, prerequisites
- `KNOWN-ISSUES.md` — open bugs/gaps (severity: blocker / degrades-demo / cosmetic / latent; delete an entry when fixed)
- `RUNBOOK.md` — operations for this device
- `docs/HARDWARE_PROFILES.md` — NVIDIA vs AMD profiles

## How to use this file
Read it first each session to rebuild context. Update it when the kept/narrowed demo set changes, when demos are added/removed, or when ports/dirs change.