# Fraud Sentinel — build plan

Demo key: `fraud` | Dir: `fraud-sentinel` | Port: 8091 | Stack: native FastAPI + SSE + Ollama `qwen3.6:35b` on host 11434 | Air-gap, no cloud.

## The story (one screen, 90 seconds)

A fraud analyst opens the Sentinel. The left rail lists live pattern clusters, not isolated transactions: "three accounts, one device fingerprint, new payees, all under the reporting threshold, in 11 minutes." The analyst clicks one. The right rail shows the AI's one-sentence read, the contributing features (tokenized for the investigator), the privacy toggle, and an Approve / Block button. The demo's beat: a high anomaly score that looks like fraud, then a benign explanation surfaces (travel notice + recurring subscription), so the human must decide. Tension, not a verdict.

## What makes it a ZGX demo

- Classic DS does detection (velocity, MCC deviation, amount banding, unsupervised anomaly); the AI interface does explanation, triage and the human decision.
- Privacy is a feature, not a footnote: investigator view = hashed/tokenized features; audit view = full detail, gated behind a reviewer action, and every toggle is logged on screen.
- Entity links surface rings (shared device/IP/beneficiary across accounts) without exposing raw PII.
- One "mark false positive" button that visibly nudges the threshold — the system is alive, not static.
- Synthetic transaction stream, labelled synthetic; the demo can inject a clear attack pattern on demand.

## Phases (Grant Machine cadence, ~2 weeks)

**Phase 0 — Scaffold & preflight.** `uv init --app --python 3.12`, `app/`, `config/`, `tests/`, `start_demo_8091.sh`, `pyproject.toml`. One active run at a time, `GET /api/health`. Preflight: zgx env present, Ollama on 11434 with `qwen3.6:35b`, port 8091 free.

**Phase 1 — Config + LLM client.** pydantic `Settings` (extra="forbid"), `GM_<SECTION>__<KEY>` env overrides, `LLMClient` handling `reasoning`/`reasoning_content` (Ollama vs llama.cpp), `thinking_control=reasoning_effort` required on Ollama. Fake LLM server for tests.

**Phase 2 — Detection core (no model needed).** `app/detector.py`: velocity rules, MCC deviation, amount banding, unsupervised anomaly score, entity-linker (shared device/IP/beneficiary → clusters). Deterministic, unit-tested. `data/generate_stream.py` produces labelled synthetic transactions; planted attack pattern injectable on demand.

**Phase 3 — Privacy boundary.** `app/privacy.py`: tokenize/hash PII fields for investigator view; `reveal()` gated behind reviewer action; every reveal + toggle logged to `events.jsonl`. Investigator vs audit UI split.

**Phase 4 — Agent harness.** Orchestrator loop over tools: `get_patterns`, `open_pattern`, `set_privacy`, `flag_false_positive`, `approve`, `block`, `finish`. Run state persisted to `runtime/runs/<run_id>/state.json`. One active run, SSE events.

**Phase 5 — API + SSE.** FastAPI: `/api/health`, `/api/config/public`, `/api/runs`, `/api/runs/{id}/events`, `/api/runs/{id}/state`, `/api/runs/{id}/cancel`, `/api/runs/{id}/packet.md`, `/api/reset`. SSE replays `events_since`.

**Phase 6 — Presenter UI.** Single page: pattern list left, detail + AI explanation + privacy toggle + Approve/Block right. No CDN, no web fonts, no external URLs. Keyboard shortcuts. Replay banner.

**Phase 7 — Meters & replay.** Cost/human-baseline meters, `network_status` polling, `save_replay`/`play`. Committed replay of a clean run for live demos.

**Phase 8 — Live end-to-end.** `scripts/run_e2e.py` against `_planted_issues.json` (planted ring + benign false positive). Acceptance: completed 3/3, planted pattern caught, false positive not blocked, median wall time <= 6 min on ZGX Nano.

**Phase 9 — Audits + container.** `scripts/license_audit.sh`, `scripts/audit_portability.sh`, `docker/Dockerfile` + `compose.yaml` (native first; container optional).

**Phase 10 — Docs.** `README.md` (talk track + selling points + data sources), `docs/ARCHITECTURE.md`, `docs/PRESENTER_SCRIPT.md`, `DATA_SOURCES.md`.

## Integration surface (exact edits)

`demos/install_plans.py` — add a `fraud` entry (native, port 8091, `start_demo_8091.sh`, health `http://localhost:8091/api/health`, teardown `port_kill`, discovery `port_probe`, readiness files + ollama_model `qwen3.6:35b`). Install step: full runtime dep set into zgx env + endpoint_check E1–E12.

`demos/zgx-demo-launcher.html` — three spots:
1. Card HTML after the metro311 card (id 11): `data-demo="11"`, `id="cbadge-fraud"`, `onclick="loadAndOpen('fraud')"`, `id="card-btn-fraud"`.
2. Install-readiness block: `btn-fraud` → `startInstall('fraud')`, `ict-fraud` console.
3. `DEMO_KEY_BY_ID` → append `'fraud'`; `MEM_GB` → `fraud: 23`; `DOCKER_DEMOS` unchanged (native).

`demos/fraud-sentinel/start_demo_8091.sh` — modeled on grant's: fg uvicorn on 8091, `GM_LLM__BASE_URL=http://127.0.0.1:11434/v1`, `GM_LLM__MODEL=qwen3.6:35b`, `GM_LLM__THINKING_CONTROL=reasoning_effort`, device label from `zgx_hardware.py`.

## Acceptance (before merge)

- `uv run pytest -q` green (fake LLM server, no GPU).
- E1–E12 endpoint check passes 3/3 against Ollama.
- E2E: completed 3/3, planted ring caught, benign false positive approved, median wall time <= 360 s on Nano.
- Both audits exit 0; working tree clean.

## Status (2026-12-09)

**Built and verified on the ZGX Nano.** The demo used to load blank; it is now complete through Phase 8.
- Data: a deterministic generator (fixed seed + anchor) plants four distinct situations: mule ring, card testing, benign traveller, household noise. The committed data is pinned by a test.
- Detector: entity-link rings (union-find) plus per-account bursts. The noisy-OR score is built from named evidence, including a robust-z amount anomaly. Counter-evidence is reported separately.
- Privacy: enforced on the server. The audit view needs a named reviewer; reveals are one transaction at a time and persisted in run state; every step is logged.
- AI: a streamed brief from qwen3.6:35b (the old `LLMClient.chat()` raised `NotImplementedError`, so every "AI read" was canned text). The fallback is labelled rules-only. Tokens go to `/api/metrics`.
- The alert line moves +0.05 on each false positive.
- UI: rewritten on the shared ZGX chrome (`scripts/sync_ui.py`).
- Tests: 24 offline tests (`pytest tests -q`). `scripts/run_e2e.py --reps 3` passes 3/3 live (briefs ~1 s warm).

**Not done (Phases 7, 9 and 10, optional):** committed replay, cost meter, Dockerfile, license/portability audits, `docs/` set.
