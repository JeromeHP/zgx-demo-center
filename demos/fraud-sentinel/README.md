# Fraud Sentinel — Private Pattern Detection

Financial-sector fraud analysis: classic data science with a fresh AI interface. One control room, one model, entirely on-device.

## What it does

The left rail shows live pattern clusters — velocity bursts, merchant hopping, device–geo mismatches, cross-account rings — scored by deterministic rules (velocity, MCC deviation, amount banding) plus an unsupervised anomaly model. The analyst opens one: the AI summarizes the pattern in one sentence, the contributing features are shown tokenized (investigator view) or fully revealed under a gated audit action, and the analyst clicks Approve or Block.

The beat is the tension: a high anomaly score that *looks* like fraud, then a benign explanation (travel notice + recurring subscription) surfaces, so the human must decide. One "mark false positive" button visibly nudges the threshold — the system is alive, not static.

## Privacy, on screen

Investigator view: hashed/tokenized features (merchant, amount band, device fingerprint, geo radius) — no PAN, no name, no exact address. Audit view: full detail, unlocked only after a reviewer action; every reveal and toggle is logged on screen. Entity links (shared device/IP/beneficiary across accounts) surface rings without exposing raw PII.

## Data

Synthetic transaction stream, labelled synthetic. Planted attack patterns injectable on demand for repeatable demos. Nothing real, nothing private.

## Stack

Native FastAPI + SSE + Ollama `qwen3.6:35b` (host 11434). Air-gap: no cloud, no commercial search. Port 8091.

## Launch

```bash
bash ~/demos/fraud-sentinel/start_demo_8091.sh
# open http://<nano-ip>:8091
```

Requires Ollama running with `qwen3.6:35b` pulled; the zgx conda env with the runtime deps (installed by the Demo Center installer).
