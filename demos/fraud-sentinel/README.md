# Fraud Sentinel — Private Pattern Detection

A fraud analyst's control room over a labelled synthetic transaction stream: classic data science does the detection, a local model explains, and a person decides. Native FastAPI + SSE, `qwen3.6:35b` via host Ollama, port 8091. No cloud, no external URLs.

## What it shows

- **Patterns, not transactions.** The detector (`app/detector.py`) surfaces *clusters*:
  - **linked-account rings:** accounts joined by a shared device, network address or payee (union-find). One ring is one cluster however many links hold it together.
  - **single-account bursts:** many transactions on one card in minutes.
- **Explainable scoring.** Each cluster's score is a noisy-OR of named risk evidence:
  - velocity;
  - merchant-category deviation;
  - structuring just under the $10k reporting line;
  - new accounts and new devices;
  - card-not-present share;
  - foreign geography;
  - an **unsupervised amount anomaly**: a robust z-score (median / MAD) against that account's own history.
- **Counter-evidence, shown, not hidden.** A travel notice on file, a long-running subscription, chip-present charges. These are listed beside the score in green and are never folded into it. Weighing them is the analyst's job.
- **The model explains; it does not decide.** Opening a cluster streams a 2–3 sentence read from `qwen3.6:35b` (~1 s warm on a ZGX Nano, ~9 s on a cold model load). The model is shown tokenized evidence only. If the model is unreachable the panel says **"Rules-only summary: not AI-written"**. It never passes canned text off as AI.
- **Privacy is enforced on the server.**
  - Investigator view: tokens and amount bands only.
  - Audit view: needs a **named reviewer**, and then reveals **one transaction at a time**.
  - Every unlock, reveal and decision goes to the on-screen audit log, which the server writes (`runtime/events.jsonl`). Switching back to investigator re-tokenizes everything.
- **A system that learns from the analyst.** Approve / Block / False positive. A false positive raises the alert line by 0.05, live. Clusters below the line are dimmed as "logged, not alerted".

## Presenter walk-through (~90 seconds)

Four situations are planted in 903 synthetic transactions (`scripts/generate_stream.py`, deterministic):

| Cluster | Score | What to say | Click |
|---|---|---|---|
| **Mule ring:** 3 accounts, one device, network and payee | 0.89 | "Three accounts opened this week, one phone, six wires, each just under ten thousand dollars. That's structuring." Unlock **Audit view** as a reviewer, **Reveal** one row, show the log line. | **Block** |
| **Traveller:** 1 account, 8 transactions in 13 minutes | 0.78 | "This scores *higher* than the card testing: new phone, abroad, a hotel deposit 26 deviations above normal. But read the AI and the green column: a travel notice filed five days ago, and an eleven-month subscription." | **False positive.** The alert line goes from 0.50 to 0.55. |
| **Card testing:** 14 charges under $5 in 5 minutes | 0.74 | "Fourteen micro-charges at fourteen online merchants. Somebody is checking whether a stolen card works." | **Block** |
| **Household:** 2 accounts sharing a tablet | 0.53 | After the false positive it has dropped **below the line**: "the system adjusted to the analyst, and this one is now logged, not alerted." | — |

**Reset demo** (top right) starts a clean run. Reloading the page re-attaches to the run in progress.

## Run it

```bash
bash ~/demos/fraud-sentinel/start_demo_8091.sh      # or Load Demo in the launcher
# http://<nano>:8091
```

Needs Ollama with `qwen3.6:35b` and the zgx env (both installed by the Demo Center installer).

## Checks

```bash
cd ~/demos/fraud-sentinel
~/miniforge3/envs/zgx/bin/python -m pytest tests -q             # no model needed
~/miniforge3/envs/zgx/bin/python scripts/run_e2e.py --reps 3    # live: plays the walk-through, real model
python3 scripts/generate_stream.py                              # regenerate data (byte-identical; a test pins it)
```

`data/_planted_issues.json` is ground truth for the tests and the e2e harness. The detector never reads it.

## Data

All synthetic and labelled as such on screen: accounts, devices, IPs and merchants are invented. Nothing real, nothing private.
