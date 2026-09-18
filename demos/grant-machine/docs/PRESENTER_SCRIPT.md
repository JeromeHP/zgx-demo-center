# Presenter script

## Timing reality check -- read this first

This script was written as a 5-minute live talk track. Where you can run it live now depends
on the hardware:

**On the HP ZGX Nano (GB10): run it live.** Measured 2026-09-18, quick scope, 3 reps:
**median 189.9 s (~3.2 minutes)**, 3/3 completed, with the budget-over-cap, fringe-mismatch and
honest-prior-outcomes beats hitting 3/3 and the stale-letter beat 2/3
(`reports/e2e_baseline_nano.json`). That is inside the original under-6-minute design target,
so the talk track below works as written against a real run.

**On the ZBook (or comparable laptop APU): default to Replay mode.** A live quick-scope run
there takes ~15-22 minutes -- a real, measured, documented finding (`PROGRESS.md` Phase 10),
not a bug being ignored. A successful run is committed at
`data/replays/quick_zbook_20260917.jsonl`; select it in Replay mode and it plays back at a
natural pace with the amber "REPLAY -- recorded on..." banner visible throughout, so nobody is
misled about what they are watching.

The timings below apply to either -- a Nano live run, or the replay's pacing.

## Talk track

1. **0:00 Hook (30s).** "Grants offices are one or two people. This proposal is due in two
   weeks. Watch an AI agent do the first pass, entirely on this device."
2. **0:30 Start the quick-scope run** (on a Nano; elsewhere press play on the replay). Point to the trace:
   requirements loaded, budget check running.
3. **1:00 First catch.** The budget-over-cap and fringe-mismatch issues appear. "Deterministic
   checks. The agent didn't guess; it computed."
4. **1:30 The unplug** (live runs only -- skip for replay, since a replay makes no network
   calls regardless). Disconnect Wi-Fi. Point to the red "Internet: OFFLINE" pill and the agent
   still working. "Your proposal vault, budgets, and reviewer comments never leave this box."
5. **2:15 The agent at work.** Searches, reads, drafts. Show one citation chip opening the
   source drawer with the actual cited document text.
6. **3:00 Self-review.** The v1 score fails, the must-fix list appears, v2 revises. "An agent
   that checks its own work, with guardrails the harness enforces, not just the prompt."
7. **3:45 Honesty moment.** Results from Prior Support reports 84 completers against a target
   of 120, with the documented reasons (pandemic-era enrollment declines, an instructor
   vacancy). "It won't spin your outcomes."
8. **4:15 The meter.** Token count: "An agent used tens of thousands of tokens for one
   section. That's where per-token cloud bills grow, and why flat-cost local compute matters."
   (Cost equivalent only shows if `demo.cloud_pricing` is configured -- otherwise say so rather
   than making up a number.)
9. **4:40 Close.** Summary card, packet download. "Everything here is a draft for your grants
   director. Imagine this for every proposal, every month."

## Pre-show checklist

- [ ] Model server healthy: `curl -s http://127.0.0.1:<port>/health` returns `{"status":"ok"}`
- [ ] App healthy: `curl -s http://localhost:8095/api/health` shows `"llm": "ok"`
- [ ] `scripts/endpoint_check.py` passed today (or recently) against this model server
- [ ] Wi-Fi disconnect/reconnect tested once before the audience arrives
- [ ] The replay is loaded and selectable in the Replay dropdown
- [ ] `config/local.yaml`'s `demo.device_label` is set to something audience-appropriate

## Recovery lines (live runs only)

- If it's taking a while at any point: "While it thinks, let's look at the compliance matrix
  it's already built" -- switch to the Compliance tab and narrate what's there so far.
- If a section needs a second revision: "This is the harness doing its job -- it won't accept
  a draft that doesn't cite its sources correctly."
- **When to switch to replay:** if you're more than ~2 minutes into a live run with no visible
  progress in the trace panel, say "let me show you a completed run instead" out loud, click
  Reset, and switch to Replay mode. Don't let a stalled live demo run in silence.

## Kiosk / Explore mode (unstaffed booth)

Explore mode accepts an uploaded solicitation (PDF/HTML/Markdown) from booth visitors. Session
uploads live under `runtime/sessions/` and are wiped by Reset. For an unstaffed kiosk:
- Set the scope to Quick by default (shorter, though still not sub-6-minutes on this hardware
  -- consider defaulting a kiosk to Replay mode entirely, with Explore available as an
  opt-in "try your own document" button rather than the default state)
- A visitor's uploaded document never touches the committed vault or leaves the device
- Reset between visitors to clear session state
