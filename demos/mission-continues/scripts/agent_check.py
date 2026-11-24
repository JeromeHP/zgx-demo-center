#!/usr/bin/env python3
"""Device check: does the live AI dispatcher run a shift well, reliably?

Needs host Ollama with mission-advisor registered; not part of pytest. Replays
whole shifts through the real service code (watcher, agent, decisions) with a
simulated clock, minute by minute: the scheduled story plus one visitor event
at a time, with a simulated human who approves whatever the agent proposes.
Each shift is compared with the deterministic planner running the same story.

    $HOME/miniforge3/envs/zgx/bin/python demos/mission-continues/scripts/agent_check.py           # ~3 min
    $HOME/miniforge3/envs/zgx/bin/python demos/mission-continues/scripts/agent_check.py --quick   # ~1 min

Fails (exit 1) if any episode falls back, or any shift ends with fewer on-time
deliveries than the deterministic planner managed on the same story. Run it
after changing the prompt, the tools, the scenario, Ollama or the model.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["MISSION_BACKGROUND"] = "off"
DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO / "backend"))

from planner import Planner  # noqa: E402
from sim import Mission, load_scenario  # noqa: E402

SC = load_scenario()
MENU = {e["id"]: e for e in SC["menu"]}
# (label, [(sim minute, menu id, truck)]) -- the scheduled jam and breakdown always run too.
STORIES = [
    ("scheduled only", []),
    ("central bridge 3", [(3, "close_central", None)]),
    ("central bridge 8", [(8, "close_central", None)]),
    ("north bridge 6", [(6, "close_north", None)]),
    ("south bridge 10", [(10, "close_south", None)]),
    ("downtown jam 4", [(4, "jam_downtown", None)]),
    ("rush station 15", [(15, "rush_station", None)]),
    ("rush city hall 8", [(8, "rush_cityhall", None)]),
    ("breakdown T1 10", [(10, "breakdown", "T1")]),
    ("breakdown T2 18", [(18, "breakdown", "T2")]),
    ("breakdown T3 20", [(20, "breakdown", "T3")]),
]
QUICK = {"scheduled only", "central bridge 8", "rush city hall 8", "breakdown T3 20"}


def load_main():
    spec = importlib.util.spec_from_file_location("mission_main", DEMO / "backend" / "main.py")
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    return main


async def shift(main, story) -> dict:
    wall = [1000.0]
    m = Mission(clock=lambda: wall[0])
    main.app.state.mission = m
    main.app.state.ops = ops = main.Ops(m)
    goto = lambda t: wall.__setitem__(0, wall[0] + (t - m.sim_now()) / m.rate)
    events = sorted(story)
    eps, lat_steps, lat_eps = 0, [], []
    for minute in range(0, 120):
        for at, eid, truck in [e for e in events if int(e[0]) == minute]:
            if ops.state == "watching":
                await main.event(main.Event(revision=m.revision, id=eid, truck=truck))
        goto(minute + 0.5)
        for _ in range(4):
            if ops.state == "finished":
                break
            t0 = time.monotonic()
            await main.tick()
            if ops.task and not ops.task.done():
                eps += 1
                await ops.task
                lat_eps.append(time.monotonic() - t0)
            if ops.state == "awaiting":
                st = main.snapshot()
                await main.decision(main.Decision(revision=st["revision"],
                                                  plan_id=st["agent"]["proposal"]["plan"]["id"], verdict="approve"))
        if ops.state == "finished":
            break
    feed = list(ops.feed)
    lat_steps = [f["ms"] for f in feed if f["type"] in ("step", "applied") and "ms" in f]
    return {"kpis": main.snapshot()["kpis"], "episodes": eps,
            "fallbacks": sum(f["type"] == "fallback" for f in feed),
            "guardrails": sum(f["type"] == "rejected_step" for f in feed),
            "boundaries": sum(f["type"] == "boundary" for f in feed),
            "steps": lat_steps, "episode_s": lat_eps}


def baseline(story) -> dict:
    """The same story with the deterministic planner deciding everything."""
    wall = [1000.0]
    m = Mission(clock=lambda: wall[0])
    goto = lambda t: wall.__setitem__(0, wall[0] + (t - m.sim_now()) / m.rate)
    for minute in range(0, 120):
        for at, eid, truck in [e for e in story if int(e[0]) == minute]:
            ev = dict(MENU[eid])
            if truck:
                ev["truck"] = truck
            try:
                m.apply_event(ev)
            except Exception:  # noqa: BLE001
                pass
        goto(minute + 0.5)
        m.expire_jams()
        for i, ev in m.due_scheduled():
            m.fired.add(i)
            m.apply_event(ev)
        if m.at_risk():
            p = Planner(m).greedy()
            if p:
                m.commit(p, m.revision)
    goto(300)
    return m.kpis()


async def run(quick: bool) -> int:
    main = load_main()
    await main.app.state.agent.warm()
    bad, all_steps, all_eps = [], [], []
    print(f"{'story':20} {'on time':>8} {'planner':>8} {'eps':>4} {'fb':>3} {'guard':>5} {'bound':>5} {'episode s':>10}")
    for label, story in STORIES:
        if quick and label not in QUICK:
            continue
        r = await shift(main, story)
        b = baseline(story)
        k = r["kpis"]
        all_steps += r["steps"]
        all_eps += r["episode_s"]
        eps = f"{max(r['episode_s']):.1f}" if r["episode_s"] else "-"
        print(f"{label:20} {k['on_time']:>4}/{k['total']:<3} {b['on_time']:>4}/{b['total']:<3} {r['episodes']:>4} "
              f"{r['fallbacks']:>3} {r['guardrails']:>5} {r['boundaries']:>5} {eps:>10}", flush=True)
        if r["fallbacks"]:
            bad.append(f"{label}: {r['fallbacks']} fallback(s)")
        if k["on_time"] < b["on_time"]:
            bad.append(f"{label}: {k['on_time']} on time vs the planner's {b['on_time']}")
    await main.app.state.agent.aclose()
    if all_steps:
        s = sorted(all_steps)
        print(f"\nper model step: median {statistics.median(s) / 1000:.2f} s, p95 {s[int(len(s) * .95) - 1] / 1000:.2f} s; "
              f"per episode: median {statistics.median(all_eps):.1f} s, max {max(all_eps):.1f} s")
    for b in bad:
        print("  FAIL", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run("--quick" in sys.argv)))
