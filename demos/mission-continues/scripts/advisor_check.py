#!/usr/bin/env python3
"""Device check: does the live advisor pick what the booth story needs, reliably?

Needs host Ollama with mission-advisor registered; not part of pytest. Run it
after any change to the prompt, the scenario's intents/chips, Ollama, or the model:

    $HOME/miniforge3/envs/zgx/bin/python demos/mission-continues/scripts/advisor_check.py          # ~1 min
    $HOME/miniforge3/envs/zgx/bin/python demos/mission-continues/scripts/advisor_check.py --full   # ~6 min

Why it sweeps: a borderline judgment can flip on an irrelevant input. On
2026-11-13 "preserve + medical" chose the reserve 60/60 times in a coarse sweep,
yet chose the detour every time at revision 7 with one particular closure time.
The fix was in the scenario (the medical report now says lateness at North is
not acceptable), and this sweep is what showed it held: 480/480.

Exit 0 if every expected pick held and no call fell back; 1 otherwise.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from advisor import Advisor  # noqa: E402
from sim import Mission  # noqa: E402

EXPECT = {
    ("ontime", ()): "reserve",
    ("ontime", ("medical",)): "reserve",
    ("ontime", ("storm",)): "reserve",
    ("ontime", ("medical", "storm")): "reserve",
    ("preserve", ()): "detour",
    ("preserve", ("medical",)): "reserve",     # the chip that flips the pick
    ("preserve", ("storm",)): "detour",
    ("preserve", ("medical", "storm")): "reserve",
}


async def main(full: bool) -> int:
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    adv = Advisor(url, os.environ.get("OLLAMA_MODEL", "mission-advisor"), timeout_s=30)
    waits = range(0, 30, 4) if full else (0, 14, 28)      # real seconds into the closure window
    revs = range(10) if full else (0, 6)                  # the revision appears in the prompt
    bad, lat = [], []
    for wait_s in waits:
        for rev_off in revs:
            t = [0.0]
            m = Mission(clock=lambda: t[0])
            t[0] = wait_s + 0.13
            m.revision += rev_off
            m.close_bridge(m.revision)
            adv.cache.clear()
            for (intent, chips), want in EXPECT.items():
                r = await adv.recommend(m, intent, list(chips))
                lat.append(r["latency_ms"] or 0)
                if r["source"] != "model" or r["candidate"] != want:
                    bad.append(f"wait {wait_s}s rev {m.revision} {intent}+{'+'.join(chips) or '-'}: "
                               f"{r['source']} {r['candidate']} (want {want}) | {r['validation']} | {r['reason']}")
    await adv.aclose()
    n = len(lat)
    lat.sort()
    print(f"{n} recommendations · {n - len(bad)} as expected · latency median {lat[n // 2]} ms, "
          f"p95 {lat[int(n * 0.95) - 1]} ms, max {lat[-1]} ms")
    for b in bad:
        print("  FAIL", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main("--full" in sys.argv)))
