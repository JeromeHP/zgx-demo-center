"""External-network reachability, checked — not assumed (spec §9).

The page may say "External network disconnected" only while this probe has
just failed to reach EVERY target. It always shows when it last checked; it
never implies continuous monitoring beyond that.

The probe is a bare TCP connect to IP literals (no DNS, no payload): the only
traffic this demo ever sends off the box, and it says so in the presenter
view. Targets come from MISSION_PROBE_TARGETS; MISSION_PROBE=off disables it,
and the page then says "not checked".
"""

from __future__ import annotations

import asyncio
import os
import time

DEFAULT_TARGETS = "1.1.1.1:443,8.8.8.8:53,9.9.9.9:443"


def _targets() -> list[tuple[str, int]]:
    out = []
    for t in os.environ.get("MISSION_PROBE_TARGETS", DEFAULT_TARGETS).split(","):
        host, _, port = t.strip().rpartition(":")
        if host and port.isdigit():
            out.append((host, int(port)))
    return out


class NetProbe:
    def __init__(self, interval_s: float = 10.0, timeout_s: float = 1.5):
        self.enabled = os.environ.get("MISSION_PROBE", "on").lower() != "off"
        self.targets = _targets()
        self.interval_s, self.timeout_s = interval_s, timeout_s
        self.state = {"external": "not_checked" if not self.enabled else "checking",
                      "checked_at": None, "results": [], "enabled": self.enabled,
                      "method": "TCP connect to IP literals, no DNS, no payload"}

    async def _one(self, host: str, port: int) -> dict:
        t0 = time.monotonic()
        try:
            _, w = await asyncio.wait_for(asyncio.open_connection(host, port), self.timeout_s)
            w.close()
            return {"target": f"{host}:{port}", "ok": True, "ms": round((time.monotonic() - t0) * 1000)}
        except Exception as e:  # noqa: BLE001
            return {"target": f"{host}:{port}", "ok": False, "error": type(e).__name__}

    async def check(self) -> dict:
        if not self.enabled or not self.targets:
            return self.state
        results = await asyncio.gather(*(self._one(h, p) for h, p in self.targets))
        self.state = self.state | {
            "external": "reachable" if any(r["ok"] for r in results) else "unreachable",
            "checked_at": time.time(), "results": results}
        return self.state

    async def run(self) -> None:
        while True:
            await self.check()
            await asyncio.sleep(self.interval_s)
