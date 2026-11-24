"""Run every bundled sample through a live ISR Analyst and score it.

For each sample: one Auto run (is the domain routed correctly?) and, unless
the sample is a no-platform control, one run on its suggested profile (is the
platform named correctly?). Writes reports/eval_<UTC timestamp>.json and
prints a table. The numbers are what the README quotes -- regenerate them
after changing the model, a profile or a prompt.

    python3 scripts/eval_samples.py [--url http://localhost:8093]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def post(url: str, fields: dict) -> dict:
    boundary = uuid.uuid4().hex
    body = b"".join(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        for k, v in fields.items()) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def platform_ok(report: dict, expected: list[str]) -> bool:
    got = (report.get("platform") or "").lower()
    return any(e in got for e in expected)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8093")
    args = ap.parse_args()
    samples = json.loads((HERE / "sample-images" / "samples.json").read_text())["samples"]
    rows = []
    for s in samples:
        t0 = time.monotonic()
        auto = post(f"{args.url}/api/analyze", {"sample_id": s["id"], "profile": "auto"})
        routed = (auto.get("routing") or {}).get("domain")
        row = {"id": s["id"], "expected_domain": s["expected_domain"], "routed_domain": routed,
               "route_ok": routed == s["expected_domain"],
               "route_reason": (auto.get("routing") or {}).get("reason"),
               "auto_platform": auto.get("platform"),
               "auto_threat": (auto.get("threat") or {}).get("level"),
               "auto_threat_source": (auto.get("threat") or {}).get("source"),
               "auto_s": round(time.monotonic() - t0, 1)}
        if s["expected_domain"] != "none":
            t0 = time.monotonic()
            man = post(f"{args.url}/api/analyze", {"sample_id": s["id"], "profile": s["suggested_profile"]})
            row.update(profile=s["suggested_profile"], platform=man.get("platform"),
                       platform_ok=platform_ok(man, s["expected_platform"]),
                       threat=man["threat"]["level"], threat_source=man["threat"]["source"],
                       confidence=man["confidence"]["level"], manual_s=round(time.monotonic() - t0, 1))
        rows.append(row)
        print(f"{s['id']:26} route {row['routed_domain'] or '?':8} {'ok ' if row['route_ok'] else 'BAD'}"
              f"  platform {str(row.get('platform', '—'))[:34]:34} "
              f"{'' if 'platform_ok' not in row else ('ok' if row['platform_ok'] else 'MISS')}"
              f"  {row.get('threat', '')}/{row.get('threat_source', '')}", flush=True)
    scored = [r for r in rows if "platform_ok" in r]
    summary = {"routing_correct": sum(r["route_ok"] for r in rows), "routing_total": len(rows),
               "platform_correct": sum(r["platform_ok"] for r in scored), "platform_total": len(scored),
               "threat_raised_by_rules": sum(r.get("threat_source") == "rules" for r in scored)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = HERE / "reports" / f"eval_{stamp}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"when": stamp, "url": args.url, "summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary), "\n->", out.relative_to(HERE))
    return 0


if __name__ == "__main__":
    sys.exit(main())
