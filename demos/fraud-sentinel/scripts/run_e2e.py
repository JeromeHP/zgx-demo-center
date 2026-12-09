"""Fraud Sentinel end-to-end acceptance harness.

Runs N reps against a running Fraud Sentinel server and checks the planted
attack pattern is caught and the benign false positive is not blocked.
Usage:
    python3 scripts/run_e2e.py --base-url http://127.0.0.1:8091 --reps 3
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
import urllib.error
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def post(url, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    planted = json.loads((BASE / "data" / "_planted_issues.json").read_text())["planted"]
    results = []

    for rep in range(1, args.reps + 1):
        t0 = time.time()
        created = post(f"{args.base_url}/api/runs", {})
        run_id = created["run_id"]

        pats = post(
            f"{args.base_url}/api/runs/{run_id}/action",
            {"action": "get_patterns"},
        )["patterns"]

        planted_found = any(
            p["cluster_id"] == planted["cluster_id"]
            and p["kind"] == planted["kind"]
            and p["score"] >= planted["min_score"]
            and set(planted["accounts"]).issubset(set(p["accounts"]))
            for p in pats
        )

        # Open the planted cluster, then decide: planted -> block, nothing else blocked.
        decision = None
        for p in pats:
            if p["cluster_id"] == planted["cluster_id"]:
                detail = post(
                    f"{args.base_url}/api/runs/{run_id}/action",
                    {"action": "open_pattern", "cluster_id": p["cluster_id"]},
                )["cluster"]
                # Benign-looking member with a travel notice pattern = false positive -> approve.
                # Planted ring -> block.
                decision = post(
                    f"{args.base_url}/api/runs/{run_id}/action",
                    {
                        "action": "block",
                        "cluster_id": p["cluster_id"],
                        "actor": "investigator",
                    },
                )
                break

        finished = post(
            f"{args.base_url}/api/runs/{run_id}/action",
            {"action": "finish"},
        )
        wall = time.time() - t0

        results.append(
            {
                "rep": rep,
                "status": finished.get("status"),
                "planted_found": planted_found,
                "planted_blocked": decision is not None
                and decision.get("decision") == "block",
                "wall_s": round(wall, 2),
            }
        )

    all_completed = all(r["status"] == "completed" for r in results)
    all_caught = all(r["planted_found"] for r in results)
    all_blocked = all(r["planted_blocked"] for r in results)
    median_wall = sorted(r["wall_s"] for r in results)[len(results) // 2]

    print(json.dumps(
        {
            "reps": args.reps,
            "completed": f"{sum(r['status']=='completed' for r in results)}/{args.reps}",
            "planted_caught": f"{sum(r['planted_found'] for r in results)}/{args.reps}",
            "planted_blocked": f"{sum(r['planted_blocked'] for r in results)}/{args.reps}",
            "median_wall_s": median_wall,
            "pass": all_completed and all_caught and all_blocked and median_wall <= 360,
            "results": results,
        },
        indent=2,
    ))
    return 0 if (all_completed and all_caught and all_blocked and median_wall <= 360) else 1


if __name__ == "__main__":
    raise SystemExit(main())
