"""Fraud Sentinel end-to-end acceptance harness — plays the presenter's script live.

    python3 scripts/run_e2e.py --base-url http://127.0.0.1:8091 --reps 3

Per rep, against a running server (and a real model unless --allow-rules):
  1. reset, start a run; the detector must surface exactly the four planted
     situations in data/_planted_issues.json, matched by member transactions
  2. open each cluster; its AI brief must arrive, written by the model
  3. the investigator view must carry no raw account ids, merchants or places
  4. block the mule ring and the card testing; mark the traveller a false
     positive. The alert line must rise and the household cluster fall below it
  5. a reveal outside the audit view must be refused; inside it, logged

Exit 0 only when every rep passes. The ground-truth file is read by this harness
and the tests, never by the detector.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def call(base: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if payload is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {}


def one_rep(base: str, planted: dict, raw: dict, allow_rules: bool) -> dict:
    checks: dict[str, bool] = {}
    t0 = time.time()
    call(base, "/api/reset", {})
    _, created = call(base, "/api/runs", {})
    run = created["run_id"]
    act = lambda body: call(base, f"/api/runs/{run}/action", body)  # noqa: E731

    _, state = call(base, f"/api/runs/{run}/state")
    by_label: dict[str, str] = {}
    details: dict[str, dict] = {}
    for p in state["patterns"]:
        _, d = call(base, f"/api/runs/{run}/clusters/{p['cluster_id']}")
        details[p["cluster_id"]] = d
        ids = {m["txn_id"] for m in d["members"]}
        for label, truth in planted.items():
            if ids == set(truth["txns"]):
                by_label[label] = p["cluster_id"]
    checks["four_clusters_exact"] = len(state["patterns"]) == 4 and len(by_label) == 4
    if not checks["four_clusters_exact"]:
        return {"pass": False, "checks": checks, "wall_s": round(time.time() - t0, 1)}

    score = {p["cluster_id"]: p["score"] for p in state["patterns"]}
    A, B, C, D = (by_label[k] for k in ("A_mule_ring", "B_card_testing", "C_traveller", "D_household"))
    checks["ordering_A>C>B>D>=line"] = score[A] > score[C] > score[B] > score[D] >= state["threshold"]
    checks["traveller_has_counter_evidence"] = len(details[C]["mitigating"]) >= 2

    secrets = {v for t in raw.values() for v in (t["account_id"], t["merchant"], t["city"]) if v and v != "Online"}
    blob = json.dumps(details)
    checks["investigator_view_is_tokenized"] = not any(s in blob for s in secrets)

    brief_s, sources = [], []
    for cid in (A, C, B, D):
        t = time.time()
        act({"action": "open_pattern", "cluster_id": cid})
        brief = None
        while time.time() - t < 120:
            _, st = call(base, f"/api/runs/{run}/state")
            brief = st["briefs"].get(cid)
            if brief:
                break
            time.sleep(0.3)
        brief_s.append(round(time.time() - t, 1))
        sources.append(brief["source"] if brief else None)
    checks["briefs_written"] = all(sources)
    checks["briefs_by_model"] = allow_rules or all(s == "model" for s in sources)

    member = details[A]["members"][0]["txn_id"]
    act({"action": "open_pattern", "cluster_id": A})
    code, _ = act({"action": "reveal_txn", "txn_id": member})
    checks["reveal_refused_outside_audit"] = code == 403
    act({"action": "set_privacy", "view": "audit", "actor": "e2e reviewer"})
    code, r = act({"action": "reveal_txn", "txn_id": member})
    shown = [m for m in r.get("cluster", {}).get("members", []) if m.get("revealed")]
    checks["reveal_exactly_one"] = code == 200 and len(shown) == 1 and shown[0]["account"] == raw[member]["account_id"]
    act({"action": "set_privacy", "view": "investigator", "actor": "e2e reviewer"})

    act({"action": "block", "cluster_id": A})
    act({"action": "block", "cluster_id": B})
    _, fp = act({"action": "false_positive", "cluster_id": C})
    checks["threshold_rose"] = fp.get("threshold", 0) > state["threshold"]
    checks["household_now_below_line"] = score[D] < fp.get("threshold", 0)

    _, audit = call(base, f"/api/runs/{run}/audit")
    actions = [rec["action"] for rec in audit["records"]]
    checks["audit_logged"] = all(a in actions for a in ("reveal", "block", "false_positive", "threshold"))
    _, fin = act({"action": "finish"})
    checks["completed"] = fin.get("status") == "completed"

    return {"pass": all(checks.values()), "checks": checks, "brief_s": brief_s, "sources": sources,
            "wall_s": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--allow-rules", action="store_true", help="accept rules-only briefs (no model)")
    args = ap.parse_args()

    planted = json.loads((BASE / "data" / "_planted_issues.json").read_text())["clusters"]
    raw = {t["txn_id"]: t for t in json.loads((BASE / "data" / "vault" / "stream.json").read_text())}
    results = [one_rep(args.base_url.rstrip("/"), planted, raw, args.allow_rules) for _ in range(args.reps)]
    ok = all(r["pass"] for r in results)
    print(json.dumps({"reps": args.reps, "passed": f"{sum(r['pass'] for r in results)}/{args.reps}",
                      "pass": ok, "results": results}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
