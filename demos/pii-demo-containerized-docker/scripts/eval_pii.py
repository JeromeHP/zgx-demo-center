#!/usr/bin/env python3
"""
Score the redaction agent against the scenario ground truth.

    python3 scripts/eval_pii.py --reps 3 --label nano          # the agent on :8000
    python3 scripts/eval_pii.py --legacy --label legacy        # the old two-model demo's /mask_pii

Each scenario runs hands-free (review resolves itself, fail-closed) through the
real API, the redacted file is read back by the server (OCR included), and the
text is checked against samples/expected/<id>.json:

  leaks         must-redact values still readable in the output    (the gate: 0)
  over-redacted values the policy says to keep that were removed
  precision     share of redacted findings that match a redact/either value

Shape after grant-machine/scripts/run_e2e.py: run -> SSE until run_finished ->
fetch state -> evaluate(), aggregated per scenario across reps. Writes
reports/eval_<label>_<timestamp>.json. Needs only httpx.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / "samples" / "expected"
SCENARIOS = json.loads((ROOT / "samples" / "scenarios.json").read_text())["scenarios"]


def norm(t: str) -> str:
    return " ".join(t.split())


def evaluate(exp: dict, output_text: str, spans: list[dict] | None) -> dict:
    out = norm(output_text)
    leaks = [v for v in exp["redact"] if norm(v) in out]
    over = [v for v in exp.get("keep", []) if norm(v) not in out]
    res = {"must_redact": len(exp["redact"]), "leaks": leaks, "over_redacted": over,
           "recall": round(1 - len(leaks) / max(1, len(exp["redact"])), 3)}
    if spans is not None:
        allowed = [norm(v).lower() for v in exp["redact"] + exp.get("either", [])]
        red = sorted({norm(s["text"]) for s in spans if s["status"] == "redact" and not s.get("visual")})
        fps = [t for t in red if not any(t.lower() in a or a in t.lower() for a in allowed)]
        res.update({"redacted_values": len(red), "false_positives": fps,
                    "precision": round(1 - len(fps) / max(1, len(red)), 3)})
        if exp.get("visual"):
            res["visual_redacted"] = any(s.get("visual") and s["status"] == "redact" for s in spans)
    return res


def run_agent(client: httpx.Client, base: str, sc: dict, policy: str) -> dict:
    t0 = time.monotonic()
    r = client.post(f"{base}/api/runs", data={"scenario_id": sc["id"], "policy": policy,
                                              "review_mode": "auto", "label_mode": "box"})
    r.raise_for_status()
    rid = r.json()["run_id"]
    tools, fallback = [], None
    with client.stream("GET", f"{base}/api/runs/{rid}/events", timeout=None) as ev:
        for line in ev.iter_lines():
            if not line.startswith("data:"):
                continue
            e = json.loads(line[5:])
            if e["type"] == "step_started" and e["data"].get("kind") == "tool":
                tools.append(e["data"]["title"])
            if e["type"] == "fallback":
                fallback = e["data"]["reason"]
            if e["type"] == "run_finished":
                break
    state = client.get(f"{base}/api/runs/{rid}/state").json()
    text = client.get(f"{base}/api/runs/{rid}/output_text").json()["text"] if state.get("output") else ""
    return {"run_id": rid, "status": state["status"], "wall_s": round(time.monotonic() - t0, 1),
            "tokens": (state.get("tokens") or {}).get("total_tokens"), "policy": (state.get("policy") or {}).get("id"),
            "fallback": fallback, "residual": state.get("residual"), "tools": tools,
            "spans": state["spans"], "output_text": text}


def run_legacy(client: httpx.Client, base: str, exp: dict) -> dict:
    t0 = time.monotonic()
    r = client.post(f"{base}/mask_pii", json={"text": exp["source_text"], "max_tokens": 2048, "temperature": 0.1},
                    timeout=600)
    r.raise_for_status()
    d = r.json()
    return {"status": "done", "wall_s": round(time.monotonic() - t0, 1), "output_text": d["finetuned_model_output"],
            "base_output_text": d["base_model_output"], "spans": None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--label", default="local")
    ap.add_argument("--scenarios", default="", help="comma-separated ids (default: all)")
    ap.add_argument("--auto-policy", action="store_true", help="let the agent pick the policy")
    ap.add_argument("--legacy", action="store_true", help="score the old demo's /mask_pii instead")
    args = ap.parse_args()

    wanted = [s for s in SCENARIOS if not args.scenarios or s["id"] in args.scenarios.split(",")]
    results = {}
    with httpx.Client(timeout=httpx.Timeout(900.0, connect=10.0)) as client:
        for sc in wanted:
            exp = json.loads((EXPECTED / f"{sc['id']}.json").read_text(encoding="utf-8"))
            reps = []
            for i in range(args.reps):
                if args.legacy:
                    run = run_legacy(client, args.base, exp)
                else:
                    run = run_agent(client, args.base, sc, "auto" if args.auto_policy else sc["policy"])
                score = evaluate(exp, run["output_text"], run["spans"])
                if run["status"] != "done" or (not args.legacy and not run["output_text"].strip()):
                    # No output is not "no leaks": a failed run released nothing,
                    # but it also redacted nothing. Score it as a total miss.
                    score.update({"leaks": list(exp["redact"]), "recall": 0.0, "failed": True})
                if args.legacy:
                    score["base_model_leaks"] = len(evaluate(exp, run["base_output_text"], None)["leaks"])
                rec = {k: v for k, v in run.items() if k not in ("spans", "output_text", "base_output_text")}
                reps.append({**rec, **score})
                print(f"{sc['id']:11} rep {i + 1}: leaks {len(score['leaks'])}/{score['must_redact']}"
                      + (f"  precision {score['precision']:.2f}" if "precision" in score else "")
                      + f"  over {len(score['over_redacted'])}  {run['wall_s']:.0f}s"
                      + (f"  policy {run.get('policy')}" if run.get("policy") else "")
                      + (f"  FALLBACK: {run['fallback']}" if run.get("fallback") else "")
                      + (f"  RUN {run['status'].upper()}" if run["status"] != "done" else "")
                      + (f"  leaked: {score['leaks']}" if score["leaks"] else ""), flush=True)
            results[sc["id"]] = {
                "reps": reps,
                "leak_free_reps": f"{sum(1 for r in reps if not r['leaks'])}/{len(reps)}",
                "median_wall_s": statistics.median(r["wall_s"] for r in reps),
                "mean_recall": round(statistics.mean(r["recall"] for r in reps), 3),
                **({"mean_precision": round(statistics.mean(r["precision"] for r in reps), 3)}
                   if not args.legacy else {}),
            }
    total_leaks = sum(len(r["leaks"]) for v in results.values() for r in v["reps"])
    summary = {"label": args.label, "mode": "legacy" if args.legacy else "agent", "base": args.base,
               "reps": args.reps, "timestamp": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()),
               "total_leaks": total_leaks, "scenarios": results}
    out = ROOT / "reports" / f"eval_{args.label}_{summary['timestamp']}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\ntotal leaks: {total_leaks}   report: {out.relative_to(ROOT)}")
    sys.exit(1 if total_leaks and not args.legacy else 0)


if __name__ == "__main__":
    main()
