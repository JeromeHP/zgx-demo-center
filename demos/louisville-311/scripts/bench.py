#!/usr/bin/env python3
"""Louisville 311 benchmark: one comparable report per machine.

Runs against the demo on this box (http://localhost:8100) and writes
reports/metro311_bench_<profile>_<date>.json, plus a summary on stdout. The GB10
baseline is committed next to it, so an AMD (or any other) run can be compared
line by line. Standard library only: it runs with the host's plain python3.

  1. the box:      hardware profile (demos/zgx_hardware.py), Ollama version, model
  2. the store:    load time and text-index time (container log), container memory
  3. quick golden: 12 trend questions, scored against reference SQL
  4. deep golden:  10 questions (text search, multi-step, backlog), scored the same way
  5. triage:       a 60-request replay of 2025-08-12 (seconds per request, model vs rules)
  6. planning:     every crew program for that day (seconds, agent turns, fallbacks)
  7. insights:     the three views and one director's briefing

References run inside the container with the same DuckDB, so they need no extra
packages here. The booth must be off (the bench takes over the model lane):
pass --stop-booth to stop it.

  python3 scripts/bench.py [--stop-booth] [--skip deep,plan] [--base http://localhost:8100]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
CONTAINER = "louisville-311-demo"
DAY = "2025-08-12"
P = "requests"   # references run on a table of that name, built from the Parquet in the container

# -- talking to the demo ------------------------------------------------------------------

def req(base, path, body=None, timeout=900):
    r = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.load(resp)


def sse(base, path, body=None, timeout=900):
    """Yield (event, data) from an SSE endpoint (POST when body is given)."""
    r = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        ev = None
        for raw in resp:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: ") and ev:
                yield ev, json.loads(line[6:])


def sh(*cmd, inp=None):
    p = subprocess.run(cmd, input=inp, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


# -- references in the container ---------------------------------------------------------------

REFS = r'''
import duckdb, json, sys
sqls = json.loads(sys.stdin.read())
c = duckdb.connect()
c.execute("SET extension_directory = '/opt/duckdb_ext'"); c.execute("LOAD fts")
c.execute("CREATE TABLE requests AS SELECT * FROM read_parquet('/app/data/requests.parquet')")
c.execute("CREATE TABLE texts AS SELECT row_number() OVER ()::BIGINT AS doc, rid, requested_date, year, service_name, district_now AS district, description FROM requests WHERE description IS NOT NULL")
c.execute("PRAGMA create_fts_index('texts', 'doc', 'description', stemmer = 'english', stopwords = 'english', ignore = '(\\.|[^a-z])+', strip_accents = 1, lower = 1, overwrite = 1)")
print(json.dumps({k: json.loads(json.dumps(c.execute(s).fetchall(), default=str)) for k, s in sqls.items()}))
'''


def references(sqls: dict) -> dict:
    code, out, err = sh("docker", "exec", "-i", CONTAINER, "python", "-c", REFS, inp=json.dumps(sqls))
    if code:
        raise RuntimeError("reference queries failed: " + err[-600:])
    return json.loads(out)


# -- scoring --------------------------------------------------------------------------------

_N = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")


def numbers(tables, text):
    out = set()

    def add(v):
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, (int, float)):
            out.update({round(float(v), 1), float(round(v))})
        elif isinstance(v, (list, tuple)):
            for x in v:
                add(x)
        elif isinstance(v, dict):
            for x in v.values():
                add(x)
    for t in tables:
        add(t.get("rows")); add((t.get("extra") or {}).get("matches")); add((t.get("extra") or {}).get("by_type"))
    for m in _N.findall(text):
        add(float(m.replace(",", "")))
    return out


def rows_of(tables):
    out = []
    for t in tables:
        out += [[str(v) for v in r] for r in t.get("rows", [])]
        x = t.get("extra") or {}
        out += [[str(a), str(b)] for a, b in x.get("by_type", []) + x.get("by_district_now", [])]
    return out


def has(nums, v, tol=0.0):
    v = float(v)
    return any(abs(n - v) <= tol * max(1, abs(v)) for n in nums) if tol else (round(v, 1) in nums or round(v) in nums)


def all_in(ref, nums, col=1):
    vals = [r[col] for r in ref if r[col] is not None]
    hit = sum(has(nums, v) for v in vals)
    return hit == len(vals), f"{hit}/{len(vals)} reference values"


def top_row(ref, tables):
    k, n = ref[0][0], ref[0][1]
    ok = any(str(k) in r and any(_eq(x, n) for x in r) for r in rows_of(tables))
    return ok, f"top {k}={n}"


def _eq(s, n):
    try:
        return abs(float(s) - float(n)) < 0.051
    except ValueError:
        return False


def either(*rs):
    ok = [r for r in rs if r[0]]
    return (True, ok[0][1]) if ok else (False, " | ".join(r[1] for r in rs))


BM = "SELECT * FROM (SELECT *, fts_main_texts.match_bm25(doc, '{q}', conjunctive := 1) AS s FROM texts) WHERE s IS NOT NULL"

QUICK = [
    ("Which years had the most illegal dumping reports?",
     {"r": f"SELECT year, count(*) FROM {P} WHERE service_name = 'Illegal Dumping' GROUP BY 1 ORDER BY 2 DESC LIMIT 5"},
     lambda R, T, b, N: top_row(R["r"], T)),
    ("How many requests did 311 receive each year from 2010 to 2025?",
     {"r": f"SELECT year, count(*) FROM {P} WHERE year BETWEEN 2010 AND 2025 GROUP BY 1 ORDER BY 1"},
     lambda R, T, b, N: all_in(R["r"], N)),
    ("At what hours of the day did requests come in, 2010-2018?",
     {"r": f"SELECT requested_hour, count(*) FROM {P} WHERE year BETWEEN 2010 AND 2018 AND requested_hour IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 1"},
     lambda R, T, b, N: (has(N, R["r"][0][1]), f"peak {R['r'][0]}")),
    ("What was the median number of days to close a Streets request in each year?",
     {"r": f"SELECT year, median(days_to_close) FROM {P} WHERE service_name = 'Streets' AND status = 'CLOSED' AND year >= 2022 GROUP BY 1 ORDER BY 1"},
     lambda R, T, b, N: all_in(R["r"], N)),
    ("How many snow removal requests were there by year?",
     {"r": f"SELECT year, count(*) FROM {P} WHERE regexp_matches(service_name_raw, '(?i)snow') GROUP BY 1 ORDER BY 1"},
     lambda R, T, b, N: all_in(R["r"], N)),
    ("Which council districts had the most high weeds and grass complaints over the whole record?",
     {"r": f"SELECT district_now, count(*) FROM {P} WHERE service_name = 'High Weeds/Grass' AND district_now IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 3"},
     lambda R, T, b, N: top_row(R["r"], T)),
    ("How many requests from 2015 are still open?",
     {"r": f"SELECT count(*) FROM {P} WHERE year = 2015 AND status = 'OPEN'"},
     lambda R, T, b, N: (any(w in b.lower() for w in ("not recorded", "no record", "not known", "frozen", "export",
                                                      "cannot", "can't", "no backlog", "unknown", "not tracked")),
                         "says 2015's open state is not recorded")),
    ("Compare missed trash pickups in 2012 and 2024.",
     {"r": f"SELECT count(*) FILTER (WHERE year = 2012), count(*) FILTER (WHERE year = 2024) FROM {P} WHERE service_name = 'Solid Waste Missed Services'"},
     lambda R, T, b, N: (all(has(N, v) for v in R["r"][0]), f"ref {R['r'][0]}")),
    ("What were the five most common request types in 2014?",
     {"r": f"SELECT service_name, count(*) FROM {P} WHERE year = 2014 GROUP BY 1 ORDER BY 2 DESC LIMIT 5"},
     lambda R, T, b, N: all_in(R["r"], N)),
    ("What share of each year's requests had a description?",
     {"r": f"SELECT year, round(avg(CASE WHEN description IS NOT NULL THEN 1 ELSE 0 END), 3) FROM {P} WHERE year IN (2015, 2023) GROUP BY 1 ORDER BY 1"},
     lambda R, T, b, N: (has(N, R["r"][1][1], 0.01) or has(N, 100 * R["r"][1][1], 0.01), f"2023 share {R['r'][1][1]}")),
    ("How many graffiti reports were there each year?",
     {"r": f"SELECT year, count(*) FROM {P} WHERE service_name = 'Graffiti' GROUP BY 1 ORDER BY 1"},
     lambda R, T, b, N: all_in(R["r"], N)),
    ("Which ZIP codes had the most requests in 2020?",
     {"r": f"SELECT zip, count(*) FROM {P} WHERE year = 2020 AND zip IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 3"},
     lambda R, T, b, N: top_row(R["r"], T)),
]

DEEP = [QUICK[0], QUICK[1], QUICK[4], QUICK[8], QUICK[10],
    ("How many requests mention needles, by year?",
     {"bm": f"SELECT year, count(*) FROM ({BM.format(q='needles')}) GROUP BY 1 ORDER BY 1",
      "re": f"SELECT year, count(*) FROM {P} WHERE regexp_matches(description, '(?i)\\bneedles?\\b') GROUP BY 1 ORDER BY 1"},
     lambda R, T, b, N: either(all_in(R["bm"], N), all_in(R["re"], N))),
    ("Which council district saw the biggest increase in illegal dumping requests from 2023 to 2025?",
     {"r": f"SELECT district_now, count(*) FILTER (WHERE year = 2025) - count(*) FILTER (WHERE year = 2023) FROM {P} WHERE service_name = 'Illegal Dumping' AND district_now IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 1"},
     lambda R, T, b, N: top_row(R["r"], T)),
    ("How many open work requests (not info calls) have been open for more than a year?",
     {"all": f"SELECT count(*) FROM {P} WHERE status = 'OPEN' AND NOT info_only AND date_diff('day', requested_date, DATE '2026-11-11') > 365",
      "y22": f"SELECT count(*) FROM {P} WHERE status = 'OPEN' AND NOT info_only AND year >= 2022 AND date_diff('day', requested_date, DATE '2026-11-11') > 365"},
     lambda R, T, b, N: (has(N, R["all"][0][0], 0.02) or has(N, R["y22"][0][0], 0.02), "open > 1 year")),
    ("How many requests mention a flooded basement?",
     {"bm": f"SELECT count(*) FROM ({BM.format(q='flooded basement')})",
      "re": f"SELECT count(*) FROM {P} WHERE regexp_matches(description, '(?i)\\bflood') AND regexp_matches(description, '(?i)\\bbasement')"},
     lambda R, T, b, N: (has(N, R["bm"][0][0]) or has(N, R["re"][0][0], 0.03), "flooded basement")),
    ("In which year did requests mentioning COVID peak?",
     {"bm": f"SELECT year, count(*) FROM ({BM.format(q='covid')}) GROUP BY 1 ORDER BY 2 DESC LIMIT 1",
      "re": f"SELECT year, count(*) FROM {P} WHERE regexp_matches(description, '(?i)covid') GROUP BY 1 ORDER BY 2 DESC LIMIT 1"},
     lambda R, T, b, N: either(top_row(R["bm"], T), top_row(R["re"], T))),
]


def ask_quick(base, q):
    t0, res, brief, err = time.time(), None, "", None
    for ev, d in sse(base, "/api/research/ask", {"question": q}):
        if ev == "result":
            res = d
        elif ev == "token":
            brief += d["text"]
        elif ev == "error":
            err = d
    tables = [{"rows": res["rows"]}] if res else []
    return tables, brief, err, time.time() - t0, {}


def ask_deep(base, q):
    t0, tables, brief, err, done, ground = time.time(), [], "", None, {}, {}
    for ev, d in sse(base, "/api/research/deep", {"question": q}):
        if ev == "table":
            tables.append(d)
        elif ev == "token":
            brief += d["text"]
        elif ev == "error":
            err = d
        elif ev == "done":
            done = d
        elif ev == "grounding":
            ground = d
    return tables, brief, err, time.time() - t0, {**done, "grounding": ground}


def golden(base, cases, ask, label):
    sqls = {f"{k}:{n}": s for k, (_, sq, _) in enumerate(cases) for n, s in sq.items()}
    R = references(sqls)
    out, times, ok = [], [], 0
    for k, (q, sq, check) in enumerate(cases):
        tables, brief, err, secs, extra = ask(base, q)
        r = {n: R[f"{k}:{n}"] for n in sq}
        good, why = (False, f"error {err}") if err else check(r, tables, brief, numbers(tables, brief))
        ok += bool(good); times.append(secs)
        out.append({"q": q, "pass": bool(good), "why": why, "seconds": round(secs, 1), **extra})
        print(f"  {label} {'PASS' if good else 'FAIL'} {secs:5.1f}s  {q[:80]}", flush=True)
    g = [x["grounding"] for x in out if x.get("grounding")]
    return {"score": ok, "of": len(cases), "median_s": round(statistics.median(times), 1), "max_s": round(max(times), 1),
            "numbers_checked": sum(x.get("checked", 0) for x in g) if g else None,
            "numbers_untraced": sum(len(x.get("ungrounded", [])) for x in g) if g else None, "cases": out}


# -- triage and planning -------------------------------------------------------------------

def triage_and_plan(base, sample, do_plan):
    t0 = time.time()
    sid = req(base, "/api/sessions", {"mode": "replay", "day": DAY, "sample": sample, "hands_free": True, "replace": True})["id"]
    score = {}
    for ev, d in sse(base, f"/api/sessions/{sid}/events"):
        if ev == "triage_finished":
            score = d["data"]["score"]
            break
        if ev == "run_error":
            raise RuntimeError(f"triage failed: {d}")
    triage_s = time.time() - t0
    out = {"day": DAY, "sample": sample, "seconds": round(triage_s, 1),
           "seconds_per_request": round(triage_s / max(score.get("processed", 1), 1), 2),
           **{k: score.get(k) for k in ("processed", "llm", "rules", "llm_seconds_per_request", "type_agree_pct",
                                        "type_top2_pct", "routing_agree_pct")}}
    if not do_plan:
        req(base, f"/api/sessions/{sid}/control", {"action": "end"})
        return out, None
    after = req(base, f"/api/sessions/{sid}/state")["last_seq"]
    t1 = time.time()
    pids = req(base, f"/api/sessions/{sid}/plans", {"program": "all"})["plans"]
    turns, ready = {p: 0 for p in pids}, {}
    for ev, d in sse(base, f"/api/sessions/{sid}/events?after={after}"):
        x = d["data"]
        if ev == "step_started" and x.get("kind") == "agent" and x.get("pid") in turns:
            turns[x["pid"]] += 1
        elif ev in ("plan_ready", "approval_requested", "plan_decided") and x.get("pid") in turns and x["pid"] not in ready:
            ready[x["pid"]] = time.time() - t1
        if len(ready) == len(pids):
            break
    plans = []
    for p in pids:
        s = req(base, f"/api/sessions/{sid}/plans/{p}")
        plans.append({"program": s["program"], "by": s["by"], "seconds": s.get("seconds"), "turns": turns[p],
                      "fallback": s.get("fallback") or None})
    req(base, f"/api/sessions/{sid}/control", {"action": "end"})
    agent = [x for x in plans if x["by"] != "fixed pipeline"]
    return out, {"wall_s": round(time.time() - t1, 1), "plans": plans, "by_agent": len(agent), "of": len(plans),
                 "median_turns": statistics.median([x["turns"] for x in agent]) if agent else None,
                 "median_plan_s": statistics.median([x["seconds"] for x in agent if x["seconds"]]) if agent else None}


def insights(base):
    out = {}
    for k in ("aging", "hotspots", "equity"):
        t0 = time.time(); req(base, f"/api/insights/{k}"); out[k + "_s"] = round(time.time() - t0, 3)
    t0, text, g = time.time(), "", {}
    for ev, d in sse(base, "/api/insights/brief", {}):
        if ev == "token":
            text += d["text"]
        elif ev == "grounding":
            g = d
    out.update({"briefing_s": round(time.time() - t0, 1), "briefing_numbers": g.get("checked"),
                "briefing_untraced": len(g.get("ungrounded", []))})
    return out


# -- the box ---------------------------------------------------------------------------------

def box(base):
    code, out, _ = sh(sys.executable, str(DEMO.parent / "zgx_hardware.py"))
    hw = json.loads(out) if code == 0 and out.strip().startswith("{") else {}
    try:
        ov = json.load(urllib.request.urlopen("http://localhost:11434/api/version", timeout=5)).get("version")
    except Exception:  # noqa: BLE001
        ov = None
    health = req(base, "/api/health")
    _, logs, logs_err = sh("docker", "logs", CONTAINER)
    m = re.findall(r"Loaded (\d+) requests .* in ([\d.]+)s; text search: (\w+) over (\d+) descriptions \(([\d.]+)s\)",
                   logs + logs_err)
    _, mem, _ = sh("docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", CONTAINER)
    _, commit, _ = sh("git", "-C", str(DEMO), "rev-parse", "--short", "HEAD")
    return {"profile": hw.get("profile", "unknown"), "device_label": hw.get("device_label"),
            "accelerator": hw.get("accelerator"), "arch": hw.get("arch"), "memory_gb": hw.get("memory_gb"),
            "ollama_version": ov, "model": health.get("ollama_model"), "requests_loaded": health.get("requests_loaded"),
            "store_load_s": float(m[-1][1]) if m else None, "text_engine": m[-1][2] if m else None,
            "text_index_s": float(m[-1][4]) if m else None, "container_memory": mem.strip().split(" / ")[0] or None,
            "commit": commit.strip() or None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://localhost:8100")
    ap.add_argument("--stop-booth", action="store_true")
    ap.add_argument("--skip", default="", help="comma list of: quick,deep,triage,plan,insights")
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    skip = set(filter(None, a.skip.split(",")))
    booth = req(a.base, "/api/booth")
    if booth.get("on"):
        if not a.stop_booth:
            sys.exit("The booth loop is running; it shares the model. Stop it, or pass --stop-booth.")
        req(a.base, "/api/booth", {"action": "stop"})
        time.sleep(2)
    t0 = time.time()
    rep = {"bench": "metro311", "format": 1, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    rep["box"] = b = box(a.base)
    print(f"Box: {b['profile']} · {b['device_label']} · {b['accelerator']} · {b['arch']} · Ollama {b['ollama_version']} · "
          f"{b['model']}\nStore: {b['requests_loaded']:,} requests, load {b['store_load_s']} s (text index "
          f"{b['text_index_s']} s, {b['text_engine']}), container {b['container_memory']}", flush=True)
    if "quick" not in skip:
        print("Quick research (12):", flush=True)
        rep["quick"] = golden(a.base, QUICK, ask_quick, "quick")
    if "deep" not in skip:
        print("Deep research (10):", flush=True)
        rep["deep"] = golden(a.base, DEEP, ask_deep, "deep ")
    if "triage" not in skip:
        print(f"Triage: replay {DAY}, {a.sample} requests" + ("" if "plan" in skip else ", then plan every program"), flush=True)
        rep["triage"], rep["planning"] = triage_and_plan(a.base, a.sample, "plan" not in skip)
    if "insights" not in skip:
        rep["insights"] = insights(a.base)
    rep["total_s"] = round(time.time() - t0, 1)
    out = Path(a.out) if a.out else DEMO / "reports" / f"metro311_bench_{b['profile']}_{dt.date.today():%Y%m%d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str) + "\n")

    print("\n== Summary ==")
    for k in ("quick", "deep"):
        if k in rep:
            x = rep[k]
            print(f"{k:9} {x['score']}/{x['of']}  median {x['median_s']} s, max {x['max_s']} s"
                  + (f"  numbers untraced {x['numbers_untraced']}/{x['numbers_checked']}" if x["numbers_checked"] else ""))
    if rep.get("triage"):
        t = rep["triage"]
        print(f"triage    {t['processed']} requests in {t['seconds']} s ({t['seconds_per_request']} s each; "
              f"{t['llm']} by the model, {t['rules']} by rules; model {t['llm_seconds_per_request']} s/request)")
    if rep.get("planning"):
        p = rep["planning"]
        print(f"planning  {p['by_agent']}/{p['of']} plans by the agent in {p['wall_s']} s; median "
              f"{p['median_turns']} turns, {p['median_plan_s']} s per plan")
    if rep.get("insights"):
        i = rep["insights"]
        print(f"insights  aging {i['aging_s']} s, hotspots {i['hotspots_s']} s, equity {i['equity_s']} s; briefing "
              f"{i['briefing_s']} s ({i['briefing_untraced']}/{i['briefing_numbers']} numbers untraced)")
    print(f"total     {rep['total_s']} s\nreport    {out}")


if __name__ == "__main__":
    main()
