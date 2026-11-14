"""Draft config/service_crosswalk.csv: every legacy 311 type -> today's type.

Run ONCE, by hand, on a box with the raw layers and the local model -- never at
install. The build only ever reads the committed CSV.

    docker run --rm --network host -v "$PWD:/src" -w /src louisville-311-demo:latest \\
        python scripts/draft_crosswalk.py --raw data/raw

Louisville changed request systems twice: 2010 - mid-2019 filed requests under
~400 short CODES ("HIGH GRASS WEEDS", "DAMAGE GARB CART"); 2019 onward uses
today's ~55 types. A name already in today's catalogue maps to itself and is
not listed. Every other name is drafted here, in this order:

  1. alias   the same name spelled differently ("High Weeds - Grass")
  2. model   qwen3.6:35b picks ONE modern type, or NONE, from an enum. It sees
             the code, the city's own catalogue line for it (eras A/B carry one
             per code), the departments it was routed to, sample descriptions
             (masked; later eras only), and today's types with definitions.

The draft is then CHECKED by hand: method stays `model` and `checked` records
who looked ("claude" for this pass); a changed mapping says so in `note`. An
empty `modern` means no type today covers it (snow removal, smoke detectors):
the build files those as 'Other (legacy type)' and keeps the code.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import gzip
import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import catalog  # noqa: E402
from backend.build.eras import ADAPTERS  # noqa: E402
from backend.llm import OllamaChat  # noqa: E402
from backend.pii_mask import mask  # noqa: E402

BATCH = 10
OPTIONS = {"temperature": 0, "num_predict": 2500}
FIELDS = ("raw_name", "rows", "years", "eras", "city_text", "agencies", "modern", "method", "confidence",
          "checked", "note")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def profile(cfg: dict, raw: Path) -> dict[str, dict]:
    """Per raw type name: rows, years, eras, the catalogue line, departments, samples."""
    out: dict[str, dict] = {}
    for layer in cfg["layers"]:
        path = raw / f"{layer['name']}.jsonl.gz"
        if not path.exists():
            raise SystemExit(f"{path} missing -- fetch the layer first (backend.build.fetch --layer ...)")
        adapter = ADAPTERS[layer["era"]]
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                row = adapter(rec["a"], rec.get("g"), layer["name"])
                name = row["service_name_raw"]
                if not name:
                    continue
                p = out.setdefault(name, {"rows": 0, "years": collections.Counter(), "eras": set(),
                                          "city_text": collections.Counter(), "agencies": collections.Counter(),
                                          "samples": []})
                p["rows"] += 1
                p["years"][layer["year"]] += 1
                p["eras"].add(layer["era"])
                if layer["era"] in "AB" and rec["a"].get("description"):
                    p["city_text"][rec["a"]["description"].strip()] += 1
                if row["agency"]:
                    p["agencies"][row["agency"]] += 1
                d = row["description"]
                if d and len(p["samples"]) < 5 and len(d) > 25:
                    p["samples"].append(mask(d)[0][:160])
    return out


def modern_types(playbooks: dict) -> dict[str, str]:
    types = {name: (pb.get("desc") or "") for name, pb in playbooks["types"].items()}
    for svcs in catalog.GROUPS.values():
        for s in svcs:
            types.setdefault(s, "")
    return types


async def draft(names: list[str], prof: dict, types: dict[str, str], chat) -> dict[str, dict]:
    catalogue = "\n".join(f"- {t}: {d}" if d else f"- {t}" for t, d in sorted(types.items()))
    system = (
        "You map Louisville Metro 311 request types from older systems (2010-2021) onto the request types the "
        "city uses today. Today's types, with what each covers:\n" + catalogue + "\n\n"
        "For each old code you get its row count, years, the city's own catalogue line for it (2010-2019), the "
        "departments it was routed to, and some sample descriptions when there are any. Choose the ONE type "
        "today that the city would file such a request under, or NONE when no type today covers it (a service "
        "that no longer exists, an internal or administrative code, a catch-all of unrelated requests). "
        "Questions, referrals and information-only calls with no field work map to the matching NSR type. "
        "Do not force a match: a wrong mapping is worse than NONE. confidence: high when the meaning is "
        "unambiguous, medium when it is the best fit, low when unsure. why: at most 15 plain words.")
    enum = sorted(types) + ["NONE"]
    out: dict[str, dict] = {}
    for i in range(0, len(names), BATCH):
        batch = names[i:i + BATCH]
        items = []
        for n in batch:
            p = prof[n]
            items.append({"code": n, "rows": p["rows"],
                          "years": f"{min(p['years'])}-{max(p['years'])}",
                          "city_catalogue_line": [t for t, _ in p["city_text"].most_common(2)],
                          "departments": [a for a, _ in p["agencies"].most_common(3)],
                          "samples": p["samples"][:4]})
        schema = {"type": "object", "required": ["map"], "additionalProperties": False, "properties": {"map": {
            "type": "array", "minItems": len(batch), "maxItems": len(batch), "items": {
                "type": "object", "required": ["code", "modern", "confidence", "why"], "additionalProperties": False,
                "properties": {"code": {"type": "string", "enum": batch}, "modern": {"type": "string", "enum": enum},
                               "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                               "why": {"type": "string", "maxLength": 120}}}}}}
        res = await chat([{"role": "system", "content": system},
                          {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                         format=schema, think=False, options=OPTIONS)
        for m in res.json()["map"]:
            out[m["code"]] = m
        print(f"  model: {min(i + BATCH, len(names))}/{len(names)}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("config/sources.yaml"))
    ap.add_argument("--playbooks", type=Path, default=Path("config/playbooks.yaml"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("config/service_crosswalk.csv"))
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    types = modern_types(yaml.safe_load(args.playbooks.read_text()))
    prof = profile(cfg, args.raw)
    by_norm = {norm(t): t for t in types}
    todo, rows = [], {}
    for name, p in sorted(prof.items(), key=lambda kv: -kv[1]["rows"]):
        if name in types:
            continue
        base = {"raw_name": name, "rows": p["rows"], "years": f"{min(p['years'])}-{max(p['years'])}",
                "eras": "".join(sorted(p["eras"])), "city_text": "; ".join(t for t, _ in p["city_text"].most_common(2)),
                "agencies": "; ".join(a for a, _ in p["agencies"].most_common(3)), "checked": "", "note": ""}
        alias = by_norm.get(norm(name)) or by_norm.get(norm("NSR " + name))
        if alias:
            rows[name] = {**base, "modern": alias, "method": "alias", "confidence": "high"}
        else:
            rows[name] = base
            todo.append(name)
    total = sum(p["rows"] for p in prof.values())
    print(f"{len(prof)} type names, {total:,} rows; {len(prof) - len(rows)} already modern, "
          f"{len(rows) - len(todo)} aliases, {len(todo)} for the model")
    got = asyncio.run(draft(todo, prof, types, OllamaChat()))
    for name in todo:
        m = got.get(name) or {"modern": "NONE", "confidence": "low", "why": "no answer from the model"}
        rows[name].update({"modern": "" if m["modern"] == "NONE" else m["modern"], "method": "model",
                           "confidence": m["confidence"], "note": m["why"]})
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: -r["rows"]):
            w.writerow(r)
    legacy = sum(r["rows"] for r in rows.values())
    mapped = sum(r["rows"] for r in rows.values() if r["modern"])
    print(f"wrote {args.out}: {len(rows)} names, {legacy:,} legacy rows, {mapped / max(1, legacy):.1%} mapped to a type")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
