"""data/raw/*.jsonl.gz -> data/requests.parquet + data/coverage.parquet (at install, in the image).

    docker run --rm -v "$PWD/data:/app/data" louisville-311-demo:latest \\
        python -m backend.build.build_dataset

Ported from wildfire-atlas/backend/build_dataset.py. Each layer is adapted in
Python (eras.py) and appended to an in-memory DuckDB table one layer at a
time, so the 2.4M-row record never sits in Python lists at once. The Parquet
is written to a temp file and renamed, so an interrupted run never leaves a
half-written file the app would load.

What the raw data needs, done once here and never by the app:
  - contact details in descriptions are masked (pii_mask.py)
  - TYPES: today's names map to themselves; every older name goes through the
    committed crosswalk (config/service_crosswalk.csv, drafted by
    scripts/draft_crosswalk.py and checked by hand). A name with no type today
    becomes LEGACY_TYPE and keeps its code in service_name_raw. A name missing
    from the crosswalk with MIN_UNLISTED_ROWS or more rows fails the build:
    a new legacy name must be looked at, not silently filed as "Other".
  - PLACEHOLDER coordinates are removed. In 2025, 53,951 rows -- every info
    call and 7.7k requests with no address -- sit on ONE point. A point is a
    placeholder when PLACEHOLDER_MIN_ROWS or more rows share it and nearly all
    have no address; those rows keep their record but lose their coordinates.
  - GEOCODING for the years with no coordinates (2020-21 entirely, two thirds
    of Jun-Dec 2019): the address is looked up in a dictionary built from every
    request the city did locate -- the exact address ('address_match'), else
    the nearest house number on the same street within STREET_MATCH_NUMBERS
    ('street_match'). Never an outside geocoder; the demo runs offline. Only
    layers the agents do NOT work are geocoded, so no agent number moves.
  - district_now: the council district under TODAY's boundaries, by majority
    vote of the districts the 2025-26 records carry in each H3 cell (res 9,
    else 8, else 7). council_district stays what was recorded at the time;
    2019 Jun-Dec and 2020-21 recorded none.
  - STATUS before 2022: the 2010-2021 layers are frozen exports (last edited
    2022-06-18). CLOSED there is kept; OPEN is not an open request -- 71% of
    Jun-Dec 2019 is "OPEN" -- so it becomes NULL (not known) and status_raw
    keeps what the old system said. A map or a count of "open" then never
    picks up a 2012 request.
  - coverage: one row per year saying which fields that year actually has.
    Before mid 2019 a resident calling again about the same request added a row
    under the same number (111k such rows in 2010-16, 28k in 2017-19): a row is
    a call there, and count(DISTINCT rid) counts requests.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import time
from pathlib import Path

import duckdb
import h3
import pyarrow as pa
import yaml

from backend import catalog
from backend.build.address import norm_address, split_number
from backend.build.eras import ADAPTERS, UNIFIED_KEYS
from backend.pii_mask import mask

RESOLUTIONS = (7, 8, 9, 10)
PLACEHOLDER_MIN_ROWS = 500
PLACEHOLDER_NULL_ADDRESS_SHARE = 0.9
LEGACY_TYPE = "Other (legacy type)"
MIN_UNLISTED_ROWS = 50
STREET_MATCH_NUMBERS = 100

COLUMN_TYPES = {
    "source_oid": pa.int64(), "requested_date": pa.date32(), "requested_hour": pa.int8(), "closed_date": pa.date32(),
    "year": pa.int16(), "month": pa.int8(), "days_to_close": pa.int32(), "council_district": pa.int8(),
    "lat": pa.float64(), "lon": pa.float64(), "info_only": pa.bool_(),
    **{f"h3_{r}": pa.uint64() for r in RESOLUTIONS},
}
for _k in ("rid", "era", "layer", "status", "status_raw", "service_name_raw", "agency", "channel", "description",
           "address", "zip", "geo_quality", "service_name", "service_group", "type_mapping", "addr_key"):
    COLUMN_TYPES[_k] = pa.string()


class BuildError(ValueError):
    pass


def load_crosswalk(path: Path) -> dict[str, str]:
    """raw name -> modern type ('' = no type today)."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["raw_name"]: (r.get("modern") or "").strip() for r in csv.DictReader(f)}


def modern_types() -> set[str]:
    return {s for svcs in catalog.GROUPS.values() for s in svcs}


def classify(raw: str | None, modern: set[str], xwalk: dict[str, str]) -> tuple[str | None, str | None]:
    """(service_name, type_mapping)."""
    if raw is None:
        return None, None
    if raw in modern:
        return raw, "as_filed"
    if raw in xwalk:
        m = xwalk[raw]
        return (m, "crosswalk") if m else (LEGACY_TYPE, "no_modern_type")
    return LEGACY_TYPE, "unlisted"


def _cells(lat, lon) -> list:
    if lat is None:
        return [None] * len(RESOLUTIONS)
    return [h3.str_to_int(h3.latlng_to_cell(lat, lon, r)) for r in RESOLUTIONS]


def _layer_table(raw_dir: Path, layer: dict, modern: set, xwalk: dict, stats: dict) -> pa.Table:
    path = raw_dir / f"{layer['name']}.jsonl.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- run: python -m backend.build.fetch")
    adapter = ADAPTERS[layer["era"]]
    cols: dict[str, list] = collections.defaultdict(list)
    n = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            row = adapter(rec["a"], rec.get("g"), layer["name"])
            row["description"], hits = mask(row["description"])
            stats["masked_rows"] += hits > 0
            stats["masked_values"] += hits
            req, closed = row["requested_date"], row["closed_date"]
            svc, how = classify(row["service_name_raw"], modern, xwalk)
            if how == "unlisted":
                stats["unlisted"][row["service_name_raw"]] += 1
            for k in UNIFIED_KEYS:
                cols[k].append(row[k])
            cols["year"].append(req.year if req else None)
            cols["month"].append(req.month if req else None)
            cols["days_to_close"].append((closed - req).days if (req and closed and closed >= req) else None)
            cols["service_name"].append(svc)
            cols["type_mapping"].append(how)
            cols["service_group"].append(catalog.group_of(svc))
            cols["info_only"].append(catalog.is_info_only(svc))
            cols["addr_key"].append(norm_address(row["address"]))
            for r, c in zip(RESOLUTIONS, _cells(row["lat"], row["lon"])):
                cols[f"h3_{r}"].append(c)
            n += 1
    if n < layer["min_rows"]:
        raise BuildError(f"{layer['name']}: built {n:,} rows, below min_rows {layer['min_rows']:,}")
    order = [*UNIFIED_KEYS, "year", "month", "days_to_close", "service_name", "type_mapping", "service_group",
             "info_only", "addr_key", *(f"h3_{r}" for r in RESOLUTIONS)]
    return pa.table({k: pa.array(cols[k], type=COLUMN_TYPES.get(k)) for k in order})


def _geocode(db, agent_layers: list[str]) -> dict:
    """Locate rows that have an address but no coordinates, from the city's own
    located requests. Layers the agents work are left exactly as published."""
    keep = ", ".join(f"'{x}'" for x in agent_layers) or "''"
    db.execute("""
        CREATE TEMP TABLE addr AS
        SELECT addr_key, median(lat) AS lat, median(lon) AS lon, mode(zip) AS zip, count(*) AS n
        FROM t WHERE geo_quality = 'source' AND addr_key IS NOT NULL GROUP BY 1""")
    todo = f"lat IS NULL AND addr_key IS NOT NULL AND layer NOT IN ({keep})"
    db.execute(f"""
        UPDATE t SET lat = a.lat, lon = a.lon, zip = coalesce(t.zip, a.zip), geo_quality = 'address_match'
        FROM addr a WHERE t.addr_key = a.addr_key AND t.lat IS NULL AND t.layer NOT IN ({keep})""")
    # Same street, nearest house number (no interpolation: the nearest real point).
    numbered = db.execute("SELECT addr_key, lat, lon, zip FROM addr").fetchall()
    by_street: dict[str, list] = collections.defaultdict(list)
    for key, lat, lon, zp in numbered:
        num, street = split_number(key)
        if num is not None:
            by_street[street].append((num, lat, lon, zp))
    for v in by_street.values():
        v.sort()
    rows = db.execute(f"SELECT rowid, addr_key FROM t WHERE {todo}").fetchall()
    upd = {"rid": [], "lat": [], "lon": [], "zip": []}
    for rowid, key in rows:
        num, street = split_number(key)
        cands = by_street.get(street) if num is not None else None
        if not cands:
            continue
        best = min(cands, key=lambda c: abs(c[0] - num))
        if abs(best[0] - num) <= STREET_MATCH_NUMBERS:
            upd["rid"].append(rowid)
            upd["lat"].append(best[1])
            upd["lon"].append(best[2])
            upd["zip"].append(best[3])
    if upd["rid"]:
        db.register("street_upd", pa.table({"rid": pa.array(upd["rid"], pa.int64()), "lat": upd["lat"],
                                            "lon": upd["lon"], "zip": pa.array(upd["zip"], pa.string())}))
        db.execute("""UPDATE t SET lat = u.lat, lon = u.lon, zip = coalesce(t.zip, u.zip), geo_quality = 'street_match'
                      FROM street_upd u WHERE t.rowid = u.rid""")
        db.unregister("street_upd")
    # H3 cells for every newly located row.
    fresh = db.execute("SELECT rowid, lat, lon FROM t WHERE geo_quality IN ('address_match', 'street_match')").fetchall()
    if fresh:
        cells = [_cells(lat, lon) for _, lat, lon in fresh]
        db.register("cell_upd", pa.table({"rid": pa.array([r[0] for r in fresh], pa.int64()),
                                          **{f"h3_{r}": pa.array([c[i] for c in cells], pa.uint64())
                                             for i, r in enumerate(RESOLUTIONS)}}))
        db.execute("UPDATE t SET " + ", ".join(f"h3_{r} = u.h3_{r}" for r in RESOLUTIONS)
                   + " FROM cell_upd u WHERE t.rowid = u.rid")
        db.unregister("cell_upd")
    rates = db.execute(f"""
        SELECT era, count(*) FILTER (WHERE addr_key IS NOT NULL) AS with_address,
               count(*) FILTER (WHERE geo_quality = 'address_match') AS exact,
               count(*) FILTER (WHERE geo_quality = 'street_match') AS street
        FROM t WHERE layer NOT IN ({keep}) GROUP BY 1 ORDER BY 1""").fetchall()
    return {e: {"with_address": a, "address_match": x, "street_match": s,
                "rate": round((x + s) / a, 3) if a else None} for e, a, x, s in rates}


def _district_now(db, agent_layers: list[str]) -> dict:
    """Today's council district for every located row, by majority vote of the
    2025-26 records in its H3 cell (res 9, falling back to 8, then 7)."""
    keep = ", ".join(f"'{x}'" for x in agent_layers) or "''"
    for r in (9, 8, 7):
        db.execute(f"""CREATE TEMP TABLE votes{r} AS SELECT h3_{r} AS cell, mode(council_district) AS d
                       FROM t WHERE layer IN ({keep}) AND council_district IS NOT NULL AND h3_{r} IS NOT NULL
                       GROUP BY 1""")
    db.execute("""UPDATE t SET district_now = coalesce(
                      (SELECT d FROM votes9 WHERE cell = t.h3_9), (SELECT d FROM votes8 WHERE cell = t.h3_8),
                      (SELECT d FROM votes7 WHERE cell = t.h3_7))
                  WHERE h3_9 IS NOT NULL""")
    # How well a vote predicts a recorded district: votes from one agent layer,
    # scored on the other's recorded districts (same boundaries, held out).
    if len(agent_layers) >= 2:
        a, b = agent_layers[0], agent_layers[1]
        got = db.execute(f"""
            WITH v AS (SELECT h3_9 AS cell, mode(council_district) AS d FROM t
                       WHERE layer = '{b}' AND council_district IS NOT NULL AND h3_9 IS NOT NULL GROUP BY 1)
            SELECT count(*), count(*) FILTER (WHERE v.d = t.council_district)
            FROM t JOIN v ON v.cell = t.h3_9 WHERE t.layer = '{a}' AND t.council_district IS NOT NULL""").fetchone()
        return {"held_out_rows": got[0], "agreement": round(got[1] / got[0], 4) if got[0] else None,
                "votes_from": b, "scored_on": a}
    return {}


COVERAGE_SQL = """
SELECT year, string_agg(DISTINCT era, '' ORDER BY era) AS era, count(*) AS requests,
       min(requested_date) AS first_day, max(requested_date) AS last_day,
       round(avg(CASE WHEN closed_date IS NOT NULL THEN 1 ELSE 0 END), 3) AS has_closed_date,
       round(avg(CASE WHEN description IS NOT NULL THEN 1 ELSE 0 END), 3) AS has_description,
       round(avg(CASE WHEN geo_quality = 'source' THEN 1 ELSE 0 END), 3) AS located_by_city,
       round(avg(CASE WHEN geo_quality IN ('address_match', 'street_match') THEN 1 ELSE 0 END), 3) AS located_by_address,
       round(avg(CASE WHEN council_district IS NOT NULL THEN 1 ELSE 0 END), 3) AS has_recorded_district,
       round(avg(CASE WHEN type_mapping = 'as_filed' THEN 1 ELSE 0 END), 3) AS type_as_filed,
       round(avg(CASE WHEN type_mapping = 'crosswalk' THEN 1 ELSE 0 END), 3) AS type_crosswalked,
       round(avg(CASE WHEN type_mapping IN ('no_modern_type', 'unlisted') THEN 1 ELSE 0 END), 3) AS type_legacy_only,
       round(avg(CASE WHEN requested_hour IS NOT NULL THEN 1 ELSE 0 END), 3) AS has_time_of_day,
       round(avg(CASE WHEN info_only THEN 1 ELSE 0 END), 3) AS info_calls,
       -- 2010-2019: a resident calling again about the same request added a row under its number
       round(1 - count(DISTINCT rid) / count(*), 3) AS repeat_call_rows
FROM t WHERE year IS NOT NULL GROUP BY year ORDER BY year"""


def build(cfg: dict, raw_dir: Path, out: Path, crosswalk: Path | None = None) -> dict:
    t0 = time.time()
    layers = [l for l in cfg["layers"] if l.get("enabled")]
    agent_layers = [l["name"] for l in layers if l.get("agents")]
    xwalk = load_crosswalk(crosswalk) if crosswalk else {}
    modern = modern_types()
    stats = {"masked_rows": 0, "masked_values": 0, "unlisted": collections.Counter()}
    per_layer = {}
    db = duckdb.connect()
    for layer in layers:
        tbl = _layer_table(raw_dir, layer, modern, xwalk, stats)
        db.register("src", tbl)
        if layer is layers[0]:
            db.execute("CREATE TABLE t AS SELECT * FROM src")
        else:
            db.execute("INSERT INTO t SELECT * FROM src")
        db.unregister("src")
        per_layer[layer["name"]] = tbl.num_rows
        del tbl
    big = {k: v for k, v in stats["unlisted"].items() if v >= MIN_UNLISTED_ROWS}
    if big:
        raise BuildError("request types missing from the crosswalk (add them to config/service_crosswalk.csv; "
                         "scripts/draft_crosswalk.py drafts them): "
                         + "; ".join(f"{k} ({v:,} rows)" for k, v in sorted(big.items(), key=lambda kv: -kv[1])))
    db.execute("ALTER TABLE t ADD COLUMN district_now TINYINT")
    db.execute("UPDATE t SET status = NULL WHERE era <> 'E' AND status = 'OPEN'")

    placeholders = db.execute(f"""
        SELECT round(lat, 6) AS lat, round(lon, 6) AS lon, count(*) AS n,
               avg(CASE WHEN address IS NULL THEN 1 ELSE 0 END) AS no_address
        FROM t WHERE lat IS NOT NULL GROUP BY 1, 2
        HAVING count(*) >= {PLACEHOLDER_MIN_ROWS} AND no_address >= {PLACEHOLDER_NULL_ADDRESS_SHARE}
        ORDER BY n DESC""").fetchall()
    for lat, lon, _n, _share in placeholders:
        db.execute(f"""
            UPDATE t SET lat = NULL, lon = NULL, geo_quality = 'placeholder',
                         {', '.join(f'h3_{r} = NULL' for r in RESOLUTIONS)}
            WHERE round(lat, 6) = ? AND round(lon, 6) = ?""", [lat, lon])
    # The points most rows share, per era: a placeholder hiding behind real
    # addresses would pass the rule above, so the build reports them.
    shared = db.execute("""
        SELECT era, round(lat, 5), round(lon, 5), count(*) AS n FROM t WHERE lat IS NOT NULL
        GROUP BY 1, 2, 3 QUALIFY row_number() OVER (PARTITION BY era ORDER BY count(*) DESC) <= 3
        ORDER BY era, n DESC""").fetchall()

    geocode = _geocode(db, agent_layers)
    district = _district_now(db, agent_layers)

    s = db.execute("""
        SELECT count(*), count(DISTINCT rid), min(requested_date), max(requested_date),
               count(*) FILTER (WHERE geo_quality = 'source'),
               count(*) FILTER (WHERE geo_quality IN ('address_match', 'street_match')),
               count(*) FILTER (WHERE geo_quality = 'placeholder'),
               count(*) FILTER (WHERE lat IS NULL AND geo_quality <> 'placeholder'),
               count(*) FILTER (WHERE service_group = 'Other'),
               count(*) FILTER (WHERE type_mapping = 'crosswalk'),
               count(*) FILTER (WHERE type_mapping IN ('no_modern_type', 'unlisted')),
               count(*) FILTER (WHERE type_mapping = 'unlisted')
        FROM t""").fetchone()

    tmp = out.with_suffix(".parquet.tmp")
    db.execute(f"COPY (SELECT * EXCLUDE (addr_key) FROM t ORDER BY requested_date, layer, source_oid) TO '{tmp}' "
               "(FORMAT parquet, COMPRESSION zstd)")
    cov = out.with_name("coverage.parquet")
    cov_tmp = cov.with_suffix(".parquet.tmp")
    db.execute(f"COPY ({COVERAGE_SQL}) TO '{cov_tmp}' (FORMAT parquet)")
    tmp.replace(out)
    cov_tmp.replace(cov)
    legacy = s[9] + s[10]
    return {
        "rows": s[0], "distinct_rids": s[1], "date_min": s[2].isoformat(), "date_max": s[3].isoformat(),
        "geolocated": s[4] + s[5], "located_by_city": s[4], "located_by_address": s[5],
        "placeholder_rows": s[6], "no_location_rows": s[7], "ungrouped_rows": s[8],
        "placeholder_points": [{"lat": p[0], "lon": p[1], "rows": p[2]} for p in placeholders],
        "most_shared_points": [{"era": e, "lat": a, "lon": o, "rows": n} for e, a, o, n in shared],
        "types": {"crosswalked_rows": s[9], "legacy_only_rows": s[10], "unlisted_rows": s[11],
                  "legacy_rows_mapped_share": round(s[9] / legacy, 4) if legacy else None,
                  "unlisted_names": dict(stats["unlisted"].most_common(20))},
        "geocode": geocode, "district_now": district, "agent_layers": agent_layers,
        "masked_rows": stats["masked_rows"], "masked_values": stats["masked_values"],
        "layers": per_layer, "seconds": round(time.time() - t0, 1),
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("/app/config/sources.yaml"))
    ap.add_argument("--data", type=Path, default=Path("/app/data"))
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = args.data / "requests.parquet"
    stats = build(cfg, args.data / "raw", out, crosswalk=args.config.parent / "service_crosswalk.csv")

    manifest_path = args.data / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    fetched = {}
    for name in stats["layers"]:
        meta = args.data / "raw" / f"{name}.meta.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            fetched[name] = {k: m.get(k) for k in ("url", "rows", "fetched_at", "source_last_edit", "sha256")}
    manifest["requests"] = {
        "source": "Louisville Metro 311 service requests (LOJIC / Louisville Metro Government, ArcGIS FeatureServer)",
        "license": cfg.get("license"),
        **stats, "fetched": fetched, "parquet_sha256": sha256(out),
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    g = ", ".join(f"era {e} {v['rate']:.0%}" for e, v in stats["geocode"].items() if v.get("rate") is not None)
    print(f"requests.parquet: {stats['rows']:,} rows ({stats['geolocated']:,} located, "
          f"{stats['located_by_address']:,} of them from the address; {stats['placeholder_rows']:,} on placeholder "
          f"points) in {stats['seconds']}s" + (f"; geocoded {g}" if g else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
