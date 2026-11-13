"""data/raw/*.jsonl.gz -> data/requests.parquet (run at install, inside the image).

    docker run --rm -v "$PWD/data:/app/data" louisville-311-demo:latest \
        python -m backend.build.build_dataset

Ported from wildfire-atlas/backend/build_dataset.py: rows are adapted in
Python, H3 cells added at every resolution the map bins at, and the Parquet
written by DuckDB to a temp file and renamed, so an interrupted run never
leaves a half-written file the app would load.

Three things happen here that the raw data needs and the app must not redo:
  - contact details in descriptions are masked (pii_mask.py)
  - the request type is assigned its map group (catalog.py)
  - placeholder coordinates are removed. In 2025, 53,951 rows -- every NSR
    info call and 7.7k requests logged with no address -- sit on ONE point,
    38.2834688,-85.7406571. Drawn as-is that is the biggest "hotspot" in the
    city, and it is fake. A point is a placeholder when PLACEHOLDER_MIN_ROWS
    or more rows share it and nearly all of them have no address; those rows
    keep their record but lose their coordinates (geo_quality='placeholder').
"""

from __future__ import annotations

import argparse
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
from backend.build.eras import ADAPTERS, UNIFIED_KEYS
from backend.pii_mask import mask

RESOLUTIONS = (7, 8, 9, 10)
PLACEHOLDER_MIN_ROWS = 500
PLACEHOLDER_NULL_ADDRESS_SHARE = 0.9

COLUMN_TYPES = {
    "source_oid": pa.int64(), "requested_date": pa.date32(), "closed_date": pa.date32(),
    "year": pa.int16(), "month": pa.int8(), "days_to_close": pa.int32(), "council_district": pa.int8(),
    "lat": pa.float64(), "lon": pa.float64(), "info_only": pa.bool_(),
    **{f"h3_{r}": pa.uint64() for r in RESOLUTIONS},
}


def _rows(raw_dir: Path, layer: dict):
    path = raw_dir / f"{layer['name']}.jsonl.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- run: python -m backend.build.fetch")
    adapter = ADAPTERS[layer["era"]]
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            yield adapter(rec["a"], rec.get("g"), layer["name"])


def build(cfg: dict, raw_dir: Path, out: Path) -> dict:
    t0 = time.time()
    cols: dict[str, list] = {k: [] for k in (
        *UNIFIED_KEYS, "year", "month", "days_to_close", "service_name", "service_group", "info_only",
        *(f"h3_{r}" for r in RESOLUTIONS))}
    per_layer, masked_rows, masked_hits = {}, 0, 0

    for layer in (l for l in cfg["layers"] if l.get("enabled")):
        n = 0
        for row in _rows(raw_dir, layer):
            req, closed = row["requested_date"], row["closed_date"]
            row["description"], hits = mask(row["description"])
            masked_rows += hits > 0
            masked_hits += hits
            # Phase 1: era E names ARE the modern taxonomy. Phase 3 routes
            # A-D through the reviewed crosswalk here.
            svc = row["service_name_raw"]
            for k in UNIFIED_KEYS:
                cols[k].append(row[k])
            cols["year"].append(req.year if req else None)
            cols["month"].append(req.month if req else None)
            cols["days_to_close"].append((closed - req).days if (req and closed and closed >= req) else None)
            cols["service_name"].append(svc)
            cols["service_group"].append(catalog.group_of(svc))
            cols["info_only"].append(catalog.is_info_only(svc))
            for r in RESOLUTIONS:
                cols[f"h3_{r}"].append(
                    h3.str_to_int(h3.latlng_to_cell(row["lat"], row["lon"], r)) if row["lat"] is not None else None)
            n += 1
        if n < layer["min_rows"]:
            raise ValueError(f"{layer['name']}: built {n:,} rows, below min_rows {layer['min_rows']:,}")
        per_layer[layer["name"]] = n

    table = pa.table({k: pa.array(v, type=COLUMN_TYPES.get(k)) for k, v in cols.items()})
    db = duckdb.connect()
    db.register("src", table)
    db.execute("CREATE TABLE t AS SELECT * FROM src")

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

    stats = db.execute("""
        SELECT count(*), count(DISTINCT rid), min(requested_date), max(requested_date),
               count(*) FILTER (WHERE geo_quality = 'source'),
               count(*) FILTER (WHERE geo_quality = 'placeholder'),
               count(*) FILTER (WHERE geo_quality = 'none'),
               count(*) FILTER (WHERE service_group = 'Other')
        FROM t""").fetchone()

    tmp = out.with_suffix(".parquet.tmp")
    db.execute(f"COPY (SELECT * FROM t ORDER BY requested_date, layer, source_oid) TO '{tmp}' "
               "(FORMAT parquet, COMPRESSION zstd)")
    tmp.replace(out)
    return {
        "rows": stats[0], "distinct_rids": stats[1],
        "date_min": stats[2].isoformat(), "date_max": stats[3].isoformat(),
        "geolocated": stats[4], "placeholder_rows": stats[5], "no_location_rows": stats[6],
        "ungrouped_rows": stats[7],
        "placeholder_points": [{"lat": p[0], "lon": p[1], "rows": p[2]} for p in placeholders],
        "masked_rows": masked_rows, "masked_values": masked_hits,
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
    stats = build(cfg, args.data / "raw", out)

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
    print(f"requests.parquet: {stats['rows']:,} rows ({stats['geolocated']:,} geolocated, "
          f"{stats['placeholder_rows']:,} on placeholder points) in {stats['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
