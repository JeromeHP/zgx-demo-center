"""FPA-FOD SQLite -> data/fires.parquet (run once at install, inside the image).

    docker run --rm -v "$PWD/data:/app/data" wildfire-atlas-demo:latest \
        python -m backend.build_dataset /app/data/raw/FPA_FOD_20221014.sqlite

Runs in the container so the host needs no new Python packages. Reads the
SQLite with the stdlib (no SpatiaLite needed -- the table carries plain
LATITUDE/LONGITUDE columns next to its geometry blob), adds H3 cells at every
resolution the map bins at, and writes Parquet via DuckDB. Idempotent: it
writes to a temp file and renames, so an interrupted run never leaves a
half-written fires.parquet that the app would load.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import duckdb
import h3
import pyarrow as pa

RESOLUTIONS = (3, 4, 5, 6)

SOURCE_COLS = (
    "FOD_ID, FIRE_NAME, FIRE_YEAR, DISCOVERY_DATE, DISCOVERY_DOY, CONT_DATE, "
    "NWCG_CAUSE_CLASSIFICATION, NWCG_GENERAL_CAUSE, FIRE_SIZE, FIRE_SIZE_CLASS, "
    "LATITUDE, LONGITUDE, STATE, FIPS_NAME, COUNTY, NWCG_REPORTING_AGENCY, "
    "NWCG_REPORTING_UNIT_NAME, OWNER_DESCR"
)


def _date(s: str | None) -> dt.date | None:
    # Source format is US month/day/year without padding: '2/2/2005'.
    if not s:
        return None
    try:
        m, d, y = s.split("/")
        return dt.date(int(y), int(m), int(d))
    except (ValueError, TypeError):
        return None


def build(sqlite_path: Path, out: Path) -> dict:
    t0 = time.time()
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    rows = con.execute(f"SELECT {SOURCE_COLS} FROM Fires").fetchall()
    con.close()

    cols: dict[str, list] = {k: [] for k in (
        "fod_id", "name", "year", "discovery_date", "month", "discovery_doy", "cont_date",
        "cause_class", "cause", "acres", "size_class", "lat", "lon", "state", "county",
        "agency", "unit_name", "owner", *(f"h3_{r}" for r in RESOLUTIONS))}
    for (fod, name, year, disc, doy, cont, ccls, cause, size, scls, lat, lon, state,
         fips_name, county, agency, unit, owner) in rows:
        d = _date(disc)
        cols["fod_id"].append(fod)
        cols["name"].append(name.strip().title() if name else None)
        cols["year"].append(year)
        cols["discovery_date"].append(d)
        cols["month"].append(d.month if d else None)
        cols["discovery_doy"].append(doy)
        cols["cont_date"].append(_date(cont))
        cols["cause_class"].append(ccls)
        cols["cause"].append(cause)
        cols["acres"].append(size)
        cols["size_class"].append(scls)
        cols["lat"].append(lat)
        cols["lon"].append(lon)
        cols["state"].append(state)
        # FIPS_NAME is the clean county name; COUNTY is free text or a code.
        cols["county"].append(fips_name or county)
        cols["agency"].append(agency)
        cols["unit_name"].append(unit)
        cols["owner"].append(owner)
        for r in RESOLUTIONS:
            cols[f"h3_{r}"].append(h3.str_to_int(h3.latlng_to_cell(lat, lon, r)))

    schema = {f"h3_{r}": pa.uint64() for r in RESOLUTIONS}
    table = pa.table({k: pa.array(v, type=schema.get(k)) for k, v in cols.items()})
    tmp = out.with_suffix(".parquet.tmp")
    db = duckdb.connect()
    db.register("src", table)
    db.execute(f"COPY (SELECT * FROM src ORDER BY year, discovery_doy) TO '{tmp}' "
               "(FORMAT parquet, COMPRESSION zstd)")
    tmp.replace(out)
    return {"rows": len(rows), "seconds": round(time.time() - t0, 1)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str]) -> int:
    sqlite_path = Path(argv[1]) if len(argv) > 1 else Path("/app/data/raw/FPA_FOD_20221014.sqlite")
    data_dir = Path(argv[2]) if len(argv) > 2 else Path("/app/data")
    out = data_dir / "fires.parquet"
    stats = build(sqlite_path, out)
    manifest_path = data_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest["fires"] = {
        "source": "USFS FPA-FOD 6th ed. (RDS-2013-0009.6), FPA_FOD_20221014.sqlite",
        "rows": stats["rows"], "parquet_sha256": sha256(out),
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"fires.parquet: {stats['rows']:,} rows in {stats['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
