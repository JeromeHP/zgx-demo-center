"""The 311 store: every request in DuckDB, plus the map queries.

Ported from wildfire-atlas/backend/atlas.py. The Parquet file is loaded into
an IN-MEMORY table at startup, then the connection is sealed: external access
off, configuration locked. That order is the point. Every query after startup
-- including SQL the model wrote -- runs against a database that cannot open a
file, reach the network, or turn either back on.

What changed from the wildfire version:
  - city scale: H3 res 7-10 instead of 3-6 (BIN_LEVELS)
  - a filtered view small enough to draw is drawn as real points sooner
    (POINT_BUDGET), so "illegal dumping in district 4" shows every request
    instead of hexes
  - requests with no usable location are counted, not silently dropped: the
    map reports how many matching requests it cannot place
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from backend import catalog
from backend.sqlguard import TABLE, guard_where

# (zoom below, h3 res). Measured the wildfire way: a hex roughly doubles on
# screen per zoom step and shrinks ~2.65x per H3 resolution (~1.4 zoom steps),
# so each switch keeps hexes ~20-50 px. Res 7 covers the county view.
BIN_LEVELS = ((10.0, 7), (11.4, 8), (12.8, 9), (14.2, 10))
POINTS_MIN_ZOOM = 11.0
POINT_BUDGET = 8_000
MAX_POINTS = 25_000
QUERY_TIMEOUT_S = 8.0
STATUSES = ("OPEN", "CLOSED")


@dataclass
class Filters:
    date_from: dt.date | None = None
    date_to: dt.date | None = None
    services: list[str] = field(default_factory=list)
    groups: list[str] = field(default_factory=list)
    districts: list[int] = field(default_factory=list)
    status: str | None = None
    where: str = ""  # model-proposed predicate; validated before use

    def sql(self, *, dates: bool = True) -> tuple[str, list]:
        """WHERE clause and parameters. Everything a viewer chose is a bound
        parameter; only `where` is SQL text, and it went through guard_where."""
        parts: list[str] = []
        params: list = []
        if dates and self.date_from is not None:
            parts.append("requested_date >= ?"); params.append(self.date_from)
        if dates and self.date_to is not None:
            parts.append("requested_date <= ?"); params.append(self.date_to)
        for col, values in (("service_name", self.services), ("service_group", self.groups),
                            ("council_district", self.districts)):
            if values:
                parts.append(f"{col} IN ({', '.join('?' * len(values))})")
                params.extend(values)
        if self.status:
            parts.append("status = ?"); params.append(self.status)
        if self.where:
            parts.append(f"({guard_where(self.where)})")
        return (" AND ".join(parts) or "TRUE"), params


def h3_res_for_zoom(zoom: float) -> int | None:
    """H3 resolution to bin at, or None to draw individual points."""
    for below, res in BIN_LEVELS:
        if zoom < below:
            return res
    return None


class QueryTimeout(RuntimeError):
    pass


class Store:
    def __init__(self, parquet: Path, as_of: dt.date | dict[str, dt.date] | None = None):
        """`as_of`: the day the status column describes -- when the city last
        republished the layer, not the end of the record. A 2025 request that is
        OPEN is open as of then. Per layer ({layer: date}) when known, since
        each year is republished separately; without it, the latest close
        date stands in."""
        self.path = Path(parquet)
        t0 = time.time()
        con = duckdb.connect(":memory:")
        con.execute("SET threads TO 8")
        con.execute(f"CREATE TABLE {TABLE} AS SELECT * FROM read_parquet(?)", [str(self.path)])
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        self._con = con
        self.load_s = time.time() - t0
        self.rows, self.geolocated, d0, d1 = con.execute(
            f"SELECT count(*), count(lat), min(requested_date), max(requested_date) FROM {TABLE}").fetchone()
        self.date_range = (d0, d1)
        self.as_of_by_layer: dict[str, dt.date] = dict(as_of) if isinstance(as_of, dict) else {}
        if isinstance(as_of, dt.date):
            self.as_of = as_of
        else:
            self.as_of = (max(self.as_of_by_layer.values()) if self.as_of_by_layer else None) \
                or con.execute(f"SELECT max(closed_date) FROM {TABLE}").fetchone()[0] or d1
        self.layers = [r[0] for r in con.execute(f"SELECT DISTINCT layer FROM {TABLE} ORDER BY 1").fetchall()]
        self.services = [{"name": r[0], "group": r[1], "n": r[2]} for r in con.execute(
            f"SELECT service_name, any_value(service_group), count(*) FROM {TABLE} "
            "WHERE service_name IS NOT NULL GROUP BY 1 ORDER BY 3 DESC").fetchall()]
        self._svc_index = {s["name"]: i for i, s in enumerate(self.services)}
        self.districts = [r[0] for r in con.execute(
            f"SELECT DISTINCT council_district FROM {TABLE} WHERE council_district IS NOT NULL ORDER BY 1").fetchall()]
        self.channels = [r[0] for r in con.execute(
            f"SELECT channel FROM {TABLE} WHERE channel IS NOT NULL GROUP BY 1 ORDER BY count(*) DESC").fetchall()]
        # A week bucket reads well across a year or two; a decade needs months.
        span = (d1 - d0).days if d0 and d1 else 0
        self.bucket = "week" if span <= 3 * 366 else "month"

    # -- execution ----------------------------------------------------------

    def run(self, sql: str, params: list | None = None, timeout: float = QUERY_TIMEOUT_S):
        """Execute on a private cursor; interrupt it if it runs past `timeout`.
        Returns (columns, rows, elapsed_ms)."""
        cur = self._con.cursor()
        timer = threading.Timer(timeout, cur.interrupt)
        timer.start()
        t0 = time.time()
        try:
            rel = cur.execute(sql, params or [])
            cols = [d[0] for d in rel.description]
            rows = rel.fetchall()
        except duckdb.InterruptException:
            raise QueryTimeout(f"query exceeded {timeout:.0f}s and was stopped") from None
        finally:
            timer.cancel()
            cur.close()
        return cols, rows, (time.time() - t0) * 1000

    # -- map queries --------------------------------------------------------

    def map(self, f: Filters, bbox: tuple[float, float, float, float] | None, zoom: float) -> dict:
        where, params = f.sql()
        # Requests the map cannot place, under the same filters: reported, not hidden.
        _, unm, _ = self.run(f"SELECT count(*) FROM {TABLE} WHERE {where} AND lat IS NULL", params)
        where += " AND lat IS NOT NULL"
        if bbox:
            w, s, e, n = bbox
            where += " AND lon BETWEEN ? AND ? AND lat BETWEEN ? AND ?"
            params = params + [w, e, s, n]
        res = h3_res_for_zoom(zoom)
        if res is not None and zoom >= POINTS_MIN_ZOOM:
            _, cnt, _ = self.run(f"SELECT count(*) FROM {TABLE} WHERE {where}", params)
            if cnt[0][0] <= POINT_BUDGET:
                res = None
        if res is not None:
            _, rows, ms = self.run(
                f"SELECT h3_{res} AS cell, count(*) AS n, count(*) FILTER (WHERE status = 'OPEN') AS open "
                f"FROM {TABLE} WHERE {where} GROUP BY 1", params)
            return {
                "mode": "bins", "res": res, "ms": round(ms, 1),
                "cell": [format(r[0], "x") for r in rows],
                "count": [r[1] for r in rows], "open": [r[2] for r in rows],
                "total": sum(r[1] for r in rows), "unmapped": unm[0][0],
            }
        _, rows, ms = self.run(
            f"SELECT rid, lon, lat, service_name, status, count(*) OVER () AS total "
            f"FROM {TABLE} WHERE {where} ORDER BY requested_date DESC, source_oid DESC LIMIT {MAX_POINTS}", params)
        total = rows[0][5] if rows else 0
        return {
            "mode": "points", "ms": round(ms, 1),
            "id": [r[0] for r in rows],
            "lon": [round(r[1], 6) for r in rows],
            "lat": [round(r[2], 6) for r in rows],
            # Index into summary()["services"]: the browser names the type
            # without 25k repeated strings on the wire.
            "svc": [self._svc_index.get(r[3], -1) for r in rows],
            "open": [1 if r[4] == "OPEN" else 0 for r in rows],
            "total": total, "truncated": total > len(rows), "unmapped": unm[0][0],
        }

    def timeline(self, f: Filters) -> dict:
        """Counts per week (or month) under every filter EXCEPT the date range,
        so the histogram always spans the whole record and the range highlights it."""
        where, params = f.sql(dates=False)
        _, rows, ms = self.run(
            f"SELECT date_trunc('{self.bucket}', requested_date) AS t, count(*), "
            f"count(*) FILTER (WHERE status = 'OPEN') FROM {TABLE} WHERE {where} GROUP BY 1 ORDER BY 1", params)
        return {"bucket": self.bucket, "t": [r[0].isoformat() for r in rows],
                "count": [r[1] for r in rows], "open": [r[2] for r in rows], "ms": round(ms, 1)}

    def request(self, rid: str) -> dict | None:
        cols, rows, _ = self.run(
            f"SELECT rid, service_name, service_group, status, requested_date, closed_date, days_to_close, "
            f"agency, channel, description, address, zip, council_district, lat, lon, geo_quality, layer "
            f"FROM {TABLE} WHERE rid = ? LIMIT 1", [rid])
        if not rows:
            return None
        return {c: (v.isoformat() if hasattr(v, "isoformat") else v) for c, v in zip(cols, rows[0])}

    def summary(self) -> dict:
        _, rows, _ = self.run(f"SELECT count(*) FILTER (WHERE status = 'OPEN'), "
                              f"count(*) FILTER (WHERE info_only) FROM {TABLE}")
        return {
            "requests": self.rows, "geolocated": self.geolocated, "open": rows[0][0], "info_only": rows[0][1],
            "status_as_of": self.as_of.isoformat() if self.as_of else None,
            "status_as_of_by_layer": {k: v.isoformat() for k, v in self.as_of_by_layer.items()},
            "date_min": self.date_range[0].isoformat() if self.date_range[0] else None,
            "date_max": self.date_range[1].isoformat() if self.date_range[1] else None,
            "bucket": self.bucket, "services": self.services, "groups": list(catalog.GROUP_NAMES),
            "districts": self.districts, "statuses": list(STATUSES), "channels": self.channels,
        }
