"""The historical fire store: FPA-FOD in DuckDB, plus the map queries.

The Parquet file is loaded into an IN-MEMORY table at startup, then the
connection is sealed: external access off, configuration locked. That order is
the point. Every query after startup -- including SQL the model wrote -- runs
against a database that cannot open a file, reach the network, or turn either
back on. 2.3M rows is ~0.3 GB resident, which this box does not notice.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

try:
    from sqlguard import TABLE, guard_where
except ImportError:  # pragma: no cover - `uvicorn backend.main:app` launch style
    from backend.sqlguard import TABLE, guard_where

# Zoom thresholds (MapLibre zoom) for bins -> points, measured in a render:
# a res-3 hex is ~30 px at zoom 3.6, a hex doubles on screen per zoom step and
# shrinks ~2.65x per H3 resolution. Switching ~0.8 zoom past each res's 30 px
# point keeps every hex roughly 20-50 px. Past the last, a viewport is ~2.5
# degrees wide and individual fires are few enough to draw as themselves.
BIN_LEVELS = ((4.4, 3), (5.8, 4), (7.2, 5), (8.6, 6))  # (zoom below, h3 res)
MAX_POINTS = 25_000
QUERY_TIMEOUT_S = 8.0

CAUSE_CLASSES = ("Human", "Natural", "Missing data/not specified/undetermined")
SIZE_CLASSES = ("A", "B", "C", "D", "E", "F", "G")


@dataclass
class Filters:
    year_min: int | None = None
    year_max: int | None = None
    cause_classes: list[str] = field(default_factory=list)
    causes: list[str] = field(default_factory=list)
    states: list[str] = field(default_factory=list)
    min_acres: float | None = None
    where: str = ""  # model-proposed predicate; validated before use

    def sql(self, *, years: bool = True) -> tuple[str, list]:
        """WHERE clause and parameters. Everything a viewer typed is a bound
        parameter; only `where` is SQL text, and it went through guard_where."""
        parts: list[str] = []
        params: list = []
        if years and self.year_min is not None:
            parts.append("year >= ?"); params.append(int(self.year_min))
        if years and self.year_max is not None:
            parts.append("year <= ?"); params.append(int(self.year_max))
        for col, values in (("cause_class", self.cause_classes), ("cause", self.causes), ("state", self.states)):
            if values:
                parts.append(f"{col} IN ({', '.join('?' * len(values))})")
                params.extend(values)
        if self.min_acres:
            parts.append("acres >= ?"); params.append(float(self.min_acres))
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


class Atlas:
    def __init__(self, parquet: Path):
        self.path = Path(parquet)
        t0 = time.time()
        con = duckdb.connect(":memory:")
        con.execute("SET threads TO 8")
        con.execute(f"CREATE TABLE {TABLE} AS SELECT * FROM read_parquet(?)", [str(self.path)])
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        self._con = con
        self.load_s = time.time() - t0
        self.rows = con.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0]
        self.year_range = con.execute(f"SELECT min(year), max(year) FROM {TABLE}").fetchone()
        self.causes = [r[0] for r in con.execute(
            f"SELECT cause FROM {TABLE} GROUP BY 1 ORDER BY count(*) DESC").fetchall()]
        self.states = [r[0] for r in con.execute(
            f"SELECT state FROM {TABLE} GROUP BY 1 ORDER BY 1").fetchall()]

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

    def fires(self, f: Filters, bbox: tuple[float, float, float, float] | None, zoom: float) -> dict:
        where, params = f.sql()
        if bbox:
            w, s, e, n = bbox
            where += " AND lon BETWEEN ? AND ? AND lat BETWEEN ? AND ?"
            params += [w, e, s, n]
        res = h3_res_for_zoom(zoom)
        if res is not None:
            cols, rows, ms = self.run(
                f"SELECT h3_{res} AS cell, count(*) AS n, sum(acres) AS acres "
                f"FROM {TABLE} WHERE {where} GROUP BY 1", params)
            return {
                "mode": "bins", "res": res, "ms": round(ms, 1),
                "cell": [format(r[0], "x") for r in rows],
                "count": [r[1] for r in rows],
                "acres": [round(r[2] or 0, 1) for r in rows],
                "total_fires": sum(r[1] for r in rows),
            }
        cols, rows, ms = self.run(
            f"SELECT fod_id, lon, lat, acres, cause_class, count(*) OVER () AS total "
            f"FROM {TABLE} WHERE {where} ORDER BY acres DESC LIMIT {MAX_POINTS}", params)
        total = rows[0][5] if rows else 0
        return {
            "mode": "points", "ms": round(ms, 1),
            "id": [r[0] for r in rows],
            "lon": [round(r[1], 5) for r in rows],
            "lat": [round(r[2], 5) for r in rows],
            "acres": [r[3] for r in rows],
            "cls": [CAUSE_CLASSES.index(r[4]) if r[4] in CAUSE_CLASSES else 2 for r in rows],
            "total_fires": total,
            "truncated": total > len(rows),
        }

    def timeline(self, f: Filters) -> dict:
        """Per-year totals under every filter EXCEPT the year range, so the
        histogram always spans the whole record and the slider highlights it."""
        where, params = f.sql(years=False)
        _, rows, ms = self.run(
            f"SELECT year, count(*), sum(acres) FROM {TABLE} WHERE {where} GROUP BY 1 ORDER BY 1", params)
        return {"year": [r[0] for r in rows], "count": [r[1] for r in rows],
                "acres": [round(r[2] or 0) for r in rows], "ms": round(ms, 1)}

    def fire(self, fod_id: int) -> dict | None:
        cols, rows, _ = self.run(
            f"SELECT fod_id, name, year, discovery_date, cont_date, cause_class, cause, acres, "
            f"size_class, state, county, agency, unit_name, owner, lat, lon "
            f"FROM {TABLE} WHERE fod_id = ?", [int(fod_id)])
        if not rows:
            return None
        return {c: (v.isoformat() if hasattr(v, "isoformat") else v) for c, v in zip(cols, rows[0])}

    def summary(self) -> dict:
        _, rows, _ = self.run(f"SELECT count(*), sum(acres) FROM {TABLE}")
        return {"fires": rows[0][0], "acres": round(rows[0][1] or 0),
                "year_min": self.year_range[0], "year_max": self.year_range[1],
                "causes": self.causes, "states": self.states,
                "cause_classes": list(CAUSE_CLASSES), "size_classes": list(SIZE_CLASSES)}
