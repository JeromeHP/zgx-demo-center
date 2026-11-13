"""Where 311 data comes from -- the seam the live feed plugs into.

Ported from wildfire-atlas/backend/sources/__init__.py, whose LIVE_SOURCES
is still empty; this demo's 2026 weekly feed (Phase 5) is the first real
implementation of the protocol.

Phase 1 has one source: the historical layers fetched at install
(config/sources.yaml) and loaded by store.Store. It is described here, not
implemented here, because it is static and lives in DuckDB.

Phase 5 adds `metro_311_2026` as a live source: polled by the BACKEND,
incremental (only ObjectIds newer than the cached max), cached under
runtime/live/, and served to the browser from that cache. The browser never
calls a third party.

The one rule every source obeys: a record carries the time it was FETCHED,
and the UI labels anything older than the source's poll interval as stale. A
cached feed is never presented as live. The city republishes weekly (Sundays),
so "live" here means "as of the latest weekly drop", and the UI says which.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class SourceInfo:
    id: str
    name: str
    url: str
    license: str
    live: bool
    coverage: str


@dataclass
class Snapshot:
    source: str
    fetched_at: datetime
    records: list[dict]  # unified rows (backend/build/eras.py UNIFIED_KEYS)


class RequestSource(Protocol):
    info: SourceInfo
    poll_seconds: int

    async def fetch(self) -> Snapshot: ...


HISTORICAL = SourceInfo(
    id="lojic-metro311",
    name="Louisville Metro KY - Metro 311 Service Requests (LOJIC / Louisville Metro Government)",
    url="https://catalog.data.gov/dataset/louisville-metro-ky-metro-311-service-request-2025",
    license="Louisville Metro open data terms of use",
    live=False,
    coverage="Louisville / Jefferson County, KY; years per config/sources.yaml",
)

# Phase 5 registers the 2026 weekly feed here.
LIVE_SOURCES: list[RequestSource] = []
