"""Where fire data comes from -- the seam the real-time layer plugs into.

Phase 1 has exactly one source: the FPA-FOD history loaded by atlas.Atlas. It
is described here, not implemented here, because it is static and lives in
DuckDB.

Phase 2 (live) sources implement `FireSource` and are polled by the BACKEND on
a schedule, cached under data/live/, and served to the browser from that cache.
The browser never calls a third party: that keeps the page working offline
(with a stale banner) and keeps API keys off the client. Planned:
  - NIFC WFIGS current incident locations + perimeters (ArcGIS, no key)
  - NASA FIRMS VIIRS/MODIS near-real-time hotspots (needs FIRMS_MAP_KEY)

The one rule every source obeys: a feature carries the time it was FETCHED,
and the UI labels anything older than the source's poll interval as stale. A
cached feed is never presented as live.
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
    features: list[dict]  # GeoJSON Feature dicts


class FireSource(Protocol):
    info: SourceInfo
    poll_seconds: int

    async def fetch(self) -> Snapshot: ...


HISTORICAL = SourceInfo(
    id="fpa-fod",
    name="Spatial wildfire occurrence data for the United States, 1992-2020 [FPA_FOD_20221014] (6th ed.)",
    url="https://doi.org/10.2737/RDS-2013-0009.6",
    license="Public domain (USDA Forest Service Research Data Archive); cite Short, K.C. 2022",
    live=False,
    coverage="United States, 1992-2020",
)

# Phase 2 registers live sources here.
LIVE_SOURCES: list[FireSource] = []
