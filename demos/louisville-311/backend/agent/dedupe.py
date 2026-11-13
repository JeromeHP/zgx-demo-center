"""Possible duplicates: open requests near a new one.

An in-memory index from H3 res-9 cell to open work items, built once per
session. A query looks at the item's cell and its ring of neighbours (k=1,
~500 m across), keeps those within the playbook's radius and time window,
and adds any open item at the same normalised address.

For a BLIND item (its filed type hidden from the model) the search is
type-agnostic: filtering candidates by the filed type would tell the model
what the city filed. Same address + same type within the window is a
certain duplicate and is linked by rule; anything else is a candidate the
model judges and, if it says duplicate, a person confirms.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict

import h3

from backend.agent.world import WorkItem
from backend.dispatch import travel

OPEN_STATES = {"new", "auto", "review", "routed", "scheduled", "booked", "deferred", "transferred", "escalated"}


class OpenIndex:
    def __init__(self):
        self._cells: dict[str, list[WorkItem]] = defaultdict(list)
        self._addr: dict[str, list[WorkItem]] = defaultdict(list)

    def add(self, item: WorkItem) -> None:
        if item.h3_9:
            self._cells[item.h3_9].append(item)
        if item.addr_key:
            self._addr[item.addr_key].append(item)

    def __len__(self) -> int:
        return sum(len(v) for v in self._cells.values())

    def candidates(self, item: WorkItem, *, radius_m: int, window_days: int, same_type: str | None = None,
                   limit: int = 3) -> list[tuple[WorkItem, int, int]]:
        """[(other, metres, days apart)] nearest first; excludes the item itself."""
        pool: dict[str, WorkItem] = {}
        if item.h3_9:
            for cell in h3.grid_disk(item.h3_9, 1):
                for o in self._cells.get(cell, ()):
                    pool[o.ref] = o
        if item.addr_key:
            for o in self._addr.get(item.addr_key, ()):
                pool[o.ref] = o
        out = []
        for o in pool.values():
            if o.ref == item.ref or o.state not in OPEN_STATES or o.duplicate_of:
                continue
            if same_type and (o.svc or o.svc_filed) != same_type:
                continue
            days = abs((item.requested - o.requested).days)
            if days > window_days or o.requested > item.requested:
                continue
            same_addr = item.addr_key is not None and o.addr_key == item.addr_key
            if item.lat is not None and o.lat is not None:
                m = int(travel.km((item.lat, item.lon), (o.lat, o.lon)) * 1000)
            else:
                m = 0 if same_addr else 10**9
            if m <= radius_m or same_addr:
                out.append((o, m, days))
        out.sort(key=lambda t: (t[1], t[2], t[0].ref))
        return out[:limit]


def certain_duplicate(item: WorkItem, other: WorkItem, svc: str | None, window_days: int) -> bool:
    """Same normalised address, same type, inside the window: no judgment needed."""
    return (item.addr_key is not None and item.addr_key == other.addr_key and svc is not None
            and (other.svc or other.svc_filed) == svc
            and abs((item.requested - other.requested).days) <= window_days)


def days_between(a: dt.date, b: dt.date) -> int:
    return abs((a - b).days)
