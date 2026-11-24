"""Hotspots: nearby reports of the same kind become one sweep stop.

Illegal dumping repeats at the same spots (one 2025 address was reported 10
times), and mosquito and litter complaints cluster. A sweep sends one crew
to a cluster once instead of once per report.

Clustering is by distance, not by grid cell: two reports 40 m apart can sit
in different H3 cells, and a cell-only grouping would split them. Seeds are
taken from the densest res-9 cells first; each seed's cluster is every
unclustered job of the same type within `radius_m` (H3 is only the index
that finds neighbours fast). A cluster's on-site time is the playbook's
service time plus 10 minutes per extra report, capped at 2 h.
"""

from __future__ import annotations

from collections import defaultdict

import h3

from backend.dispatch import travel
from backend.dispatch.model import PRIORITY_RANK, Job

RES = 9
EXTRA_PER_REPORT = 10
CAP_MIN = 120


def find(jobs: list[Job], min_size: int = 3, radius_m: int = 200) -> list[dict]:
    """Candidate hotspots, largest first: {id, type, n, lat, lon, members}."""
    cells: dict[str, list[Job]] = defaultdict(list)
    cell_of = {}
    for j in jobs:
        c = h3.latlng_to_cell(j.lat, j.lon, RES)
        cells[c].append(j)
        cell_of[j.id] = c
    taken: set[str] = set()
    out = []
    seeds = sorted(jobs, key=lambda j: (-len(cells[cell_of[j.id]]), j.id))
    for seed in seeds:
        if seed.id in taken:
            continue
        near = [o for c in h3.grid_disk(cell_of[seed.id], 1) for o in cells.get(c, ())
                if o.id not in taken and o.type == seed.type
                and travel.km(seed.point, o.point) * 1000 <= radius_m]
        if len(near) < min_size:
            continue
        taken.update(o.id for o in near)
        lat = sum(o.lat for o in near) / len(near)
        lon = sum(o.lon for o in near) / len(near)
        out.append({"type": seed.type, "n": len(near), "lat": lat, "lon": lon, "members": sorted(o.id for o in near)})
    out.sort(key=lambda c: (-c["n"], c["members"][0]))
    # Ids are positional and unique. (Not the H3 cell: at res 9 the last hex
    # digits are padding, so a suffix of the cell id collides -- and two
    # sweep stops with one id silently lose one cluster's requests.)
    for k, c in enumerate(out):
        c["id"] = f"HS{k + 1:03d}-{''.join(w[0] for w in c['type'].split())[:3].upper()}"
    return out


def merge(jobs: list[Job], cluster: dict) -> list[Job]:
    """Replace a cluster's member jobs with one sweep stop."""
    members = [j for j in jobs if j.id in set(cluster["members"])]
    if len(members) < 2:
        return jobs
    base = min(j.service_min for j in members)
    stop = Job(id=cluster["id"], lat=cluster["lat"], lon=cluster["lon"],
               service_min=min(CAP_MIN, base + EXTRA_PER_REPORT * (len(members) - 1)),
               priority=min((j.priority for j in members), key=PRIORITY_RANK.get),
               due=min((j.due for j in members if j.due), default=None),
               requested=min((j.requested for j in members if j.requested), default=None),
               type=cluster["type"], members=tuple(sorted(m for j in members for m in (j.members or (j.id,)))))
    keep = [j for j in jobs if j.id not in set(cluster["members"])]
    return keep + [stop]


def unpack(job: Job) -> tuple[str, ...]:
    return job.members or (job.id,)

