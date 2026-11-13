"""Appointment slots: Large Item pickups booked into zone-day capacity.

Real 2025 Large Item Appointments closed a median 6 days (80th percentile 9)
after the request -- they are booked, not dispatched. Each request is placed
in the earliest working day at least `lead_days` after it was made (and not
before the plan date) whose zone still has a slot. A zone is the program's
nearest SIMULATED depot. The jobs whose slot is the plan date become stops
on that day's routes; the rest are booked for later and shown as such.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter

from backend.dispatch import travel
from backend.dispatch.model import Job

DAYS = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}


def zone_of(job: Job, depots) -> str:
    return min(depots, key=lambda d: travel.km(job.point, (d.lat, d.lon))).id


def allocate(jobs: list[Job], depots, plan_date: dt.date, cfg: dict, horizon_days: int = 30) -> dict:
    """{job_id: (date, zone)} for every job that fits within the horizon; the
    rest are returned under "unbooked"."""
    workdays = {DAYS[d] for d in cfg.get("days", ["Mon", "Tue", "Wed", "Thu", "Fri"])}
    per = int(cfg["slots_per_zone_day"])
    lead = int(cfg.get("lead_days", 2))
    used: Counter = Counter()
    booked, unbooked = {}, []
    for j in sorted(jobs, key=lambda j: (j.requested or plan_date, j.id)):
        zone = zone_of(j, depots)
        day = max(plan_date, (j.requested or plan_date) + dt.timedelta(days=lead))
        for _ in range(horizon_days):
            if day.weekday() in workdays and used[(day, zone)] < per:
                used[(day, zone)] += 1
                booked[j.id] = (day, zone)
                break
            day += dt.timedelta(days=1)
        else:
            unbooked.append(j.id)
    return {"booked": booked, "unbooked": unbooked,
            "load": {f"{d.isoformat()}|{z}": n for (d, z), n in sorted(used.items())}}
