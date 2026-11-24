"""The agents' only window onto the 311 record -- built so a replay cannot leak.

Every query here returns the columns an agent may see (what was known when
the request was made: type as filed, description, place) and NOTHING about
what happened next (closed_date, status, agency, days_to_close). Those go to
a separate Truth map that only the scorer reads.

Replay day D:
  arrivals(D)            requests made on D, in the city's own order (ObjectId)
  open_at_start(D, types) resolution/appointment requests open when D began:
                          requested before D and not closed before D
  handoff_queue(D, types, window)
                          handoff types close their SR the day they are passed
                          to a department, so the data has no backlog for them;
                          the recent arrivals stand in as a SIMULATED work-order
                          queue (labelled as such in the UI)
Live:
  open_now(types)         every request still OPEN as of each layer's republish
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

AGENT_COLUMNS = ("rid, requested_date, service_name, description, address, zip, council_district, "
                 "lat, lon, h3_9, layer, source_oid")
TRUTH_COLUMNS = "rid, service_name, agency, closed_date, status"

# Descriptions too thin to classify from: the type must come from what was filed.
_BOILERPLATE = re.compile(r"^(?:courtesy\s+)?(?:lia|large item(?: appointment)?)(?:\s+appointment)?\.?$"
                          r"|^one time courtesy\.?$|^email received:?$", re.I)


def usable_description(desc: str | None) -> bool:
    if not desc:
        return False
    s = desc.strip()
    return len(s.split()) >= 3 and not _BOILERPLATE.match(s)


def norm_address(addr: str | None) -> str | None:
    """'2044 MIDLAND AVE 4' and '2044 Midland Ave' -> '2044 MIDLAND AVE'."""
    if not addr:
        return None
    s = re.sub(r"\s+", " ", addr.upper()).strip()
    s = re.sub(r"\s+(?:APT|UNIT|STE|SUITE|#)\s*\S+$", "", s)
    s = re.sub(r"(\b(?:AVE|ST|RD|DR|LN|CT|PL|BLVD|PKWY|WAY|CIR|TER|TRL|HWY|PIKE)\b)\s+\d+[A-Z]?$", r"\1", s)
    return s


@dataclass
class WorkItem:
    ref: str                      # session-local id ("W0042") -- the only id a prompt ever shows
    rid: str
    origin: str                   # arrival | backlog | handoff_queue | visitor
    requested: dt.date
    svc_filed: str | None         # type as the city filed it (None for a visitor's complaint)
    desc: str | None
    address: str | None
    zip: str | None
    district: int | None
    lat: float | None
    lon: float | None
    h3_9: str | None
    blind: bool = False           # classify from the description; svc_filed hidden from the model
    # filled by triage / planning
    svc: str | None = None        # working type: the filed one, or the reviewed/accepted suggestion
    priority: str | None = None
    floor: str | None = None      # the rules' priority floor
    cues: list[str] = field(default_factory=list)
    hazards: list[str] = field(default_factory=list)
    reason: str = ""
    owner: str | None = None
    program: str | None = None
    mode: str | None = None
    due: dt.date | None = None
    state: str = "new"            # new auto review routed info duplicate scheduled booked deferred transferred escalated
    by: str = ""                  # llm | rules | human
    triage: dict | None = None    # the agent's raw verdict
    duplicate_of: str | None = None
    review_reasons: list[str] = field(default_factory=list)
    # set when a plan is approved / a packet sent (what a citizen note may say)
    scheduled_for: dt.date | None = None
    follow_up: dt.date | None = None
    sweep_n: int = 0
    note: dict | None = None

    @property
    def addr_key(self) -> str | None:
        return norm_address(self.address)

    def public(self, *, hide_type: bool = False) -> dict:
        """What the UI shows. Never includes truth."""
        d = {k: getattr(self, k) for k in (
            "ref", "rid", "origin", "address", "zip", "district", "lat", "lon", "svc", "priority", "floor",
            "cues", "hazards", "reason", "owner", "program", "mode", "state", "by", "duplicate_of",
            "review_reasons", "blind")}
        d["requested"] = self.requested.isoformat()
        d["due"] = self.due.isoformat() if self.due else None
        d["svc_filed"] = None if hide_type else self.svc_filed
        d["desc"] = self.desc
        d["triage"] = self.triage
        d["scheduled_for"] = self.scheduled_for.isoformat() if self.scheduled_for else None
        d["note"] = self.note
        return d


@dataclass(frozen=True)
class Truth:
    svc_filed: str | None
    agency: str | None
    closed_date: dt.date | None
    status: str | None


def _items(rows: list[tuple], origin: str, start: int, *, blind_arrivals: bool = False) -> list[WorkItem]:
    out = []
    for k, r in enumerate(rows):
        rid, req, svc, desc, addr, zp, dist, lat, lon, h9, _layer, _oid = r
        out.append(WorkItem(
            ref=f"W{start + k:05d}", rid=rid, origin=origin, requested=req, svc_filed=svc, desc=desc,
            address=addr, zip=zp, district=dist, lat=lat, lon=lon,
            h3_9=format(h9, "x") if h9 is not None else None,
            blind=blind_arrivals and usable_description(desc) and not (svc or "").startswith("NSR "),
            svc=svc))
    return out


class World:
    """Read-only, parameterised queries against the sealed store."""

    def __init__(self, store):
        self.store = store
        self._next = 1

    def _take(self, n: int) -> int:
        start = self._next
        self._next += n
        return start

    def _q(self, where: str, params: list, order: str = "requested_date, source_oid") -> list[tuple]:
        _, rows, _ = self.store.run(f"SELECT {AGENT_COLUMNS} FROM requests WHERE {where} ORDER BY {order}",
                                    params, timeout=20)
        return rows

    def truth(self, rids: list[str]) -> dict[str, Truth]:
        if not rids:
            return {}
        out = {}
        for i in range(0, len(rids), 5000):
            chunk = rids[i:i + 5000]
            _, rows, _ = self.store.run(
                f"SELECT {TRUTH_COLUMNS} FROM requests WHERE rid IN ({','.join('?' * len(chunk))})", chunk, timeout=20)
            out.update({r[0]: Truth(r[1], r[2], r[3], r[4]) for r in rows})
        return out

    def arrivals(self, day: dt.date) -> list[WorkItem]:
        rows = self._q("requested_date = ?", [day], order="layer, source_oid")
        return _items(rows, "arrival", self._take(len(rows)), blind_arrivals=True)

    def open_at_start(self, day: dt.date, types: list[str]) -> list[WorkItem]:
        if not types:
            return []
        rows = self._q(f"requested_date < ? AND (closed_date IS NULL OR closed_date >= ?) "
                       f"AND service_name IN ({','.join('?' * len(types))})", [day, day, *types])
        return _items(rows, "backlog", self._take(len(rows)))

    def handoff_queue(self, day: dt.date, types: list[str], window_days: int = 3) -> list[WorkItem]:
        if not types:
            return []
        rows = self._q(f"requested_date >= ? AND requested_date < ? AND service_name IN ({','.join('?' * len(types))})",
                       [day - dt.timedelta(days=window_days), day, *types])
        return _items(rows, "handoff_queue", self._take(len(rows)))

    def open_now(self, types: list[str]) -> list[WorkItem]:
        if not types:
            return []
        rows = self._q(f"status = 'OPEN' AND service_name IN ({','.join('?' * len(types))})", list(types))
        return _items(rows, "backlog", self._take(len(rows)))

    # -- a visitor's complaint ------------------------------------------------------

    def suggest_addresses(self, q: str, limit: int = 8) -> list[str]:
        """Addresses the city has on record that start with what was typed."""
        q = re.sub(r"\s+", " ", (q or "").upper()).strip()
        if len(q) < 3:
            return []
        _, rows, _ = self.store.run(
            "SELECT address FROM requests WHERE address LIKE ? AND lat IS NOT NULL GROUP BY 1 "
            "ORDER BY count(*) DESC, 1 LIMIT ?", [q.replace("%", "") + "%", limit])
        return [r[0] for r in rows]

    def locate(self, address: str | None) -> dict | None:
        """Where an address is, from the city's own geocoded requests:
        the exact address, else the same street's nearest house number.
        No outside geocoder: the demo runs offline."""
        a = norm_address(address)
        if not a:
            return None
        cols = "address, lat, lon, council_district, zip, h3_9"
        _, rows, _ = self.store.run(f"SELECT {cols} FROM requests WHERE upper(address) = ? AND lat IS NOT NULL "
                                    "LIMIT 1", [a])
        if rows:
            return self._loc(rows[0], "address match")
        m = re.match(r"^(\d+)\s+(.+)$", a)
        if not m:
            return None
        num, street = int(m.group(1)), m.group(2)
        _, rows, _ = self.store.run(
            f"SELECT {cols}, TRY_CAST(regexp_extract(address, '^(\\d+)', 1) AS INTEGER) AS n FROM requests "
            "WHERE address LIKE ? AND lat IS NOT NULL AND regexp_matches(address, '^\\d+ ') "
            "ORDER BY abs(coalesce(n, 0) - ?) LIMIT 1", ["% " + street, num])
        return self._loc(rows[0], "nearest house number on the street") if rows else None

    @staticmethod
    def _loc(r, how: str) -> dict:
        return {"address": r[0], "lat": r[1], "lon": r[2], "district": r[3], "zip": r[4],
                "h3_9": format(r[5], "x") if r[5] is not None else None, "how": how}

    def district_at(self, lat: float, lon: float) -> dict:
        """Council district and ZIP for a map click: the nearest geocoded request."""
        _, rows, _ = self.store.run(
            "SELECT council_district, zip FROM requests WHERE lat BETWEEN ? AND ? AND lon BETWEEN ? AND ? "
            "AND council_district IS NOT NULL ORDER BY (lat - ?) * (lat - ?) + (lon - ?) * (lon - ?) LIMIT 1",
            [lat - 0.01, lat + 0.01, lon - 0.01, lon + 0.01, lat, lat, lon, lon])
        return {"district": rows[0][0], "zip": rows[0][1]} if rows else {"district": None, "zip": None}

    def day_volumes(self, top: int = 8) -> list[dict]:
        _, rows, _ = self.store.run(
            "SELECT requested_date, count(*) FILTER (WHERE NOT info_only), count(*) FROM requests "
            "WHERE year = 2025 GROUP BY 1 ORDER BY 2 DESC LIMIT ?", [top])
        return [{"day": r[0].isoformat(), "work": r[1], "all": r[2]} for r in rows]

    def history_stats(self, before: dt.date | None = None) -> dict[str, dict]:
        """Per type: how long CLOSED requests took (resolution types are real
        case lengths; handoff types close at hand-off, so their 0s say
        nothing about the fix -- the caller labels them). `before`: only
        requests closed before that day -- a replay must not quote the future."""
        where, params = "NOT info_only", []
        if before is not None:
            where += " AND requested_date < ? AND (closed_date IS NULL OR closed_date < ?)"
            params = [before, before]
        _, rows, _ = self.store.run(
            "SELECT service_name, count(*), count(*) FILTER (WHERE status = 'OPEN'), "
            "median(days_to_close), quantile_cont(days_to_close, 0.8), "
            "avg(CASE WHEN days_to_close = 0 THEN 1 ELSE 0 END) FILTER (WHERE status = 'CLOSED') "
            f"FROM requests WHERE {where} GROUP BY 1", params)
        return {r[0]: {"n": r[1], "open": r[2], "p50": r[3], "p80": r[4],
                       "same_day": round(r[5], 3) if r[5] is not None else None} for r in rows}
