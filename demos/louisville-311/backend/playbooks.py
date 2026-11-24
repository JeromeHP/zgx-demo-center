"""Per-type playbooks: committed defaults plus supervisor edits.

config/playbooks.yaml holds the defaults (one entry per request type). Edits
made in the Playbooks tab are whitelisted fields only, validated, and written
atomically to runtime/playbook_overrides.json with a version number and a
history line -- the committed file is never written by the app.

Every agent run takes `book.pin()` when it starts: an immutable snapshot with
the version it was made from, so an edit mid-run changes the NEXT run, never
the one in flight, and every decision can say which rules it followed.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import yaml

PRIORITIES = ("P1", "P2", "P3", "P4")
MODES = ("route", "inspection", "appointment", "sweep", "transfer", "outreach", "info")
CLOSE = ("handoff", "resolution", "appointment", "info")
# What a supervisor may change from the UI. Program, mode and owner are
# structural (they decide which crews exist) and stay in the committed file.
EDITABLE = ("default_priority", "sla_days", "cues", "review_always", "service_min", "follow_up_days")
CREW_MODES = ("route", "inspection", "appointment", "sweep")


class PlaybookError(ValueError):
    pass


@dataclass(frozen=True)
class Playbook:
    service: str
    desc: str
    program: str
    mode: str
    owner: tuple[str, ...]
    owner_source: str
    close: str
    default_priority: str
    sla_days: MappingProxyType
    service_min: int
    follow_up_days: int | None
    cues: MappingProxyType          # {"P1": (phrases...), "P2": (...)}
    dedupe: MappingProxyType        # {"radius_m": .., "window_days": ..}
    review_always: bool
    edited: bool = False

    @property
    def crewed(self) -> bool:
        return self.mode in CREW_MODES

    def sla(self, priority: str) -> int:
        return int(self.sla_days[priority])

    def to_dict(self) -> dict:
        return {"service": self.service, "desc": self.desc, "program": self.program, "mode": self.mode,
                "owner": list(self.owner), "owner_source": self.owner_source, "close": self.close,
                "default_priority": self.default_priority, "sla_days": dict(self.sla_days),
                "service_min": self.service_min, "follow_up_days": self.follow_up_days,
                "cues": {k: list(v) for k, v in self.cues.items()}, "dedupe": dict(self.dedupe),
                "review_always": self.review_always, "edited": self.edited}


@dataclass(frozen=True)
class PinnedPlaybooks:
    """What one run uses. Immutable."""
    version: str
    types: MappingProxyType          # service -> Playbook
    global_cues: MappingProxyType
    rubric: MappingProxyType

    def get(self, service: str | None) -> Playbook | None:
        return self.types.get(service or "")

    def by_program(self) -> dict[str, list[Playbook]]:
        out: dict[str, list[Playbook]] = {}
        for p in self.types.values():
            out.setdefault(p.program, []).append(p)
        return out

    def catalog_lines(self, include_info: bool = True) -> str:
        """One line per type for the triage prompt: the city's own taxonomy,
        defined, so a dying tree on a lawn is filed as Exterior, not Trees."""
        return "\n".join(f"- {p.service}: {p.desc}" for p in self.types.values()
                         if include_info or p.mode != "info")


def _validate_entry(svc: str, e: dict) -> None:
    def need(cond, msg):
        if not cond:
            raise PlaybookError(f"{svc}: {msg}")
    need(isinstance(e.get("desc"), str) and e["desc"].strip(), "desc is required")
    need(e.get("mode") in MODES, f"mode must be one of {MODES}")
    need(e.get("close") in CLOSE, f"close must be one of {CLOSE}")
    need(e.get("default_priority") in PRIORITIES, "default_priority must be P1..P4")
    sla = e.get("sla_days") or {}
    need(set(sla) == set(PRIORITIES), "sla_days needs P1..P4")
    vals = [sla[p] for p in PRIORITIES]
    need(all(isinstance(v, int) and 0 <= v <= 365 for v in vals), "sla_days are whole days 0..365")
    need(vals == sorted(vals), "sla_days must not shrink from P1 to P4")
    need(isinstance(e.get("service_min"), int) and 0 <= e["service_min"] <= 480, "service_min is 0..480 minutes")
    fu = e.get("follow_up_days")
    need(fu is None or (isinstance(fu, int) and 1 <= fu <= 90), "follow_up_days is 1..90 or empty")
    cues = e.get("cues") or {}
    need(set(cues) <= {"P1", "P2"}, "cues only set P1 or P2 floors")
    for k, phrases in cues.items():
        need(isinstance(phrases, list) and len(phrases) <= 40, f"cues.{k} is a list of at most 40 phrases")
        for ph in phrases:
            need(isinstance(ph, str) and 2 <= len(ph.strip()) <= 60, f"cue phrase {ph!r} must be 2..60 characters")
    need(isinstance(e.get("review_always"), bool), "review_always is true/false")
    if e["mode"] in CREW_MODES:
        need(e["service_min"] > 0, f"{e['mode']} work needs service_min > 0")


def _freeze(svc: str, e: dict, edited: bool) -> Playbook:
    return Playbook(
        service=svc, desc=e["desc"].strip(), program=e["program"], mode=e["mode"],
        owner=tuple(e.get("owner") or ()), owner_source=e.get("owner_source", "recorded"), close=e["close"],
        default_priority=e["default_priority"], sla_days=MappingProxyType(dict(e["sla_days"])),
        service_min=int(e.get("service_min", 0)), follow_up_days=e.get("follow_up_days"),
        cues=MappingProxyType({k: tuple(v) for k, v in (e.get("cues") or {}).items()}),
        dedupe=MappingProxyType(dict(e["dedupe"])), review_always=bool(e["review_always"]), edited=edited)


class PlaybookBook:
    def __init__(self, config_path: Path, overrides_path: Path | None = None):
        self.config_path = Path(config_path)
        self.overrides_path = Path(overrides_path) if overrides_path else None
        self._lock = threading.Lock()
        self.reload()

    # -- loading -----------------------------------------------------------------

    def reload(self) -> None:
        raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.base_version = int(raw.get("version", 1))
        self.rubric = dict(raw["priority_rubric"])
        self.global_cues = {k: tuple(v) for k, v in raw.get("global_cues", {}).items()}
        d = raw["defaults"]
        self._base: dict[str, dict] = {}
        for svc, e in raw["types"].items():
            e = dict(e)
            e.setdefault("sla_days", dict(d["mode_sla"][e.get("mode")]) if e.get("mode") in d["mode_sla"] else None)
            e.setdefault("dedupe", dict(d["dedupe"]))
            e.setdefault("review_always", d.get("review_always", False))
            e.setdefault("service_min", 0)
            e["dedupe"] = {**d["dedupe"], **e["dedupe"]}
            _validate_entry(svc, e)
            self._base[svc] = e
        self._overrides = self._read_overrides()

    def _read_overrides(self) -> dict:
        if self.overrides_path and self.overrides_path.exists():
            data = json.loads(self.overrides_path.read_text(encoding="utf-8"))
            return {"version": int(data.get("version", 0)), "types": data.get("types", {}),
                    "history": data.get("history", [])}
        return {"version": 0, "types": {}, "history": []}

    @property
    def version(self) -> str:
        return f"v{self.base_version}.{self._overrides['version']}"

    def _effective(self, svc: str) -> tuple[dict, bool]:
        e = copy.deepcopy(self._base[svc])
        o = self._overrides["types"].get(svc)
        if o:
            e.update(copy.deepcopy(o))
        return e, bool(o)

    def pin(self) -> PinnedPlaybooks:
        with self._lock:
            types = {}
            for svc in self._base:
                e, edited = self._effective(svc)
                types[svc] = _freeze(svc, e, edited)
            return PinnedPlaybooks(version=self.version, types=MappingProxyType(types),
                                   global_cues=MappingProxyType(dict(self.global_cues)),
                                   rubric=MappingProxyType(dict(self.rubric)))

    # -- editing -------------------------------------------------------------------

    def update(self, svc: str, fields: dict, *, by: str = "supervisor", note: str = "") -> Playbook:
        if svc not in self._base:
            raise PlaybookError(f"no playbook for {svc!r}")
        bad = set(fields) - set(EDITABLE)
        if bad:
            raise PlaybookError(f"not editable here: {', '.join(sorted(bad))} (edit config/playbooks.yaml)")
        with self._lock:
            cur, _ = self._effective(svc)
            trial = {**cur, **copy.deepcopy(fields)}
            _validate_entry(svc, trial)
            ov = self._overrides["types"].setdefault(svc, {})
            ov.update(copy.deepcopy(fields))
            self._commit(svc, {"fields": sorted(fields), "by": by, "note": note[:200]})
            e, edited = self._effective(svc)
            return _freeze(svc, e, edited)

    def reset(self, svc: str, *, by: str = "supervisor") -> Playbook:
        if svc not in self._base:
            raise PlaybookError(f"no playbook for {svc!r}")
        with self._lock:
            if self._overrides["types"].pop(svc, None) is not None:
                self._commit(svc, {"fields": ["reset to default"], "by": by, "note": ""})
            e, edited = self._effective(svc)
            return _freeze(svc, e, edited)

    def history(self, limit: int = 50) -> list[dict]:
        return list(reversed(self._overrides["history"][-limit:]))

    def _commit(self, svc: str, entry: dict) -> None:
        if not self.overrides_path:
            raise PlaybookError("playbook edits are disabled: no runtime directory")
        self._overrides["version"] += 1
        self._overrides["history"].append({
            "version": f"v{self.base_version}.{self._overrides['version']}", "service": svc,
            "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **entry})
        self.overrides_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.overrides_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._overrides, indent=2), encoding="utf-8")
        os.replace(tmp, self.overrides_path)
