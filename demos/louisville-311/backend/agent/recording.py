"""Recorded booth cycles: record a real run, play it back when the model cannot answer.

The stand runs on one shared model. When it is unreachable (stopped, or busy
loading for another demo), the booth would otherwise fall back to rules triage
and fixed-pipeline plans -- correct, labelled, and much less interesting. In
`auto` the booth instead plays a recording of a REAL earlier cycle, labelled as
such everywhere, and goes back to live the moment the model answers again.

Recording. A `Recorder` is an EventLog listener on a live booth cycle. It keeps
every event with its time from the start of the cycle, and -- on the events the
browser refetches on -- a snapshot of what the endpoints would have served at
that moment, built by the same functions (Session.snapshot, mgr.programs,
PlanRun.detail, mgr.plan_notes). A successful cycle is written as gzipped JSON
lines: a header (day, sample, model, playbook version, the hardware it ran on as
the install API reported it), then events and snapshots in order.

Playback. A `PlaybackSession` re-emits the events at their original times into a
fresh EventLog, so their seq numbers are the recorded ones, and the endpoints
serve the latest snapshot taken at or before the current position. It is a
Session as far as the manager and the stream are concerned; every action on it
(review, approve, what-if, report, rewrite) is refused: it is a recording.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import gzip
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from backend.agent.session import Session

logger = logging.getLogger("louisville-311.recording")

FORMAT = 1
# Events after which the browser refetches something (plan.js onEvent, dispatch.js).
PROGRAM_EVENTS = {"session_started", "triage_finished", "partners_sent", "plan_started", "plan_draft",
                  "plan_ready", "plan_decided", "booth_cycle"}
PLAN_EVENTS = {"plan_started", "plan_draft", "plan_ready", "plan_decided", "approval_requested"}
STATE_EVENTS = {"session_started", "triage_finished", "partners_sent", "booth_cycle"}
NOTES_LIMIT = 6        # plan.js loadNotes asks for six


def _default(v):
    return v.isoformat() if hasattr(v, "isoformat") else str(v)


def _plain(v):
    """What the endpoint would have put on the wire (dates as ISO strings)."""
    return json.loads(json.dumps(v, default=_default))


class Recorder:
    def __init__(self, mgr, s: Session):
        self.mgr, self.s = mgr, s
        self.t0: float | None = None
        self.lines: list[dict] = []
        self.started = time.time()
        s.events.listeners.append(self.on_event)

    def on_event(self, ev: dict) -> None:
        if self.t0 is None:
            self.t0 = ev["ts"]
        t = round(ev["ts"] - self.t0, 3)
        self.lines.append({"t": t, "ev": _plain(ev)})
        typ, data, seq = ev["type"], ev.get("data") or {}, ev["seq"]
        if typ in PROGRAM_EVENTS:
            self._snap(t, seq, "programs", lambda: self.mgr.programs(self.s))
        if typ in STATE_EVENTS:
            self._snap(t, seq, "state", self.s.snapshot)
            self._snap(t, seq, "score", lambda: self.s.score)
        pid = data.get("pid")
        if typ in PLAN_EVENTS and pid in self.s.plans:
            plan = self.s.plans[pid]
            self._snap(t, seq, f"plan:{pid}", plan.detail)
            if plan.status == "approved":
                self._snap(t, seq, f"notes:{pid}", lambda: self.mgr.plan_notes(self.s, pid, NOTES_LIMIT))
        if typ == "booth_cycle":   # the notes the stand shows for every approved plan, at the end
            for p in self.s.plans.values():
                if p.status == "approved":
                    self._snap(t, seq, f"notes:{p.id}", lambda p=p: self.mgr.plan_notes(self.s, p.id, NOTES_LIMIT))

    def _snap(self, t: float, seq: int, key: str, build) -> None:
        try:
            self.lines.append({"t": t, "snap": {"after": seq, "key": key, "value": _plain(build())}})
        except Exception:  # noqa: BLE001 -- a missing snapshot degrades playback; it must not break the run
            logger.exception("snapshot %s failed", key)

    def detach(self) -> None:
        if self.on_event in self.s.events.listeners:
            self.s.events.listeners.remove(self.on_event)

    def header(self, **extra) -> dict:
        s = self.s
        return {"format": FORMAT, "kind": "booth-cycle", "day": s.day.isoformat() if s.day else None,
                "sample": s.sample, "playbook_version": s.pins.version if s.pins else None,
                "recorded_at": dt.datetime.fromtimestamp(self.started, dt.timezone.utc).isoformat(timespec="seconds"),
                "duration_s": self.lines[-1]["t"] if self.lines else 0.0,
                "events": sum(1 for x in self.lines if "ev" in x),
                "plans": len(s.plans), **extra}

    def save(self, path: Path, **extra) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(json.dumps(self.header(**extra)) + "\n")
            for line in self.lines:
                f.write(json.dumps(line, separators=(",", ":")) + "\n")
        tmp.replace(path)
        return path


@dataclass
class Recording:
    path: Path
    header: dict
    events: list[tuple[float, dict]] = field(default_factory=list)   # (t, event)
    snaps: list[tuple[int, str, object]] = field(default_factory=list)  # (after seq, key, value)


class RecordingError(ValueError):
    pass


def load(path: Path) -> Recording:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            header = json.loads(f.readline())
            if header.get("format") != FORMAT or header.get("kind") != "booth-cycle":
                raise RecordingError(f"{path.name}: not a format-{FORMAT} booth recording")
            rec = Recording(path=path, header=header)
            for line in f:
                x = json.loads(line)
                if "ev" in x:
                    rec.events.append((float(x["t"]), x["ev"]))
                elif "snap" in x:
                    sn = x["snap"]
                    rec.snaps.append((int(sn["after"]), sn["key"], sn["value"]))
    except RecordingError:
        raise
    except (OSError, EOFError, ValueError, KeyError, TypeError) as e:
        raise RecordingError(f"{path.name}: unreadable ({type(e).__name__}: {e})") from e
    if not rec.events:
        raise RecordingError(f"{path.name}: no events")
    seqs = [ev["seq"] for _, ev in rec.events]
    if seqs != list(range(1, len(seqs) + 1)):
        raise RecordingError(f"{path.name}: events are not the whole run (seq {seqs[0]}..{seqs[-1]})")
    return rec


class RecordingStore:
    """Where recordings live: the runtime folder (this box's own cycles, newest per day)
    and the shipped ones in config/recordings (so a fresh install has one from day one)."""

    def __init__(self, runtime_dir: Path | None, shipped_dir: Path | None, keep_per_day: int = 1):
        self.runtime_dir, self.shipped_dir, self.keep = runtime_dir, shipped_dir, keep_per_day

    def _all(self, day: str | None = None) -> list[Path]:
        out = []
        for d in (self.runtime_dir, self.shipped_dir):
            if d and d.is_dir():
                pat = f"booth-{day}-*.jsonl.gz" if day else "booth-*.jsonl.gz"
                out += sorted(d.glob(pat), reverse=True)   # stamped names: newest first
        return out

    def pick(self, day: str | None) -> Recording | None:
        """The newest readable recording for `day` (runtime before shipped), else any day's."""
        for candidates in (self._all(day), self._all(None)):
            for p in candidates:
                try:
                    return load(p)
                except RecordingError as e:
                    logger.warning("skipping recording: %s", e)
        return None

    def save(self, rec: Recorder, **extra) -> Path | None:
        if self.runtime_dir is None:
            return None
        day = rec.s.day.isoformat() if rec.s.day else "live"
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        path = rec.save(self.runtime_dir / f"booth-{day}-{stamp}.jsonl.gz", **extra)
        self.prune(day)
        return path

    def prune(self, day: str) -> None:
        """Keep the newest `keep` runtime recordings of a day (shipped ones are never touched)."""
        if self.runtime_dir is None or not self.runtime_dir.is_dir():
            return
        for old in sorted(self.runtime_dir.glob(f"booth-{day}-*.jsonl.gz"), reverse=True)[self.keep:]:
            old.unlink(missing_ok=True)

    def available(self) -> list[dict]:
        out = []
        for p in self._all():
            try:
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    h = json.loads(f.readline())
                out.append({"file": p.name, "shipped": p.parent == self.shipped_dir, **{
                    k: h.get(k) for k in ("day", "recorded_at", "duration_s", "plans", "hardware", "model")}})
            except (OSError, EOFError, ValueError):
                continue
        return out


class PlaybackSession(Session):
    """A recorded booth cycle, playing. The API serves its snapshots; actions are refused."""

    recorded = True

    def __init__(self, rec: Recording):
        h = rec.header
        super().__init__(mode="recorded", pins=None, day=dt.date.fromisoformat(h["day"]) if h.get("day") else None,
                         sample=h.get("sample"), hands_free=True)
        self.recording = rec
        self.info = {k: h.get(k) for k in ("recorded_at", "day", "model", "hardware", "duration_s", "playbook_version")}
        self.status = "running"

    def snap(self, key: str):
        """The latest snapshot of `key` taken at or before the current position."""
        pos, val = self.events.seq, None
        for after, k, v in self.recording.snaps:
            if after > pos:
                break
            if k == key:
                val = v
        return val

    def snapshot(self) -> dict:
        st = self.snap("state") or {}
        return {**st, "id": self.id, "mode": "recorded", "status": self.status, "recording": self.info,
                "last_seq": self.events.seq}

    async def play(self, speed: float = 1.0, booth_cycle: int | None = None) -> None:
        """Re-emit every recorded event at its recorded time (divided by `speed`)."""
        start = time.monotonic()
        for t, ev in self.recording.events:
            self.check_cancel()
            wait = start + t / max(speed, 1e-6) - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            data = dict(ev.get("data") or {})
            if ev["type"] == "session_started":
                data["recording"] = self.info          # the browser shows the recorded-run banner
            elif ev["type"] == "booth_cycle":
                data["recorded"] = True
                if booth_cycle is not None:
                    data["cycle"] = booth_cycle
            elif ev["type"] == "session_finished":
                continue                               # this session ends when the booth moves on
            self.events.emit(ev["type"], **data)
            if ev["type"] == "status" and data.get("status"):
                self.status = data["status"] if data["status"] not in ("done", "cancelled", "failed") else "running"
