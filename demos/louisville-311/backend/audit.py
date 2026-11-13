"""Supervisor decisions, appended to runtime/audit.jsonl.

Playbook edits, review decisions and plan approvals are the decisions a city
would want a record of: who (a role, not a person), what, when, and which
playbook version was in force. One JSON object per line; never rewritten.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path

_lock = threading.Lock()


class Audit:
    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None

    def write(self, event: str, **data) -> dict:
        rec = {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "event": event, **data}
        if self.path is not None:
            with _lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
        return rec

    def tail(self, n: int = 50) -> list[dict]:
        if self.path is None or not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()[-n:]
        return [json.loads(x) for x in reversed(lines) if x.strip()]
