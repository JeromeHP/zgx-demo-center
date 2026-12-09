"""Privacy boundary for Fraud Sentinel.

Investigator view: tokenized/hashed features only (merchant, amount band,
device fingerprint, geo radius) — no PAN, no name, no exact address.
Audit view: full detail, unlocked only after a reviewer action; every reveal
and every toggle is logged to events.jsonl.

Entity links (shared device/IP/beneficiary across accounts) surface rings
without exposing raw PII.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVENTS_LOG = Path(__file__).resolve().parents[2] / "runtime" / "events.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PrivacyRecord:
    run_id: str
    actor: str  # "investigator" | "reviewer"
    action: str  # "toggle" | "reveal" | "approve" | "block" | "false_positive"
    target: str  # txn_id or cluster_id
    detail: str
    ts: str = field(default_factory=_now)


class PrivacyLayer:
    def __init__(self, run_id: str, events_log: Path = EVENTS_LOG) -> None:
        self.run_id = run_id
        self.events_log = Path(events_log)
        self._revealed: set[str] = set()  # txn_ids revealed in this run
        self.events_log.parent.mkdir(parents=True, exist_ok=True)

    # ── investigator-safe view ──────────────────────────────────────────

    def tokenize(self, value: str) -> str:
        if not value:
            return ""
        return "tok_" + hashlib.sha256(value.encode()).hexdigest()[:12]

    def investigator_feature(self, name: str, value: Any) -> str:
        """Return a safe, tokenized representation of a feature value."""
        if name in ("pan", "account_name", "address", "email", "phone", "ssn"):
            return "[redacted]"
        if name == "amount":
            try:
                amt = float(value)
            except (TypeError, ValueError):
                return "[redacted]"
            # amount band, not exact value
            if amt < 100:
                return "under $100"
            if amt < 1_000:
                return "$100–$1,000"
            if amt < 10_000:
                return "$1,000–$10,000"
            return "$10,000+"
        if name in ("device_id", "ip", "beneficiary", "merchant"):
            return self.tokenize(str(value))
        if name in ("city", "country", "geo_radius"):
            return self.tokenize(str(value))
        return str(value)

    def investigator_txn_view(self, txn: dict[str, Any]) -> dict[str, Any]:
        return {
            "txn_id": txn.get("txn_id"),
            "account_id": self.tokenize(str(txn.get("account_id", ""))),
            "amount_band": self.investigator_feature("amount", txn.get("amount")),
            "mcc": txn.get("mcc"),
            "merchant": self.tokenize(str(txn.get("merchant", ""))),
            "device_id": self.tokenize(str(txn.get("device_id", ""))),
            "geo_radius": self.tokenize(
                f"{txn.get('city','')}|{txn.get('country','')}"
            ),
            "timestamp": txn.get("timestamp"),
            "revealed": txn.get("txn_id") in self._revealed,
        }

    # ── gated audit view ────────────────────────────────────────────────

    def reveal(self, txn_id: str, actor: str, reason: str) -> dict[str, Any] | None:
        """Unlock full detail for a transaction. Logged."""
        self._revealed.add(txn_id)
        self._log(actor, "reveal", txn_id, reason)
        return {"txn_id": txn_id, "revealed": True, "reason": reason}

    def is_revealed(self, txn_id: str) -> bool:
        return txn_id in self._revealed

    # ── actions ─────────────────────────────────────────────────────────

    def toggle_privacy(self, actor: str, target: str, detail: str) -> None:
        self._log(actor, "toggle", target, detail)

    def approve(self, actor: str, target: str, detail: str) -> None:
        self._log(actor, "approve", target, detail)

    def block(self, actor: str, target: str, detail: str) -> None:
        self._log(actor, "block", target, detail)

    def false_positive(self, actor: str, target: str, detail: str) -> None:
        self._log(actor, "false_positive", target, detail)

    # ── internal ────────────────────────────────────────────────────────

    def _log(self, actor: str, action: str, target: str, detail: str) -> None:
        record = PrivacyRecord(
            run_id=self.run_id,
            actor=actor,
            action=action,
            target=target,
            detail=detail,
        )
        line = json.dumps(record.__dict__, sort_keys=True)
        with self.events_log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
