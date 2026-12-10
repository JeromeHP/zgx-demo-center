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

EVENTS_LOG = Path(__file__).resolve().parents[1] / "runtime" / "events.jsonl"


def tokenize(value: str) -> str:
    """Stable privacy token for an identifier (same scheme the detector uses)."""
    if not value:
        return ""
    return "tok_" + hashlib.sha256(value.encode()).hexdigest()[:12]


def amount_band(amount: Any) -> str:
    try:
        amt = float(amount)
    except (TypeError, ValueError):
        return "[redacted]"
    if amt < 5:
        return "under $5"
    if amt < 100:
        return "$5–$100"
    if amt < 1_000:
        return "$100–$1,000"
    if amt < 10_000:
        return "$1,000–$10,000"
    return "$10,000+"


def member_view(txn: dict[str, Any] | None, revealed: bool) -> dict[str, Any]:
    """One member transaction as it may leave the server.

    Investigator view: tokens and bands only; merchant category (MCC) and time
    are kept because they carry no identity. Full detail only when `revealed`,
    which the caller grants solely in the audit view after a reviewer action.
    """
    if txn is None:
        return {}
    base = {
        "txn_id": txn["txn_id"],
        "timestamp": txn["timestamp"],
        "mcc": txn.get("mcc", ""),
        "card_present": bool(txn.get("card_present", True)),
        "revealed": revealed,
    }
    if revealed:
        return {
            **base,
            "account": txn["account_id"],
            "amount": f"${float(txn['amount']):,.2f}",
            "merchant": txn.get("merchant", ""),
            "place": ", ".join(x for x in (txn.get("city", ""), txn.get("country", "")) if x),
            "device": txn.get("device_id", "") or "—",
            "network": txn.get("ip", "") or "—",
            "payee": txn.get("beneficiary", "") or "—",
        }
    return {
        **base,
        "account": tokenize(txn["account_id"]),
        "amount": amount_band(txn.get("amount")),
        "merchant": tokenize(txn.get("merchant", "")),
        "place": tokenize(f"{txn.get('city', '')}|{txn.get('country', '')}"),
        "device": tokenize(txn.get("device_id", "")) or "—",
        "network": tokenize(txn.get("ip", "")) or "—",
        "payee": tokenize(txn.get("beneficiary", "")) or "—",
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PrivacyRecord:
    run_id: str
    actor: str  # "investigator" | "reviewer"
    action: str  # "toggle" | "reveal" | "approve" | "block" | "false_positive" | "threshold"
    target: str  # txn_id or cluster_id
    detail: str
    ts: str = field(default_factory=_now)


class PrivacyLayer:
    def __init__(self, run_id: str, events_log: Path | None = None) -> None:
        self.run_id = run_id
        self.events_log = Path(events_log) if events_log else EVENTS_LOG
        self._revealed: set[str] = set()  # txn_ids revealed in this run
        self.events_log.parent.mkdir(parents=True, exist_ok=True)

    # ── investigator-safe view ──────────────────────────────────────────

    def tokenize(self, value: str) -> str:
        return tokenize(value)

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

    def threshold(self, actor: str, target: str, detail: str) -> None:
        self._log(actor, "threshold", target, detail)

    def records(self) -> list[dict[str, Any]]:
        """This run's audit trail, oldest first — what the on-screen log shows."""
        if not self.events_log.exists():
            return []
        out = []
        for line in self.events_log.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("run_id") == self.run_id:
                out.append(rec)
        return out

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
