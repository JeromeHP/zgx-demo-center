"""Fraud Sentinel agent harness — orchestrates the triage loop.

Tools:
- get_patterns: list scored pattern clusters (investigator-safe view)
- open_pattern: open one cluster; return member txns + AI summary
- set_privacy: toggle investigator vs audit view
- approve / block: human decision on a cluster
- false_positive: mark a cluster as false positive (nudges threshold)
- finish: end the run

One active run at a time; state persisted to runtime/runs/<run_id>/state.json;
SSE events emitted via EventBus.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .detector import Detector, Transaction, PatternCluster, ScoreResult
from .privacy import PrivacyLayer

RUNS_DIR = Path(__file__).resolve().parents[2] / "runtime" / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── event bus ───────────────────────────────────────────────────────────


@dataclass
class Event:
    run_id: str
    seq: int
    ts: str
    type: str
    data: dict[str, Any]


class EventBus:
    def __init__(self) -> None:
        self._queues: dict[str, list[tuple[Any, threading.Event]]] = defaultdict(list)
        self._seqs: dict[str, int] = defaultdict(int)
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._history: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def emit(self, run_id: str, type: str, data: dict[str, Any]) -> None:
        with self._locks[run_id]:
            self._seqs[run_id] += 1
            seq = self._seqs[run_id]
        event = {"run_id": run_id, "seq": seq, "ts": _now(), "type": type, "data": data}
        # Buffer recent history for late-joining subscribers.
        with self._locks[run_id]:
            hist = self._history[run_id]
            hist.append(event)
            if len(hist) > 200:
                del hist[: len(hist) - 200]
            subscribers = list(self._queues[run_id])
        for queue, ready in subscribers:
            queue.append(event)
            ready.set()

    def subscribe(self, run_id: str) -> tuple[Any, threading.Event]:
        q: Any = []
        ready = threading.Event()
        with self._locks[run_id]:
            self._queues[run_id].append((q, ready))
        # Drain history older than what the client has seen (client starts at seq 0).
        with self._locks[run_id]:
            for event in list(self._history[run_id]):
                q.append(event)
            ready.set()
        return q, ready

    def history_since(self, run_id: str, since_seq: int) -> list[dict[str, Any]]:
        with self._locks[run_id]:
            return [e for e in self._history[run_id] if e["seq"] > since_seq]


BUS = EventBus()


# ── run state ───────────────────────────────────────────────────────────


@dataclass
class RunState:
    run_id: str
    status: str = "running"  # running | completed | cancelled | needs_human | incomplete
    created_at: str = field(default_factory=_now)
    finished_at: str | None = None
    patterns: list[dict[str, Any]] = field(default_factory=list)
    open_cluster: str | None = None
    decisions: dict[str, str] = field(default_factory=dict)  # cluster_id -> approve|block|false_positive
    privacy_view: str = "investigator"  # investigator | audit
    revealed_txns: list[str] = field(default_factory=list)
    threshold_nudge: float = 0.0
    steps: int = 0
    max_steps: int = 40
    summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "patterns": self.patterns,
            "open_cluster": self.open_cluster,
            "decisions": self.decisions,
            "privacy_view": self.privacy_view,
            "revealed_txns": self.revealed_txns,
            "threshold_nudge": self.threshold_nudge,
            "steps": self.steps,
            "max_steps": self.max_steps,
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunState":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _state_path(run_id: str) -> Path:
    return RUNS_DIR / f"{run_id}.json"


def save_state(state: RunState) -> None:
    _state_path(state.run_id).write_text(
        json.dumps(state.to_dict(), indent=2), encoding="utf-8"
    )


def load_state(run_id: str) -> RunState | None:
    p = _state_path(run_id)
    if not p.exists():
        return None
    return RunState.from_dict(json.loads(p.read_text(encoding="utf-8")))


# ── detector + data ─────────────────────────────────────────────────────


def _load_transactions() -> list[Transaction]:
    data_path = (
        Path(__file__).resolve().parents[2] / "data" / "vault" / "stream.json"
    )
    if not data_path.exists():
        return []
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    txns: list[Transaction] = []
    for item in raw:
        txns.append(
            Transaction(
                txn_id=item["txn_id"],
                account_id=item["account_id"],
                amount=item["amount"],
                currency=item.get("currency", "USD"),
                mcc=item.get("mcc", ""),
                merchant=item.get("merchant", ""),
                city=item.get("city", ""),
                country=item.get("country", ""),
                device_id=item.get("device_id", ""),
                ip=item.get("ip", ""),
                timestamp=datetime.fromisoformat(item["timestamp"]),
                beneficiary=item.get("beneficiary", ""),
                card_present=item.get("card_present", True),
            )
        )
    return txns


_TRANSACTIONS: list[Transaction] | None = None


def transactions() -> list[Transaction]:
    global _TRANSACTIONS
    if _TRANSACTIONS is None:
        _TRANSACTIONS = _load_transactions()
    return _TRANSACTIONS


def build_patterns() -> list[dict[str, Any]]:
    txns = transactions()
    detector = Detector()
    clusters = detector.find_clusters(txns, window_minutes=60)
    out: list[dict[str, Any]] = []
    for c in clusters:
        out.append(
            {
                "cluster_id": c.cluster_id,
                "kind": c.kind,
                "score": round(c.score, 3),
                "member_count": len(c.member_txns),
                "accounts": c.accounts,
                "description": c.description,
                "first_seen": c.first_seen.isoformat() if c.first_seen else None,
                "last_seen": c.last_seen.isoformat() if c.last_seen else None,
            }
        )
    return out


def open_cluster(cluster_id: str, llm: Any | None = None) -> dict[str, Any] | None:
    txns = transactions()
    detector = Detector()
    clusters = detector.find_clusters(txns, window_minutes=60)
    for c in clusters:
        if c.cluster_id == cluster_id:
            members = [t for t in txns if t.txn_id in c.member_txns]
            # Score each member
            scored = []
            for t in members:
                baseline = {
                    "recent_txns": [{"account_id": t.account_id, "timestamp": t.timestamp.isoformat(), "mcc": t.mcc} for t in txns],
                    "usual_mccs": [m.mcc for m in txns if m.account_id == t.account_id],
                    "typical_amount": statistics_mean([m.amount for m in txns if m.account_id == t.account_id]) or t.amount,
                    "known_devices": [m.device_id for m in txns if m.account_id == t.account_id],
                }
                r = detector.score_transaction(t, baseline)
                scored.append(
                    {
                        "txn_id": t.txn_id,
                        "account_id": t.account_id,
                        "amount": t.amount,
                        "mcc": t.mcc,
                        "merchant": t.merchant,
                        "device_id": t.device_id,
                        "timestamp": t.timestamp.isoformat(),
                        "score": r.score,
                        "band": r.band,
                        "features": [{"name": f.name, "weight": f.weight, "detail": f.detail} for f in r.features],
                    }
                )
            ai_summary = _ai_summary(c, scored, llm)
            return {
                "cluster_id": c.cluster_id,
                "kind": c.kind,
                "score": round(c.score, 3),
                "description": c.description,
                "ai_summary": ai_summary,
                "accounts": c.accounts,
                "members": scored,
                "first_seen": c.first_seen.isoformat() if c.first_seen else None,
                "last_seen": c.last_seen.isoformat() if c.last_seen else None,
            }
    return None


def _ai_summary(c: PatternCluster, scored: list[dict[str, Any]], llm: Any | None) -> str:
    if llm is None:
        return _fallback_summary(c, scored)
    top = sorted(scored, key=lambda m: m["score"], reverse=True)[:3]
    feat = "; ".join(f["detail"] for f in top[0]["features"]) if top else ""
    prompt = (
        "You are a fraud analyst. Write ONE sentence (max 25 words) summarizing this "
        "suspicious pattern for an investigator. Do not reveal raw PAN, names, or exact "
        "addresses. Use tokenized references only.\n"
        f"Pattern: {c.description}. "
        f"Top contributing features: {feat}. "
        f"Accounts involved: {len(c.accounts)}. "
        "Return only the sentence."
    )
    try:
        result = llm.chat([{"role": "user", "content": prompt}], thinking=False)
        text = (result.content or "").strip().replace("\n", " ")
        if text:
            return text
    except Exception:
        pass
    return _fallback_summary(c, scored)


def _fallback_summary(c: PatternCluster, scored: list[dict[str, Any]]) -> str:
    top = sorted(scored, key=lambda m: m["score"], reverse=True)[:1]
    feat = top[0]["features"][0]["detail"] if top and top[0]["features"] else "unusual activity"
    return f"{c.description}; leading indicator: {feat}."


def statistics_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)
