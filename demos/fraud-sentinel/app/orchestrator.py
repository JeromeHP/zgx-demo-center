"""Fraud Sentinel triage harness: run state, cluster views, the AI brief, the event bus.

Actions (POST /api/runs/{id}/action):
- get_patterns       re-score the stream
- open_pattern       open one cluster: evidence, entity links, members (privacy-gated),
                     and a streamed AI brief from the local model
- set_privacy        investigator | audit — audit requires a named reviewer
- reveal_txn         unlock full detail for ONE transaction (audit view only), logged
- approve / block    the analyst's decision on a cluster, logged
- false_positive     decision + raises the alert line by THRESHOLD_STEP, logged
- finish             end the run

Privacy is enforced here, on the server: a member transaction leaves this module
in full only when the run is in the audit view AND that transaction was revealed
by a named reviewer. The model is only ever shown tokenized evidence.

One active run at a time; state persisted to runtime/runs/<run_id>.json.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .detector import Detector, Transaction, PatternCluster, _band

DEMO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = DEMO_ROOT / "runtime" / "runs"
DATA_DIR = DEMO_ROOT / "data" / "vault"

THRESHOLD_START = 0.50
THRESHOLD_STEP = 0.05
THRESHOLD_MAX = 0.80


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── event bus ───────────────────────────────────────────────────────────


class EventBus:
    def __init__(self) -> None:
        self._queues: dict[str, list[tuple[list, threading.Event]]] = defaultdict(list)
        self._seqs: dict[str, int] = defaultdict(int)
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._history: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def emit(self, run_id: str, type: str, data: dict[str, Any]) -> None:
        with self._locks[run_id]:
            self._seqs[run_id] += 1
            event = {"run_id": run_id, "seq": self._seqs[run_id], "ts": _now(), "type": type, "data": data}
            hist = self._history[run_id]
            hist.append(event)
            if len(hist) > 2000:
                del hist[: len(hist) - 2000]
            subscribers = list(self._queues[run_id])
        for q, ready in subscribers:
            q.append(event)
            ready.set()

    def subscribe(self, run_id: str) -> tuple[list, threading.Event]:
        """A new subscriber gets the run's history first, then live events."""
        q: list = []
        ready = threading.Event()
        with self._locks[run_id]:
            q.extend(self._history[run_id])
            self._queues[run_id].append((q, ready))
        ready.set()
        return q, ready

    def unsubscribe(self, run_id: str, q: list) -> None:
        with self._locks[run_id]:
            self._queues[run_id] = [(qq, r) for qq, r in self._queues[run_id] if qq is not q]


BUS = EventBus()


# ── run state ───────────────────────────────────────────────────────────


@dataclass
class RunState:
    run_id: str
    status: str = "running"  # running | completed | cancelled
    created_at: str = field(default_factory=_now)
    finished_at: str | None = None
    patterns: list[dict[str, Any]] = field(default_factory=list)
    open_cluster: str | None = None
    decisions: dict[str, str] = field(default_factory=dict)  # cluster_id -> approve|block|false_positive
    privacy_view: str = "investigator"  # investigator | audit
    reviewer: str | None = None
    revealed_txns: list[str] = field(default_factory=list)
    threshold: float = THRESHOLD_START
    briefs: dict[str, dict[str, Any]] = field(default_factory=dict)  # cluster_id -> {text, source, model}
    steps: int = 0
    summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunState":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


_state_lock = threading.RLock()


def _state_path(run_id: str) -> Path:
    return RUNS_DIR / f"{run_id}.json"


def save_state(state: RunState) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _state_path(state.run_id).with_suffix(".tmp")
    tmp.write_text(json.dumps(state.to_dict(), indent=1), encoding="utf-8")
    tmp.replace(_state_path(state.run_id))


def load_state(run_id: str) -> RunState | None:
    p = _state_path(run_id)
    if not p.exists():
        return None
    return RunState.from_dict(json.loads(p.read_text(encoding="utf-8")))


def update_state(run_id: str, fn: Callable[[RunState], Any]) -> tuple[RunState, Any]:
    """Load, mutate and save one run atomically with respect to other writers."""
    with _state_lock:
        state = load_state(run_id)
        if state is None:
            raise KeyError(run_id)
        result = fn(state)
        save_state(state)
        return state, result


# ── data ────────────────────────────────────────────────────────────────


_DATA: dict[str, Any] = {}


def transactions() -> list[Transaction]:
    if "txns" not in _DATA:
        raw = json.loads((DATA_DIR / "stream.json").read_text(encoding="utf-8"))
        _DATA["raw"] = {r["txn_id"]: r for r in raw}
        _DATA["txns"] = [
            Transaction(
                txn_id=r["txn_id"], account_id=r["account_id"], amount=r["amount"],
                currency=r.get("currency", "USD"), mcc=r.get("mcc", ""), merchant=r.get("merchant", ""),
                city=r.get("city", ""), country=r.get("country", ""), device_id=r.get("device_id", ""),
                ip=r.get("ip", ""), timestamp=datetime.fromisoformat(r["timestamp"]),
                beneficiary=r.get("beneficiary", ""), card_present=r.get("card_present", True),
            )
            for r in raw
        ]
    return _DATA["txns"]


def raw_txn(txn_id: str) -> dict[str, Any] | None:
    transactions()
    return _DATA["raw"].get(txn_id)


def context() -> dict[str, Any]:
    if "context" not in _DATA:
        p = DATA_DIR / "context.json"
        _DATA["context"] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _DATA["context"]


def _clusters() -> list[PatternCluster]:
    if "clusters" not in _DATA:
        _DATA["clusters"] = Detector().find_clusters(transactions(), context())
    return _DATA["clusters"]


def _ev(evidence) -> list[dict[str, Any]]:
    return [{"name": e.name, "weight": e.weight, "detail": e.detail} for e in evidence]


def build_patterns() -> list[dict[str, Any]]:
    """The left rail: one investigator-safe summary per cluster, highest score first."""
    from .privacy import tokenize

    return [
        {
            "cluster_id": c.cluster_id,
            "kind": c.kind,
            "score": c.score,
            "band": _band(c.score),
            "member_count": len(c.member_txns),
            "account_tokens": [tokenize(a) for a in c.accounts],
            "description": c.description,
            "first_seen": c.first_seen.isoformat() if c.first_seen else None,
            "last_seen": c.last_seen.isoformat() if c.last_seen else None,
            "risk_count": len(c.risk),
            "mitigating_count": len(c.mitigating),
        }
        for c in _clusters()
    ]


def find_cluster(cluster_id: str) -> PatternCluster | None:
    return next((c for c in _clusters() if c.cluster_id == cluster_id), None)


def cluster_detail(state: RunState, cluster_id: str) -> dict[str, Any] | None:
    """Everything the centre panel shows for one cluster, privacy applied."""
    from .privacy import member_view, tokenize

    c = find_cluster(cluster_id)
    if c is None:
        return None
    audit = state.privacy_view == "audit"
    members = [
        member_view(raw_txn(tid), revealed=audit and tid in state.revealed_txns)
        for tid in c.member_txns
    ]
    return {
        "cluster_id": c.cluster_id,
        "kind": c.kind,
        "score": c.score,
        "band": _band(c.score),
        "description": c.description,
        "account_tokens": [tokenize(a) for a in c.accounts],
        "risk": _ev(c.risk),
        "mitigating": _ev(c.mitigating),
        "links": c.links,
        "members": members,
        "first_seen": c.first_seen.isoformat() if c.first_seen else None,
        "last_seen": c.last_seen.isoformat() if c.last_seen else None,
        "brief": state.briefs.get(cluster_id),
        "decision": state.decisions.get(cluster_id),
    }


# ── the AI brief ────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You assist a bank fraud analyst. You explain what a deterministic detector found; "
    "you never make the decision. Write 2 or 3 plain sentences, under 70 words in total: "
    "what the pattern looks like, the strongest risk evidence, the evidence that points the "
    "other way if there is any, and what the analyst should weigh before deciding. Use only "
    "the facts given. Identifiers are privacy tokens: refer to them as 'the device', 'the payee' "
    "and so on, and never invent names, places, amounts or dates. No headings, no lists."
)


def brief_prompt(c: PatternCluster, threshold: float) -> str:
    """Built from the investigator-safe evidence only: tokens, bands, counts."""
    lines = [
        f"Cluster type: {'linked-account ring' if c.kind == 'entity_ring' else 'single-account burst'}",
        f"Summary: {c.description}",
        f"Detector score: {c.score:.2f} (alert line {threshold:.2f})",
        "Risk evidence:",
        *[f"- {e.detail}" for e in c.risk],
        "Evidence pointing the other way:",
        *([f"- {e.detail}" for e in c.mitigating] or ["- none found"]),
    ]
    return "\n".join(lines)


def rules_summary(c: PatternCluster) -> str:
    """Deterministic text used when the model is unavailable. Always labelled as such."""
    top = max(c.risk, key=lambda e: e.weight).detail if c.risk else "unusual activity"
    text = f"{c.description}. Strongest signal: {top}."
    if c.mitigating:
        text += f" Points the other way: {c.mitigating[0].detail}."
    return text


def stream_brief(
    run_id: str,
    cluster_id: str,
    llm: Any | None,
    model: str,
    on_usage: Callable[[dict | None, str, float], None] | None = None,
) -> dict[str, Any]:
    """Generate the brief for one cluster, emitting ai_delta events as tokens arrive.

    Returns {text, source, model}; source is "model" or "rules" (model unavailable).
    """
    c = find_cluster(cluster_id)
    if c is None:
        return {"text": "", "source": "rules", "model": None}
    state = load_state(run_id)
    threshold = state.threshold if state else THRESHOLD_START
    BUS.emit(run_id, "ai_start", {"cluster_id": cluster_id, "model": model})
    text = ""
    t0 = time.monotonic()
    if llm is not None:
        try:
            usage = None
            for chunk in llm.stream_chat(
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": brief_prompt(c, threshold)}],
                thinking=False, max_tokens=220,
            ):
                if chunk["type"] == "content" and chunk["text"]:
                    text += chunk["text"]
                    BUS.emit(run_id, "ai_delta", {"cluster_id": cluster_id, "text": chunk["text"]})
                elif chunk["type"] == "done":
                    usage = chunk.get("usage")
            if on_usage:
                on_usage(usage, text, time.monotonic() - t0)
        except Exception as exc:  # noqa: BLE001 - any model failure falls back, labelled
            BUS.emit(run_id, "ai_error", {"cluster_id": cluster_id, "error": str(exc)[:200]})
            text = ""
    brief = (
        {"text": text.strip(), "source": "model", "model": model}
        if text.strip()
        else {"text": rules_summary(c), "source": "rules", "model": None}
    )
    try:
        update_state(run_id, lambda s: s.briefs.__setitem__(cluster_id, brief))
    except KeyError:
        pass
    BUS.emit(run_id, "ai_done", {"cluster_id": cluster_id, **brief})
    return brief
