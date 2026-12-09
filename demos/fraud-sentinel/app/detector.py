"""Classic data-science fraud detection core (deterministic, no model).

Scores transactions and clusters them into patterns:
- velocity: too many transactions on a card/account in a window
- mcc deviation: spending at merchant categories the cardholder rarely uses
- amount banding: amounts just under reporting thresholds, or far above baseline
- device/geo mismatch: new device, or geo far from home
- entity links: shared device fingerprint / IP / beneficiary across accounts -> rings

Returns a per-transaction anomaly score (0..1) plus contributing feature reasons,
and a list of pattern clusters. All features are tokenized/hashed for the
investigator view; the privacy layer decides what is revealed.
"""

from __future__ import annotations

import hashlib
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any


@dataclass
class Transaction:
    txn_id: str
    account_id: str
    amount: float
    currency: str
    mcc: str
    merchant: str
    city: str
    country: str
    device_id: str
    ip: str
    timestamp: datetime
    # Optional enriched fields
    beneficiary: str = ""
    card_present: bool = True


@dataclass
class FeatureContribution:
    name: str
    weight: float
    detail: str  # human-readable, tokenized-safe


@dataclass
class ScoreResult:
    txn_id: str
    account_id: str
    score: float  # 0..1
    band: str  # low / medium / high / critical
    features: list[FeatureContribution]


@dataclass
class PatternCluster:
    cluster_id: str
    kind: str  # velocity | device_ring | beneficiary_ring | geo_burst | threshold_smart
    score: float
    member_txns: list[str] = field(default_factory=list)
    accounts: list[str] = field(default_factory=list)
    description: str = ""
    first_seen: datetime | None = None
    last_seen: datetime | None = None


def _hash_token(value: str) -> str:
    if not value:
        return ""
    return "tok_" + hashlib.sha256(value.encode()).hexdigest()[:12]


def _parse_ts(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    # ISO string
    s = str(value)
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(timezone.utc)


def _money(value: float) -> str:
    return f"${value:,.2f}"


class Detector:
    def __init__(self, velocity_window_minutes: int = 30, velocity_max: int = 3) -> None:
        self.velocity_window = timedelta(minutes=velocity_window_minutes)
        self.velocity_max = velocity_max

    # ── public ──────────────────────────────────────────────────────────

    def score_transaction(
        self, txn: Transaction, baseline: dict[str, Any] | None = None
    ) -> ScoreResult:
        baseline = baseline or {}
        features: list[FeatureContribution] = []
        score = 0.0

        # Velocity: count of txns on this account within the window.
        recent = baseline.get("recent_txns", [])
        window_start = _parse_txn_ts(txn) - self.velocity_window
        count = sum(
            1
            for t in recent
            if t.get("account_id") == txn.account_id
            and _parse_ts(t.get("timestamp")) >= window_start
        )
        if count >= self.velocity_max + 2:
            features.append(
                FeatureContribution(
                    "velocity",
                    0.35,
                    f"{count} transactions on {_hash_token(txn.account_id)} in "
                    f"{self.velocity_window.seconds // 60} min",
                )
            )
            score += 0.35
        elif count >= self.velocity_max + 1:
            features.append(
                FeatureContribution(
                    "velocity",
                    0.18,
                    f"{count} transactions on {_hash_token(txn.account_id)} in "
                    f"{self.velocity_window.seconds // 60} min",
                )
            )
            score += 0.18

        # MCC deviation: merchant category not in the cardholder's usual set.
        usual_mccs = set(baseline.get("usual_mccs", []))
        if usual_mccs and txn.mcc not in usual_mccs:
            features.append(
                FeatureContribution(
                    "mcc_deviation",
                    0.25,
                    f"unusual merchant category {txn.mcc} for this cardholder",
                )
            )
            score += 0.25

        # Amount banding: just under reporting threshold, or far above baseline.
        amt_band = baseline.get("typical_amount", txn.amount)
        threshold = 10_000.0  # currency transaction report threshold
        if 0.75 * threshold <= txn.amount < threshold:
            features.append(
                FeatureContribution(
                    "amount_band",
                    0.22,
                    f"{_money(txn.amount)} sits just under the {_money(threshold)} reporting threshold",
                )
            )
            score += 0.22
        if amt_band and txn.amount > 3 * amt_band:
            features.append(
                FeatureContribution(
                    "amount_band",
                    0.15,
                    f"{_money(txn.amount)} vs typical {_money(amt_band)}",
                )
            )
            score += 0.15

        # Device / geo novelty.
        known_devices = set(baseline.get("known_devices", []))
        if txn.device_id and txn.device_id not in known_devices:
            features.append(
                FeatureContribution(
                    "device_novelty",
                    0.20,
                    f"first transaction on new device {_hash_token(txn.device_id)}",
                )
            )
            score += 0.20

        score = min(score, 1.0)
        band = _band(score)
        return ScoreResult(
            txn_id=txn.txn_id,
            account_id=txn.account_id,
            score=round(score, 3),
            band=band,
            features=features,
        )

    def find_clusters(
        self, txns: list[Transaction], window_minutes: int = 60
    ) -> list[PatternCluster]:
        clusters: list[PatternCluster] = []
        now = max((_parse_txn_ts(t) for t in txns), default=datetime.now(timezone.utc))
        window = timedelta(minutes=window_minutes)
        recent = [
            t
            for t in txns
            if now - _parse_txn_ts(t) <= window
        ]

        # Device ring: same device fingerprint across multiple accounts.
        by_device: dict[str, list[Transaction]] = defaultdict(list)
        for t in recent:
            if t.device_id:
                by_device[t.device_id].append(t)
        for device_id, group in by_device.items():
            accounts = sorted({t.account_id for t in group})
            if len(accounts) >= 2:
                clusters.append(
                    PatternCluster(
                        cluster_id=f"device:{_hash_token(device_id)}",
                        kind="device_ring",
                        score=0.6 + 0.05 * min(len(accounts) - 1, 4),
                        member_txns=[t.txn_id for t in group],
                        accounts=accounts,
                        description=(
                            f"{len(accounts)} accounts share device "
                            f"{_hash_token(device_id)}"
                        ),
                        first_seen=min(_parse_txn_ts(t) for t in group),
                        last_seen=max(_parse_txn_ts(t) for t in group),
                    )
                )

        # Beneficiary ring: same beneficiary across multiple accounts.
        by_beneficiary: dict[str, list[Transaction]] = defaultdict(list)
        for t in recent:
            if t.beneficiary:
                by_beneficiary[t.beneficiary].append(t)
        for beneficiary, group in by_beneficiary.items():
            accounts = sorted({t.account_id for t in group})
            if len(accounts) >= 2:
                clusters.append(
                    PatternCluster(
                        cluster_id=f"beneficiary:{_hash_token(beneficiary)}",
                        kind="beneficiary_ring",
                        score=0.55 + 0.05 * min(len(accounts) - 1, 4),
                        member_txns=[t.txn_id for t in group],
                        accounts=accounts,
                        description=(
                            f"{len(accounts)} accounts pay the same beneficiary "
                            f"{_hash_token(beneficiary)}"
                        ),
                        first_seen=min(_parse_txn_ts(t) for t in group),
                        last_seen=max(_parse_txn_ts(t) for t in group),
                    )
                )

        # Velocity burst: many accounts each with rapid txns in a short window.
        by_account: dict[str, list[Transaction]] = defaultdict(list)
        for t in recent:
            by_account[t.account_id].append(t)
        burst_accounts = [
            (acct, group)
            for acct, group in by_account.items()
            if len(group) >= 3
        ]
        if len(burst_accounts) >= 2:
            accounts = sorted(acct for acct, _ in burst_accounts)
            members = [t.txn_id for _, group in burst_accounts for t in group]
            clusters.append(
                PatternCluster(
                    cluster_id="velocity:burst",
                    kind="velocity",
                    score=0.5 + 0.05 * min(len(accounts) - 1, 5),
                    member_txns=members,
                    accounts=accounts,
                    description=(
                        f"{len(accounts)} accounts with rapid repeated transactions "
                        f"within {window_minutes} minutes"
                    ),
                    first_seen=min(_parse_txn_ts(t) for _, g in burst_accounts for t in g),
                    last_seen=max(_parse_txn_ts(t) for _, g in burst_accounts for t in g),
                )
            )

        clusters.sort(key=lambda c: c.score, reverse=True)
        return clusters

    # ── helpers ─────────────────────────────────────────────────────────


def _parse_txn_ts(txn: Transaction) -> datetime:
    return txn.timestamp if txn.timestamp.tzinfo else txn.timestamp.replace(
        tzinfo=timezone.utc
    )


def _band(score: float) -> str:
    if score >= 0.7:
        return "critical"
    if score >= 0.45:
        return "high"
    if score >= 0.2:
        return "medium"
    return "low"
