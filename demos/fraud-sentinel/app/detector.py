"""Classic data-science fraud detection core (deterministic, no model).

Scores transactions and clusters them into patterns:
- velocity: too many transactions on a card/account in a window
- mcc deviation: spending at merchant categories the cardholder rarely uses
- amount banding: amounts just under reporting thresholds, or far above baseline
- device/geo mismatch: new device, or geo far from home
- entity links: shared device fingerprint / IP / beneficiary across accounts -> rings
- velocity bursts: one account, many transactions in minutes
- unsupervised amount anomaly: robust z-score (median / MAD) against the account's own history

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
class Evidence:
    """One reason a cluster was raised (risk) or a reason to doubt it (mitigating).

    `detail` is written for the investigator view: entity values appear only as
    tokens, amounts only as bands or thresholds, places only as "home country".
    """

    name: str
    weight: float
    detail: str


@dataclass
class PatternCluster:
    cluster_id: str
    kind: str  # entity_ring | velocity_burst
    score: float
    member_txns: list[str] = field(default_factory=list)
    accounts: list[str] = field(default_factory=list)
    description: str = ""
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    risk: list[Evidence] = field(default_factory=list)
    mitigating: list[Evidence] = field(default_factory=list)
    links: list[dict[str, Any]] = field(default_factory=list)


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

    # ── clustering ──────────────────────────────────────────────────────
    #
    # Two detectors, and a transaction belongs to at most one cluster:
    #   entity rings    accounts joined by a shared device, network address or
    #                   payee (union-find), so one ring is ONE cluster however
    #                   many links hold it together
    #   velocity bursts one account, many transactions in minutes
    #
    # A cluster's score is a noisy-OR of its risk evidence. Mitigating evidence
    # (a travel notice, a known subscription) is reported beside the score and
    # never folded into it: the point of the demo is that a human weighs it.

    def find_clusters(
        self, txns: list[Transaction], context: dict[str, Any] | None = None
    ) -> list[PatternCluster]:
        context = context or {}
        by_account: dict[str, list[Transaction]] = defaultdict(list)
        for t in sorted(txns, key=_parse_txn_ts):
            by_account[t.account_id].append(t)

        clusters = self._entity_rings(txns, by_account, context)
        claimed = {tid for c in clusters for tid in c.member_txns}
        clusters += self._velocity_bursts(by_account, claimed, context)
        clusters.sort(key=lambda c: c.score, reverse=True)
        return clusters

    # entity rings ───────────────────────────────────────────────────────

    def _entity_rings(self, txns, by_account, context) -> list[PatternCluster]:
        entities: dict[tuple[str, str], set[str]] = defaultdict(set)
        for t in txns:
            for kind, value in (("device", t.device_id), ("network address", t.ip), ("payee", t.beneficiary)):
                if value:
                    entities[(kind, value)].add(t.account_id)
        shared = {k: accts for k, accts in entities.items() if len(accts) >= 2}

        parent: dict[str, str] = {}

        def find(a: str) -> str:
            parent.setdefault(a, a)
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for accts in shared.values():
            first, *rest = sorted(accts)
            for other in rest:
                parent[find(other)] = find(first)

        groups: dict[str, set[str]] = defaultdict(set)
        for accts in shared.values():
            for a in accts:
                groups[find(a)].add(a)

        accounts_meta = context.get("accounts", {})
        anchor = _parse_ts(context["anchor"]) if context.get("anchor") else None
        out: list[PatternCluster] = []
        for accounts in groups.values():
            links = [(k, v) for (k, v), accts in shared.items() if accts <= accounts]
            link_values = {(k, v) for k, v in links}
            members = [
                t for t in txns
                if t.account_id in accounts and (
                    ("device", t.device_id) in link_values
                    or ("network address", t.ip) in link_values
                    or ("payee", t.beneficiary) in link_values
                )
            ]
            if not members:
                continue
            n = len(accounts)
            kinds = sorted({k for k, _ in links})
            risk: list[Evidence] = []
            for kind, weight in (("device", 0.35), ("network address", 0.20), ("payee", 0.30)):
                vals = [v for k, v in links if k == kind]
                if vals:
                    risk.append(Evidence(
                        f"shared_{kind.replace(' ', '_')}", weight,
                        f"{n} accounts use one {kind} ({', '.join(_hash_token(v) for v in vals)})",
                    ))
            structured = [t for t in members if 0.75 * CTR_THRESHOLD <= t.amount < CTR_THRESHOLD]
            if len(structured) >= 2:
                risk.append(Evidence(
                    "structuring", 0.45,
                    f"{len(structured)} transfers between ${0.75 * CTR_THRESHOLD:,.0f} and "
                    f"${CTR_THRESHOLD:,.0f}: each just under the cash reporting threshold",
                ))
            if anchor:
                young = [a for a in accounts
                         if a in accounts_meta and anchor - _parse_ts(accounts_meta[a]["opened"]) <= timedelta(days=30)]
                if young:
                    risk.append(Evidence("new_accounts", 0.25,
                                         f"{len(young)} of {n} accounts opened in the last 30 days"))
            span = _parse_txn_ts(members[-1]) - _parse_txn_ts(members[0]) if len(members) > 1 else timedelta(0)
            if len(members) >= 4 and span <= timedelta(minutes=30):
                risk.append(Evidence("tight_window", 0.15,
                                     f"{len(members)} linked transactions inside {_minutes(span)}"))
            if all(not t.card_present for t in members):
                risk.append(Evidence("card_not_present", 0.10, "every linked transaction is card-not-present"))

            mitigating: list[Evidence] = []
            households = {accounts_meta.get(a, {}).get("household") for a in accounts}
            if len(households) == 1 and None not in households:
                mitigating.append(Evidence("same_household", 0.0,
                                           ("both accounts are" if n == 2 else f"all {n} accounts are") + " registered to one household on file"))
            if all(t.amount < 200 for t in members):
                mitigating.append(Evidence("everyday_amounts", 0.0,
                                           "every linked amount is everyday-sized (under $200)"))

            members.sort(key=_parse_txn_ts)
            accts_sorted = sorted(accounts)
            out.append(PatternCluster(
                cluster_id="ring:" + _hash_token("|".join(accts_sorted))[4:],
                kind="entity_ring",
                score=_noisy_or(risk),
                member_txns=[t.txn_id for t in members],
                accounts=accts_sorted,
                description=f"{n} accounts linked by a shared {_join(kinds)}",
                first_seen=_parse_txn_ts(members[0]),
                last_seen=_parse_txn_ts(members[-1]),
                risk=risk,
                mitigating=mitigating,
                links=[{"type": k, "token": _hash_token(v), "accounts": len(shared[(k, v)])} for k, v in sorted(links)],
            ))
        return out

    # velocity bursts ─────────────────────────────────────────────────────

    def _velocity_bursts(self, by_account, claimed, context) -> list[PatternCluster]:
        accounts_meta = context.get("accounts", {})
        out: list[PatternCluster] = []
        for acct, history in by_account.items():
            free = [t for t in history if t.txn_id not in claimed]
            for burst in _bursts(free, BURST_GAP, BURST_MIN):
                ids = {t.txn_id for t in burst}
                base = [t for t in history if t.txn_id not in ids]
                risk, mitigating = self._burst_evidence(acct, burst, base, accounts_meta.get(acct, {}), context)
                span = _parse_txn_ts(burst[-1]) - _parse_txn_ts(burst[0])
                out.append(PatternCluster(
                    cluster_id="burst:" + _hash_token(acct + burst[0].txn_id)[4:],
                    kind="velocity_burst",
                    score=_noisy_or(risk),
                    member_txns=[t.txn_id for t in burst],
                    accounts=[acct],
                    description=f"1 account, {len(burst)} transactions in {_minutes(span)}",
                    first_seen=_parse_txn_ts(burst[0]),
                    last_seen=_parse_txn_ts(burst[-1]),
                    risk=risk,
                    mitigating=mitigating,
                    links=[],
                ))
        return out

    def _burst_evidence(self, acct, burst, base, meta, context):
        n = len(burst)
        risk: list[Evidence] = []
        span = _parse_txn_ts(burst[-1]) - _parse_txn_ts(burst[0])
        days = max(1.0, (_parse_txn_ts(base[-1]) - _parse_txn_ts(base[0])).total_seconds() / 86400) if len(base) > 1 else 1.0
        per_day = len(base) / days
        risk.append(Evidence("velocity", 0.30,
                             f"{n} transactions in {_minutes(span)}; this account averages {per_day:.1f} a day"))

        known_devices = {t.device_id for t in base if t.device_id}
        new_devs = sorted({t.device_id for t in burst if t.device_id and t.device_id not in known_devices})
        if new_devs:
            risk.append(Evidence("new_device", 0.20,
                                 f"first activity from device {', '.join(_hash_token(d) for d in new_devs)}"))

        usual = {t.mcc for t in base}
        odd = [t for t in burst if t.mcc not in usual]
        if usual and len(odd) / n >= 0.5:
            risk.append(Evidence("mcc_deviation", 0.25,
                                 f"{len(odd)} of {n} at merchant categories this cardholder has never used"))

        micro = [t for t in burst if t.amount < 5]
        if len(micro) >= 5:
            risk.append(Evidence("micro_amounts", 0.30,
                                 f"{len(micro)} charges under $5: the shape of card testing"))

        z = _robust_z_max(burst, base)
        if z is not None and z >= 6:
            risk.append(Evidence("amount_anomaly", 0.30,
                                 f"largest charge is {z:.0f} robust deviations above this account's history "
                                 "(unsupervised: median / MAD of past amounts)"))

        home = meta.get("home_country", "US")
        abroad = [t for t in burst if t.country and t.country != home and t.city != "Online"]
        if abroad:
            risk.append(Evidence("foreign_geo", 0.25,
                                 f"{len(abroad)} of {n} outside the cardholder's home country"))

        cnp = [t for t in burst if not t.card_present]
        if len(cnp) / n >= 0.8:
            risk.append(Evidence("card_not_present", 0.10, f"{len(cnp)} of {n} card-not-present"))

        mitigating: list[Evidence] = []
        for notice in context.get("travel_notices", []):
            if notice["account_id"] != acct:
                continue
            lo, hi = _parse_ts(notice["from"]), _parse_ts(notice["to"])
            covered = [t for t in abroad if t.country == notice["country"] and lo <= _parse_txn_ts(t) <= hi]
            if abroad and len(covered) == len(abroad):
                filed = _parse_txn_ts(burst[0]) - _parse_ts(notice["filed"])
                mitigating.append(Evidence("travel_notice", 0.0,
                                           f"travel notice on file covers this country and these dates "
                                           f"(filed {filed.days} days before the first charge)"))
        for rec in context.get("recurring", []):
            if rec["account_id"] != acct:
                continue
            hits = [t for t in burst if t.merchant == rec["merchant"] and abs(t.amount - rec["amount"]) < 0.01]
            if hits:
                mitigating.append(Evidence("recurring_match", 0.0,
                                           f"{len(hits)} charge matches a subscription billed for {rec['months']} months "
                                           "at the same amount"))
        present = [t for t in burst if t.card_present]
        if len(present) / n >= 0.6:
            mitigating.append(Evidence("card_present", 0.0,
                                       f"{len(present)} of {n} were card-present (chip), not keyed online"))
        return risk, mitigating


# ── helpers ─────────────────────────────────────────────────────────────

CTR_THRESHOLD = 10_000.0          # US currency transaction report threshold
BURST_GAP = timedelta(minutes=5)  # consecutive txns closer than this chain into a burst
BURST_MIN = 6                     # ...and a chain this long is a burst


def _bursts(txns: list[Transaction], gap: timedelta, minimum: int) -> list[list[Transaction]]:
    runs: list[list[Transaction]] = []
    cur: list[Transaction] = []
    for t in txns:
        if cur and _parse_txn_ts(t) - _parse_txn_ts(cur[-1]) > gap:
            if len(cur) >= minimum:
                runs.append(cur)
            cur = []
        cur.append(t)
    if len(cur) >= minimum:
        runs.append(cur)
    return runs


def _robust_z_max(burst: list[Transaction], base: list[Transaction]) -> float | None:
    amounts = [t.amount for t in base]
    if len(amounts) < 8:
        return None
    med = statistics.median(amounts)
    mad = statistics.median(abs(a - med) for a in amounts)
    if mad <= 0:
        return None
    return max((t.amount - med) / (1.4826 * mad) for t in burst)


def _noisy_or(evidence: list[Evidence]) -> float:
    keep = 1.0
    for e in evidence:
        keep *= 1.0 - e.weight
    return round(1.0 - keep, 3)


def _minutes(span: timedelta) -> str:
    m = max(1, round(span.total_seconds() / 60))
    return f"{m} minute" + ("" if m == 1 else "s")


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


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
