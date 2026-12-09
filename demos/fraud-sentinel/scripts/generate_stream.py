"""Synthetic transaction stream generator for Fraud Sentinel.

Produces labelled, realistic-but-fake transactions. Can inject a planted attack
pattern (device ring + velocity burst) on demand for repeatable demos.
Everything here is synthetic; nothing real, nothing private.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

MERCHANTS = [
    ("WholeForks Grocery", "5411"),
    ("Metro Fuel", "5541"),
    ("City Transit", "4111"),
    ("Java Bean Cafe", "5812"),
    "BestBuy Electronics",  # placeholder handled below
]
MERCHANT_LIST = [
    ("WholeForks Grocery", "5411"),
    ("Metro Fuel", "5541"),
    ("City Transit", "4111"),
    ("Java Bean Cafe", "5812"),
    ("Amazon Mktplace", "5999"),
    ("Shell Gas", "5541"),
    ("Starbucks", "5812"),
    ("Target", "5311"),
    ("Walmart", "5311"),
    ("Chevron", "5541"),
    ("Uber", "4121"),
    ("Lyft", "4121"),
    ("AirBnB", "7011"),
    ("Marriott", "7011"),
    ("Best Buy", "5732"),
    ("Apple Store", "5732"),
    ("CVS Pharmacy", "5912"),
    ("Walgreens", "5912"),
    ("Home Depot", "5200"),
    ("McDonald's", "5814"),
]

CITIES = [
    ("Seattle", "US"),
    ("Portland", "US"),
    ("San Francisco", "US"),
    ("Austin", "US"),
    ("Chicago", "US"),
    ("New York", "US"),
    ("Miami", "US"),
    ("Denver", "US"),
    ("Vancouver", "CA"),
    ("Toronto", "CA"),
    ("London", "GB"),
    ("Berlin", "DE"),
]

DEVICES = [f"dev_{i:04d}" for i in range(200)]
BENEFICIARIES = [f"payee_{i:04d}" for i in range(120)]


@dataclass
class TxnSpec:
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
    timestamp: str
    beneficiary: str
    card_present: bool


def _rand_ts(start: datetime, end: datetime) -> str:
    delta = int((end - start).total_seconds())
    ts = start + timedelta(seconds=random.randint(0, delta))
    return ts.astimezone(timezone.utc).isoformat()


def generate_normal(
    seed: int = 42, count: int = 200, hours_back: int = 24
) -> list[TxnSpec]:
    random.seed(seed)
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=hours_back)
    txns: list[TxnSpec] = []
    for i in range(count):
        merchant, mcc = random.choice(MERCHANT_LIST)
        city, country = random.choice(CITIES)
        amount = round(random.uniform(5, 400), 2)
        txns.append(
            TxnSpec(
                txn_id=f"txn_{i:06d}",
                account_id=f"acct_{random.randint(1, 40):04d}",
                amount=amount,
                currency="USD",
                mcc=mcc,
                merchant=merchant,
                city=city,
                country=country,
                device_id=random.choice(DEVICES),
                ip=f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}",
                timestamp=_rand_ts(start, now),
                beneficiary=random.choice(BENEFICIARIES) if random.random() < 0.3 else "",
                card_present=random.random() < 0.85,
            )
        )
    txns.sort(key=lambda t: t.timestamp)
    return txns


def inject_attack(
    txns: list[TxnSpec],
    seed: int = 7,
    accounts: int = 3,
    txns_per_account: int = 4,
    minutes_span: int = 15,
) -> list[TxnSpec]:
    """Plant a device-ring + velocity-burst attack pattern. Returns new txns."""
    random.seed(seed)
    now = datetime.now(timezone.utc)
    start = now - timedelta(minutes=minutes_span)
    shared_device = "dev_att_0001"
    shared_ip = "203.0.113.50"
    beneficiary = "payee_att_9999"
    new_txns: list[TxnSpec] = []
    idx = len(txns)
    for a in range(accounts):
        acct = f"acct_att_{a:04d}"
        for j in range(txns_per_account):
            seconds = a * (minutes_span * 60 // accounts) + j * 60
            ts = (start + timedelta(seconds=seconds)).astimezone(timezone.utc).isoformat()
            new_txns.append(
                TxnSpec(
                    txn_id=f"txn_{idx:06d}",
                    account_id=acct,
                    amount=round(random.uniform(900, 2_900), 2),
                    currency="USD",
                    mcc="4829",  # money transfer / wire
                    merchant="Global Wire Remit",
                    city="Miami",
                    country="US",
                    device_id=shared_device,
                    ip=shared_ip,
                    timestamp=ts,
                    beneficiary=beneficiary,
                    card_present=False,
                )
            )
            idx += 1
    return new_txns


def to_dicts(txns: list[TxnSpec]) -> list[dict[str, Any]]:
    return [asdict(t) for t in txns]


def save(txns: list[TxnSpec], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(to_dicts(txns), fh, indent=2)


if __name__ == "__main__":  # pragma: no cover
    normal = generate_normal()
    attack = inject_attack(normal)
    all_txns = normal + attack
    all_txns.sort(key=lambda t: t.timestamp)
    save(all_txns, Path(__file__).resolve().parents[1] / "data" / "vault" / "stream.json")
    print(f"wrote {len(all_txns)} transactions ({len(attack)} attack)")
