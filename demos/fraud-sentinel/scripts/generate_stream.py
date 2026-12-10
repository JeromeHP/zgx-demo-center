"""Synthetic transaction stream for Fraud Sentinel — deterministic, labelled synthetic.

    python3 scripts/generate_stream.py          # rewrites data/vault/{stream,context}.json + data/_planted_issues.json
    python3 scripts/generate_stream.py --out /tmp/x   # elsewhere (the determinism test uses this)

Everything here is invented: account ids, devices, IPs, merchants-as-cardholders
see them. The same seed and the same ANCHOR always produce byte-identical files,
so the committed data, the detector's scores and the presenter script never drift.

The stream is ~30 days of ordinary activity for 40 cardholders, each with a home
city, their own devices, their own home IP and a stable set of merchants, plus
four planted situations the demo is built around:

  A  mule ring       3 brand-new accounts, one phone, one IP, structured wires
                     just under $10k to one payee inside 20 minutes      -> Block
  B  card testing    one existing card, 14 card-not-present micro-charges at
                     different online merchants in 6 minutes, new device -> Block
  C  traveller       an existing cardholder on a new phone in London: a burst of
                     airport / hotel / transit spend and a larger hotel deposit.
                     It scores like fraud. A travel notice and an 11-month
                     recurring subscription are on file                  -> Approve
  D  household       two accounts that share a home tablet and home IP, buying
                     groceries. A weak link, just above the alert line   -> noise

Which txns belong to which situation is written to data/_planted_issues.json for
the tests and the end-to-end harness. The detector never reads that file.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SEED = 20261204
ANCHOR = datetime(2026, 12, 4, 18, 0, 0, tzinfo=timezone.utc)   # "now" for the demo
HISTORY_DAYS = 30
N_ACCOUNTS = 40

ROOT = Path(__file__).resolve().parents[1]

# (merchant, mcc) — everyday card spend
EVERYDAY = [
    ("WholeForks Grocery", "5411"), ("Fresh Basket Market", "5411"),
    ("Metro Fuel", "5541"), ("Corner Gas", "5541"),
    ("Java Bean Cafe", "5814"), ("Daily Grind Coffee", "5814"),
    ("City Transit", "4111"), ("RideNow", "4121"),
    ("Target Plus", "5311"), ("ValueMart", "5311"),
    ("Corner Pharmacy", "5912"), ("Hearth & Home Hardware", "5200"),
    ("Noodle House", "5812"), ("Trattoria Uno", "5812"),
    ("PageTurner Books", "5942"), ("FitLife Gym", "7997"),
]
HOME_CITIES = ["Seattle", "Portland", "Denver", "Austin", "Chicago", "Atlanta", "Boston", "Phoenix"]

# Online merchants used by the card-testing script (digital goods / app stores)
CARD_TEST_MERCHANTS = [
    ("PixelVault Games", "5816"), ("QuickTop eGift", "5999"), ("AppHub Store", "5818"),
    ("StreamBox Rentals", "5815"), ("eDonate Now", "8398"), ("CloudNote Pro", "5734"),
    ("TuneDrop Music", "5815"), ("GiftKey Cards", "5999"), ("SnapPrint Online", "5734"),
    ("ByteBuddy VPN", "5734"), ("Lumen eBooks", "5815"), ("ArcadeOne Credits", "5816"),
    ("PetPal Subscriptions", "5999"), ("FontForge Assets", "5734"),
]

TRAVELLER = "acct_0023"
CARD_TESTED = "acct_0017"
HOUSEHOLD = ("acct_0031", "acct_0032")
MULES = ("acct_9101", "acct_9102", "acct_9103")


def _iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat()


class _Gen:
    def __init__(self) -> None:
        self.rng = random.Random(SEED)
        self.txns: list[dict[str, Any]] = []
        self.accounts: dict[str, dict[str, Any]] = {}

    def add(self, **kw: Any) -> str:
        txn = {
            "txn_id": "",
            "account_id": kw["account_id"],
            "amount": round(kw["amount"], 2),
            "currency": "USD",
            "mcc": kw["mcc"],
            "merchant": kw["merchant"],
            "city": kw["city"],
            "country": kw.get("country", "US"),
            "device_id": kw.get("device_id", ""),
            "ip": kw.get("ip", ""),
            "timestamp": _iso(kw["ts"]),
            "beneficiary": kw.get("beneficiary", ""),
            "card_present": kw.get("card_present", True),
            "synthetic": True,
        }
        self.txns.append(txn)
        return kw["account_id"]

    # ── ordinary cardholders ───────────────────────────────────────────

    def background(self) -> None:
        rng = self.rng
        for n in range(1, N_ACCOUNTS + 1):
            acct = f"acct_{n:04d}"
            city = rng.choice(HOME_CITIES)
            favourites = rng.sample(EVERYDAY, 6)
            phone = f"dev_{n:04d}_phone"
            home_ip = f"10.{n}.{rng.randint(0, 255)}.{rng.randint(2, 254)}"
            self.accounts[acct] = {
                "opened": _iso(ANCHOR - timedelta(days=rng.randint(400, 3000))),
                "home_city": city,
                "home_country": "US",
                "household": f"hh_{n:04d}",
            }
            # ~0.7 txns a day, never two within 20 minutes of each other
            count = rng.randint(16, 26)
            offsets = sorted(rng.sample(range(60, HISTORY_DAYS * 24 * 60, 37), count))
            for minute in offsets:
                merchant, mcc = rng.choice(favourites)
                cp = mcc not in ("4121",) and rng.random() < 0.9
                self.add(
                    account_id=acct, ts=ANCHOR - timedelta(minutes=minute),
                    amount=rng.uniform(6, 140), mcc=mcc, merchant=merchant, city=city,
                    device_id=phone if not cp else "", ip=home_ip if not cp else "",
                    card_present=cp,
                )
            # the occasional rent / utility transfer to the cardholder's own payee
            if rng.random() < 0.4:
                self.add(
                    account_id=acct, ts=ANCHOR - timedelta(days=rng.randint(3, 25), minutes=rng.randint(0, 600)),
                    amount=rng.uniform(900, 2200), mcc="4900", merchant="Utility / rent transfer",
                    city=city, device_id=phone, ip=home_ip, card_present=False,
                    beneficiary=f"payee_{n:04d}_landlord",
                )

    # ── A: mule ring ──────────────────────────────────────────────────

    def mule_ring(self) -> None:
        rng = self.rng
        start = ANCHOR - timedelta(minutes=48)
        for i, acct in enumerate(MULES):
            self.accounts[acct] = {
                "opened": _iso(ANCHOR - timedelta(days=4 + i)),
                "home_city": "Miami", "home_country": "US", "household": f"hh_m{i}",
            }
            # one small funding deposit each, days earlier, from its own setup device
            self.add(
                account_id=acct, ts=ANCHOR - timedelta(days=3, hours=i),
                amount=rng.uniform(20, 60), mcc="5411", merchant="Fresh Basket Market",
                city="Miami", device_id=f"dev_m{i}_setup", ip=f"10.200.{i}.7", card_present=False,
            )
            for j in range(2):
                self.add(
                    account_id=acct, ts=start + timedelta(minutes=i * 6 + j * 3, seconds=rng.randint(0, 50)),
                    amount=rng.uniform(8_600, 9_950), mcc="4829", merchant="Global Wire Remit",
                    city="Miami", device_id="dev_shared_android_7f", ip="203.0.113.50",
                    beneficiary="payee_offshore_trading_ltd", card_present=False,
                )

    # ── B: card testing ───────────────────────────────────────────────

    def card_testing(self) -> None:
        rng = self.rng
        start = ANCHOR - timedelta(minutes=95)
        for k, (merchant, mcc) in enumerate(CARD_TEST_MERCHANTS):
            self.add(
                account_id=CARD_TESTED, ts=start + timedelta(seconds=k * 25 + rng.randint(0, 9)),
                amount=rng.uniform(1.0, 3.99), mcc=mcc, merchant=merchant,
                city="Online", country="US", device_id="dev_headless_b2", ip="198.51.100.23",
                card_present=False,
            )

    # ── C: the traveller who looks like fraud ─────────────────────────

    def traveller(self) -> None:
        home = self.accounts[TRAVELLER]["home_city"]
        # the subscription, billed monthly for 11 months; the last 1 month is in-stream
        self.add(
            account_id=TRAVELLER, ts=ANCHOR - timedelta(days=28, hours=3),
            amount=15.99, mcc="4899", merchant="StreamFlix", city=home,
            device_id="dev_0023_phone", ip="10.23.1.1", card_present=False,
        )
        start = ANCHOR - timedelta(minutes=140)
        burst = [
            (0, 34.50, "4112", "Heathrow Express", True),
            (2, 6.80, "5814", "Pret Station Cafe", True),
            (4, 1_240.00, "7011", "Thameside Hotel (deposit)", True),
            (6, 48.20, "4121", "London Black Cab", True),
            (8, 15.99, "4899", "StreamFlix", False),
            (9, 210.00, "6051", "Travelex Exchange", True),
            (11, 27.60, "5912", "Boots Pharmacy", True),
            (13, 92.40, "5812", "Dishoom Covent Garden", True),
        ]
        for minute, amt, mcc, merchant, cp in burst:
            self.add(
                account_id=TRAVELLER, ts=start + timedelta(minutes=minute, seconds=17),
                amount=amt, mcc=mcc, merchant=merchant, city="London", country="GB",
                device_id="dev_0023_newphone", ip="81.2.69.160", card_present=cp,
            )

    # ── D: household on one tablet ────────────────────────────────────

    def household(self) -> None:
        a, b = HOUSEHOLD
        city = self.accounts[a]["home_city"]
        self.accounts[b]["home_city"] = city
        self.accounts[b]["household"] = self.accounts[a]["household"]
        for k, (acct, hours) in enumerate([(a, 30), (b, 22), (a, 9), (b, 3)]):
            self.add(
                account_id=acct, ts=ANCHOR - timedelta(hours=hours, minutes=7 * k),
                amount=[64.10, 38.75, 112.30, 51.05][k], mcc="5411", merchant="WholeForks Grocery (delivery)",
                city=city, device_id="dev_home_tablet_c1", ip="10.31.0.20", card_present=False,
            )

    # ── output ────────────────────────────────────────────────────────

    def build(self) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        self.background()
        self.mule_ring()
        self.card_testing()
        self.traveller()
        self.household()

        self.txns.sort(key=lambda t: (t["timestamp"], t["account_id"], t["merchant"]))
        for i, t in enumerate(self.txns):
            t["txn_id"] = f"txn_{i:05d}"

        def ids(pred) -> list[str]:
            return [t["txn_id"] for t in self.txns if pred(t)]

        planted = {
            "demo": "fraud-sentinel",
            "version": "2",
            "note": "Ground truth for tests and scripts/run_e2e.py. The detector never reads this file.",
            "clusters": {
                "A_mule_ring": {"expect": "block", "accounts": list(MULES),
                                "txns": ids(lambda t: t["device_id"] == "dev_shared_android_7f")},
                "B_card_testing": {"expect": "block", "accounts": [CARD_TESTED],
                                   "txns": ids(lambda t: t["device_id"] == "dev_headless_b2")},
                "C_traveller": {"expect": "approve", "accounts": [TRAVELLER],
                                "txns": ids(lambda t: t["device_id"] == "dev_0023_newphone")},
                "D_household": {"expect": "below_threshold_after_fp", "accounts": list(HOUSEHOLD),
                                "txns": ids(lambda t: t["device_id"] == "dev_home_tablet_c1")},
            },
        }
        context = {
            "synthetic": True,
            "anchor": _iso(ANCHOR),
            "accounts": self.accounts,
            "travel_notices": [
                {"account_id": TRAVELLER, "country": "GB", "filed": _iso(ANCHOR - timedelta(days=6)),
                 "from": _iso(ANCHOR - timedelta(days=2)), "to": _iso(ANCHOR + timedelta(days=8))},
            ],
            "recurring": [
                {"account_id": TRAVELLER, "merchant": "StreamFlix", "amount": 15.99, "months": 11},
            ],
        }
        return self.txns, context, planted


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data", help="data dir (default: this demo's data/)")
    out = ap.parse_args().out
    txns, context, planted = _Gen().build()
    vault = out / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    (vault / "stream.json").write_text(json.dumps(txns, indent=1) + "\n", encoding="utf-8")
    (vault / "context.json").write_text(json.dumps(context, indent=1) + "\n", encoding="utf-8")
    (out / "_planted_issues.json").write_text(json.dumps(planted, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(txns)} synthetic transactions, {len(context['accounts'])} accounts")


if __name__ == "__main__":
    main()
