"""Scenario registry: the synthetic documents in samples/ and their metadata.

Every person, number and address in samples/ is invented (scripts/make_samples.py
generates them deterministically). Ground truth for the eval lives beside them
in samples/expected/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

SAMPLES_DIR = Path(os.getenv("PII_SAMPLES_DIR", Path(__file__).resolve().parents[1] / "samples"))


def scenarios() -> list[dict]:
    path = SAMPLES_DIR / "scenarios.json"
    if not path.is_file():
        return []
    items = json.loads(path.read_text(encoding="utf-8"))["scenarios"]
    return [s for s in items if (SAMPLES_DIR / s["file"]).is_file()]


def get(scenario_id: str) -> dict | None:
    return next((s for s in scenarios() if s["id"] == scenario_id), None)


def read(scenario: dict) -> bytes:
    return (SAMPLES_DIR / scenario["file"]).read_bytes()
