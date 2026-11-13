"""
Redaction policy presets (backend/policies/*.json).

A policy answers one question per category -- redact, review, or keep -- and
cites the rule that says so, so every line of the audit report can point at
the regulation behind it. The agent reads `guidance` and `contextual_focus`;
the span router (spans.route) reads `action()`. Nothing else decides.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from backend.categories import CATEGORIES

POLICY_DIR = Path(__file__).resolve().parent / "policies"
ORDER = ["hipaa", "ferpa", "cjis", "gdpr", "general"]
ACTIONS = ("redact", "review", "keep")


@dataclass
class Policy:
    id: str
    name: str
    short: str
    citation: str
    summary: str
    guidance: str
    contextual_focus: str
    ner_labels: list[str]
    table: dict[str, tuple[str, str]]       # category -> (action, rule)
    default: tuple[str, str]

    def action(self, category: str) -> str:
        return self.table.get(category, self.default)[0]

    def rule(self, category: str) -> str:
        return f"{self.citation} {self.table.get(category, self.default)[1]}"

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "short": self.short, "citation": self.citation,
            "summary": self.summary,
            "categories": {c: {"action": a, "rule": r} for c, (a, r) in self.table.items()},
        }

    def agent_brief(self) -> str:
        """What the orchestrator sees after set_plan: the policy in a few lines."""
        by_action: dict[str, list[str]] = {a: [] for a in ACTIONS}
        for c in CATEGORIES:
            by_action[self.action(c)].append(c)
        return (f"{self.name} ({self.citation}). {self.guidance}\n"
                f"Always redact: {', '.join(by_action['redact'])}.\n"
                f"Human review: {', '.join(by_action['review'])}.\n"
                f"Keep: {', '.join(by_action['keep']) or 'none'}.")


def _load(path: Path) -> Policy:
    raw = json.loads(path.read_text(encoding="utf-8"))
    table: dict[str, tuple[str, str]] = {}
    for g in raw["groups"]:
        if g["action"] not in ACTIONS:
            raise ValueError(f"{path.name}: unknown action {g['action']!r}")
        for c in g["categories"]:
            if c not in CATEGORIES:
                raise ValueError(f"{path.name}: unknown category {c!r}")
            if c in table:
                raise ValueError(f"{path.name}: {c} listed twice")
            table[c] = (g["action"], g["rule"])
    d = raw["default"]
    return Policy(raw["id"], raw["name"], raw["short"], raw["citation"], raw["summary"], raw["guidance"],
                  raw.get("contextual_focus", ""), raw.get("ner_labels", []), table, (d["action"], d["rule"]))


def load_all() -> dict[str, Policy]:
    found = {p.id: p for p in (_load(f) for f in sorted(POLICY_DIR.glob("*.json")))}
    return {k: found[k] for k in ORDER if k in found} | {k: v for k, v in found.items() if k not in ORDER}


POLICIES = load_all()
