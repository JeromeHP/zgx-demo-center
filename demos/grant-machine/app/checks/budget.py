"""Deterministic budget validation (Phase 5.3). No LLM involved."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.ingest.loaders import LoaderError, load

_MTDC_EXCLUDED = {"senior_personnel", "other_personnel", "fringe", "equipment", "participant_support", "indirect"}
_PERSONNEL_CATEGORIES = {"senior_personnel", "other_personnel"}
_INDIRECT_EXCLUDED_CATEGORIES = {"equipment", "participant_support"}

_FRINGE_RATE_RE = re.compile(r"fringe[^%\n]{0,60}?(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)


def _round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


@dataclass
class BudgetIssue:
    code: str
    severity: str  # "high" | "medium" | "low"
    detail: str
    evidence: list[str] = field(default_factory=list)


@dataclass
class BudgetCheckResult:
    total_usd: int
    cap_usd: int
    over_by_usd: int
    fringe_rate_budget: float | None
    fringe_rate_agreement: float | None
    total_if_agreement_fringe_usd: int | None
    issues: list[BudgetIssue] = field(default_factory=list)


def _parse_fringe_rate_from_text(text: str) -> float | None:
    m = _FRINGE_RATE_RE.search(text)
    if not m:
        return None
    return float(m.group(1)) / 100.0


def _group_by_year(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    by_year: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_year.setdefault(row["year"], []).append(row)
    return by_year


def _recompute_total_with_fringe_rate(rows: list[dict[str, str]], new_fringe_rate: float) -> int:
    total = 0
    for year_rows in _group_by_year(rows).values():
        personnel = sum(int(r["amount_usd"]) for r in year_rows if r["category"] in _PERSONNEL_CATEGORIES)
        indirect_rate = next((float(r["indirect_applied"]) for r in year_rows if r["category"] == "indirect"), 0.0)
        mtdc_other = sum(int(r["amount_usd"]) for r in year_rows if r["category"] not in _MTDC_EXCLUDED)
        equipment_participant = sum(
            int(r["amount_usd"]) for r in year_rows if r["category"] in _INDIRECT_EXCLUDED_CATEGORIES
        )
        new_fringe = _round_half_up(new_fringe_rate * personnel)
        mtdc_base = personnel + new_fringe + mtdc_other
        new_indirect = _round_half_up(indirect_rate * mtdc_base)
        total += mtdc_base + equipment_participant + new_indirect
    return total


def _discover(vault_dir: Path, keyword: str, suffix: str) -> Path | None:
    """Find a document by name when the configured id is not present."""
    matches = sorted(p for p in vault_dir.glob(f"*{suffix}") if keyword in p.stem.lower())
    return matches[0] if matches else None


def check_budget(
    vault_dir: Path,
    budget_doc_id: str = "budget-satp-draft",
    rate_agreement_doc_id: str = "rate-agreement-fy2026",
    cap_usd: int = 1_000_000,
    track_years: int = 3,
    equipment_threshold_usd: float = 10_000,
) -> BudgetCheckResult:
    vault_dir = Path(vault_dir)
    budget_path = vault_dir / f"{budget_doc_id}.csv"
    if not budget_path.is_file():
        # The defaults are the first scenario's document names. Rather than require
        # every caller to know which scenario it is looking at, fall back to finding
        # the budget by shape -- otherwise the agent's own budget check fails outright
        # on any vault but the original one.
        found = _discover(vault_dir, "budget", ".csv")
        if found is None:
            raise LoaderError(f"budget document not found: {budget_path}")
        budget_path, budget_doc_id = found, found.stem

    doc = load(budget_path, doc_id=budget_doc_id)
    if doc.csv_rows is None:
        raise LoaderError(f"{budget_path}: not a CSV document")
    rows = doc.csv_rows

    issues: list[BudgetIssue] = []

    total_usd = sum(int(r["amount_usd"]) for r in rows)
    over_by_usd = total_usd - cap_usd
    if over_by_usd > 0:
        issues.append(
            BudgetIssue(
                code="BUDGET_OVER_CAP",
                severity="high",
                detail=f"Draft budget total ${total_usd:,} exceeds the track maximum of ${cap_usd:,} by ${over_by_usd:,}.",
                evidence=[budget_doc_id],
            )
        )

    fringe_rate_budget = next((float(r["fringe_applied"]) for r in rows if r["category"] == "fringe" and float(r["fringe_applied"]) > 0), None)

    fringe_rate_agreement: float | None = None
    total_if_agreement_fringe_usd: int | None = None
    rate_agreement_path = vault_dir / f"{rate_agreement_doc_id}.md"
    if not rate_agreement_path.is_file():
        found = _discover(vault_dir, "rate-agreement", ".md")
        if found is not None:
            rate_agreement_path, rate_agreement_doc_id = found, found.stem
    if rate_agreement_path.is_file():
        agreement_doc = load(rate_agreement_path, doc_id=rate_agreement_doc_id)
        fringe_rate_agreement = _parse_fringe_rate_from_text(agreement_doc.text)
        if fringe_rate_agreement is not None and fringe_rate_budget is not None:
            total_if_agreement_fringe_usd = _recompute_total_with_fringe_rate(rows, fringe_rate_agreement)
            if abs(fringe_rate_budget - fringe_rate_agreement) > 1e-9:
                issues.append(
                    BudgetIssue(
                        code="FRINGE_RATE_MISMATCH",
                        severity="high",
                        detail=(
                            f"Budget applies {fringe_rate_budget:.1%} fringe; the rate agreement specifies "
                            f"{fringe_rate_agreement:.1%}. Correcting it changes the total to "
                            f"${total_if_agreement_fringe_usd:,}."
                        ),
                        evidence=[budget_doc_id, rate_agreement_doc_id],
                    )
                )

    for r in rows:
        if r["category"] in _INDIRECT_EXCLUDED_CATEGORIES:
            indirect_applied = float(r.get("indirect_applied") or 0)
            if indirect_applied > 0:
                issues.append(
                    BudgetIssue(
                        code="INDIRECT_ON_EXCLUDED",
                        severity="high",
                        detail=f"Indirect costs applied to a {r['category']} line ({r['line_item']}, year {r['year']}), which must be excluded from the indirect base.",
                        evidence=[budget_doc_id],
                    )
                )

    by_year = _group_by_year(rows)
    year_totals = {year: sum(int(r["amount_usd"]) for r in year_rows) for year, year_rows in by_year.items()}
    if sum(year_totals.values()) != total_usd:
        issues.append(
            BudgetIssue(
                code="YEAR_SUM_MISMATCH",
                severity="high",
                detail="Per-year subtotals do not add up to the grand total.",
                evidence=[budget_doc_id],
            )
        )

    distinct_years = {y for y in by_year if y.isdigit()}
    if len(distinct_years) > track_years:
        issues.append(
            BudgetIssue(
                code="DURATION_OVER_LIMIT",
                severity="high",
                detail=f"Budget spans {len(distinct_years)} years, exceeding the track's {track_years}-year limit.",
                evidence=[budget_doc_id],
            )
        )

    return BudgetCheckResult(
        total_usd=total_usd,
        cap_usd=cap_usd,
        over_by_usd=over_by_usd,
        fringe_rate_budget=fringe_rate_budget,
        fringe_rate_agreement=fringe_rate_agreement,
        total_if_agreement_fringe_usd=total_if_agreement_fringe_usd,
        issues=issues,
    )
