"""Phase 4.5: validate the synthetic vault. Exits non-zero on any failure.

Usage: uv run python scripts/validate_vault.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `from app...` when run as a script

from app.checks.budget import check_budget  # noqa: E402
from app.ingest.loaders import LoaderError, load  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
VAULT_DIR = REPO_ROOT / "data" / "vault"
MANIFEST_PATH = VAULT_DIR / "manifest.json"
PLANTED_ISSUES_PATH = VAULT_DIR / "_planted_issues.json"
SEED_PATH = REPO_ROOT / "data" / "seeds" / "harrow_creek.yaml"
DENYLIST_PATH = REPO_ROOT / "data" / "seeds" / "denylist.txt"

REQUIRED_FRONT_MATTER_KEYS = {"doc_id", "title", "doc_type", "date", "synthetic", "generator", "seed_sha256"}
_VAULT_EXTENSIONS = (".md", ".html", ".htm", ".pdf", ".csv")
_NON_INDEXED_FILES = {"manifest.json", "_planted_issues.json"}


class ValidationErrors(list[str]):
    def add(self, message: str) -> None:
        self.append(message)


def _vault_content_files() -> list[Path]:
    return sorted(p for p in VAULT_DIR.iterdir() if p.suffix.lower() in _VAULT_EXTENSIONS)


def check_manifest_consistency(errors: ValidationErrors) -> None:
    if not MANIFEST_PATH.is_file():
        errors.add(f"missing {MANIFEST_PATH}")
        return
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_ids = {d["doc_id"] for d in manifest.get("documents", [])}
    file_ids = {p.stem for p in _vault_content_files()}

    for doc_id in sorted(manifest_ids - file_ids):
        errors.add(f"manifest lists {doc_id!r} but no vault file exists for it")
    for doc_id in sorted(file_ids - manifest_ids):
        errors.add(f"vault file {doc_id!r} exists but is not listed in manifest.json")


def check_front_matter(errors: ValidationErrors) -> None:
    for path in _vault_content_files():
        try:
            doc = load(path, doc_id=path.stem)
        except LoaderError as exc:
            errors.add(f"{path.name}: failed to load: {exc}")
            continue
        missing = REQUIRED_FRONT_MATTER_KEYS - set(doc.front_matter)
        if missing:
            errors.add(f"{path.name}: front matter missing keys: {sorted(missing)}")
        elif doc.front_matter.get("doc_id") != path.stem:
            errors.add(f"{path.name}: front matter doc_id {doc.front_matter.get('doc_id')!r} != filename {path.stem!r}")


def _doc_text(doc_id: str) -> str:
    for ext in _VAULT_EXTENSIONS:
        candidate = VAULT_DIR / f"{doc_id}{ext}"
        if candidate.is_file():
            doc = load(candidate, doc_id=doc_id)
            return doc.text
    return ""


def _doc_front_matter(doc_id: str) -> dict[str, Any]:
    for ext in _VAULT_EXTENSIONS:
        candidate = VAULT_DIR / f"{doc_id}{ext}"
        if candidate.is_file():
            return load(candidate, doc_id=doc_id).front_matter
    return {}


def check_key_facts(errors: ValidationErrors, seed: dict[str, Any]) -> None:
    prior = seed["prior_award"]
    new_project = seed["new_project"]
    rates = seed["rates"]

    def must_contain(doc_id: str, needles: list[str], label: str) -> None:
        text = _doc_text(doc_id)
        if not text:
            errors.add(f"{label}: {doc_id} not found or empty, cannot verify")
            return
        for needle in needles:
            if needle not in text:
                errors.add(f"{label}: {doc_id} does not contain expected fact {needle!r}")

    must_contain(
        "prior-annual-report-2025",
        [str(prior["outcomes"]["completers_actual"]), str(prior["outcomes"]["completers_target"])],
        "completers actual/target",
    )
    must_contain(
        "prior-evaluation-report-2025",
        [str(prior["outcomes"]["completers_actual"]), str(prior["outcomes"]["completers_target"])],
        "completers actual/target (evaluation report)",
    )
    must_contain("rate-agreement-fy2026", [f"{rates['fringe_rate_agreement_pct']}"], "agreement fringe rate")
    must_contain("rate-agreement-fy2026", [f"{rates['indirect_rate_pct']}"], "agreement indirect rate")
    must_contain("budget-justification-draft", [f"{new_project['fringe_rate_budget_pct']}"], "budget justification fringe rate")

    fm = _doc_front_matter("letter-northgate-2021")
    northgate = next(e for e in seed["employers"] if e["letter_doc"] == "letter-northgate-2021")
    if fm.get("date") != northgate["letter_date"]:
        errors.add(f"letter-northgate-2021: front matter date {fm.get('date')!r} != seed {northgate['letter_date']!r}")
    text = _doc_text("letter-northgate-2021")
    if re.search(r"\bSATP\b|Smart Automation Technician Pathway", text, re.IGNORECASE):
        errors.add("letter-northgate-2021: must not reference the new SATP project (planted stale-letter issue)")

    for emp in seed["employers"]:
        if emp["letter_doc"] == "letter-northgate-2021":
            continue
        fm = _doc_front_matter(emp["letter_doc"])
        if fm.get("date") != emp["letter_date"]:
            errors.add(f"{emp['letter_doc']}: front matter date {fm.get('date')!r} != seed {emp['letter_date']!r}")


def check_budget_arithmetic(errors: ValidationErrors, seed: dict[str, Any]) -> None:
    if not (VAULT_DIR / "budget-satp-draft.csv").is_file():
        errors.add("budget-satp-draft.csv not found")
        return
    result = check_budget(VAULT_DIR, cap_usd=1_000_000, track_years=seed["new_project"]["years"])
    if result.total_usd != seed["new_project"]["budget_total_usd"]:
        errors.add(f"budget grand total {result.total_usd} != seed budget_total_usd {seed['new_project']['budget_total_usd']}")
    if "YEAR_SUM_MISMATCH" in {i.code for i in result.issues}:
        errors.add("budget CSV year sums do not add up to the grand total")


def check_planted_issues(errors: ValidationErrors) -> None:
    if not PLANTED_ISSUES_PATH.is_file():
        errors.add(f"missing {PLANTED_ISSUES_PATH}")
        return
    planted = json.loads(PLANTED_ISSUES_PATH.read_text(encoding="utf-8"))
    for issue in planted:
        for doc_id in issue["evidence"]:
            if not any((VAULT_DIR / f"{doc_id}{ext}").is_file() for ext in _VAULT_EXTENSIONS):
                errors.add(f"planted issue {issue['id']}: evidence doc {doc_id!r} does not exist in the vault")

    deterministic_codes = {i["code"] for i in planted if i["detection"] == "deterministic"}
    result = check_budget(VAULT_DIR, cap_usd=1_000_000, track_years=3)
    actual_codes = {i.code for i in result.issues}
    missing = deterministic_codes - actual_codes
    if missing:
        errors.add(f"deterministic planted issues not detected by check_budget: {sorted(missing)}")


def check_denylist(errors: ValidationErrors) -> None:
    if not DENYLIST_PATH.is_file():
        errors.add(f"missing {DENYLIST_PATH}")
        return
    terms = [
        line.strip()
        for line in DENYLIST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for path in _vault_content_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for term in terms:
            if re.search(r"\b" + re.escape(term) + r"\b", text, re.IGNORECASE):
                errors.add(f"{path.name}: contains denylisted string {term!r}")


def main() -> int:
    seed = yaml.safe_load(SEED_PATH.read_text(encoding="utf-8"))
    errors = ValidationErrors()

    check_manifest_consistency(errors)
    check_front_matter(errors)
    check_key_facts(errors, seed)
    check_budget_arithmetic(errors, seed)
    check_planted_issues(errors)
    check_denylist(errors)

    if errors:
        print(f"VALIDATION FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("Vault validation OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
