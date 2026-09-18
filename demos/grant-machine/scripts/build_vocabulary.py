"""Assemble the egress allowlist vocabulary (Phase 0).

The egress guard default-denies: a search term that does not match this vocabulary
never leaves the device. So the vocabulary is a security artifact, and every entry
needs a public, citable origin -- it must be language that appears in a funding
announcement, never language specific to an institution, person or project.

Two sources:
  1. data/vocabulary/field_terms.txt  -- committed, hand-authored generic field names
  2. the grants.gov search2 facets    -- the authoritative federal funding taxonomy
     (agencies, funding categories, eligibilities, funding instruments), fetched live

Writes data/vocabulary/taxonomy.json and records provenance in DATA_SOURCES.md.

Usage:
    python scripts/build_vocabulary.py            # fetch + write
    python scripts/build_vocabulary.py --offline  # rebuild from the committed file only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO_ROOT = Path(__file__).resolve().parents[1]
VOCAB_DIR = REPO_ROOT / "data" / "vocabulary"
FIELD_TERMS_PATH = VOCAB_DIR / "field_terms.txt"
TAXONOMY_PATH = VOCAB_DIR / "taxonomy.json"

SEARCH2_URL = "https://api.grants.gov/v1/api/search2"
FACET_KEYS = ("fundingCategories", "agencies", "eligibilities", "fundingInstruments")


def read_field_terms(path: Path = FIELD_TERMS_PATH) -> list[str]:
    terms = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        terms.append(line.lower())
    return sorted(set(terms))


def _walk_facet(entries: list[dict[str, Any]], out: set[str]) -> None:
    """Collect labels and codes, descending into subAgencyOptions."""
    for entry in entries:
        label = (entry.get("label") or "").strip()
        value = (entry.get("value") or "").strip()
        if label:
            out.add(label.lower())
        if value:
            out.add(value.lower())
        subs = entry.get("subAgencyOptions")
        if subs:
            _walk_facet(subs, out)


def fetch_taxonomy() -> dict[str, list[str]]:
    """Pull the facet taxonomy off a minimal search2 call.

    Imported lazily and called only by this build script -- the running app never
    reaches the network except through app/egress.py.
    """
    import httpx

    body = {"rows": 1, "oppStatuses": "posted|forecasted|closed"}
    resp = httpx.post(SEARCH2_URL, json=body, timeout=60.0)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("errorcode") not in (0, None):
        raise RuntimeError(f"search2 returned errorcode={payload.get('errorcode')}: {payload.get('msg')}")
    data = payload.get("data") or {}

    taxonomy: dict[str, list[str]] = {}
    for key in FACET_KEYS:
        collected: set[str] = set()
        _walk_facet(data.get(key) or [], collected)
        taxonomy[key] = sorted(collected)
    return taxonomy


def build(offline: bool) -> dict[str, Any]:
    field_terms = read_field_terms()

    if offline:
        existing = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8")) if TAXONOMY_PATH.is_file() else {}
        taxonomy = existing.get("taxonomy", {})
        fetched_at = existing.get("fetched_at")
        source = existing.get("source")
    else:
        taxonomy = fetch_taxonomy()
        fetched_at = datetime.now(timezone.utc).isoformat()
        source = SEARCH2_URL

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "fetched_at": fetched_at,
        "field_terms_sha256": hashlib.sha256(FIELD_TERMS_PATH.read_bytes()).hexdigest(),
        "field_terms": field_terms,
        "taxonomy": taxonomy,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="rebuild from committed files, no network")
    args = parser.parse_args()

    try:
        doc = build(args.offline)
    except Exception as exc:  # noqa: BLE001 -- a build script should report, not traceback
        print(f"ERROR: vocabulary build failed: {exc}", file=sys.stderr)
        return 1

    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    TAXONOMY_PATH.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    counts = {k: len(v) for k, v in doc["taxonomy"].items()}
    total = len(doc["field_terms"]) + sum(counts.values())
    print(f"Wrote {TAXONOMY_PATH.relative_to(REPO_ROOT)}")
    print(f"  field terms : {len(doc['field_terms'])}")
    for key, n in counts.items():
        print(f"  {key:<20}: {n}")
    print(f"  total entries: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
