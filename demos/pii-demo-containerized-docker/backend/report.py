"""
Audit report: what was removed, why, by whom, under which rule.

The report must not itself be a leak, so values are MASKED ("J******* M*******",
"***-**-**47"), never stored whole. A hash was considered and rejected: SSNs,
phone numbers and dates are low-entropy, and an unsalted SHA-256 of a 9-digit
SSN is reversed in seconds. Instead each row carries the value's position
(page and character offset in the extracted text of the ORIGINAL), which lets
an auditor who holds the original check any line exactly, and tells anyone
else nothing.
"""

from __future__ import annotations

import csv
import io
import re
import time

from backend.categories import label
from backend.spans import KEEP, REDACT, REVIEW


def mask(value: str) -> str:
    out, keep_tail = [], sum(c.isdigit() for c in value) >= 6
    digits_left = sum(c.isdigit() for c in value)
    first_in_word = True
    for c in value:
        if c.isdigit():
            digits_left -= 1
            out.append(c if keep_tail and digits_left < 2 else "*")
            first_in_word = False
        elif c.isalpha():
            out.append(c if first_in_word else "*")
            first_in_word = False
        else:
            out.append(c)
            first_in_word = True
    return "".join(out)


def _scrubber(state):
    """Free text written by the agent or a reviewer ("Josephine Marchetti is
    the patient") would carry the very values the report masks. Every finding's
    text is masked wherever it appears in prose fields."""
    texts = sorted({s.text for s in state.spans if not s.visual and s.status != KEEP and len(s.text) >= 3},
                   key=len, reverse=True)
    rx = re.compile("|".join(r"(?<!\w)" + re.escape(t) + r"(?!\w)" for t in texts)) if texts else None

    def scrub(value: str) -> str:
        return rx.sub(lambda m: mask(m.group(0)), value) if rx and value else value
    return scrub


def build(state, model_info: dict, detector: dict) -> dict:
    doc = state.doc
    scrub = _scrubber(state)
    rows = []
    for s in state.spans:
        rows.append({
            "id": s.id, "category": s.category, "category_label": label(s.category),
            "value_masked": mask(s.text) if not s.visual else s.text,
            "page": (s.page + 1) if s.visual and s.page is not None else
                    ((doc.page_of(s.start) or 0) + 1 if doc.pages else 1),
            "offset": s.start if not s.visual else None, "length": (s.end - s.start) if not s.visual else None,
            "status": s.status, "decided_by": s.decided_by, "detectors": ", ".join(s.source_names),
            "confidence": round(s.confidence, 2), "rule": s.rule, "agent_reason": scrub(s.reason),
            "agent_recommendation": s.recommendation, "reviewer_note": scrub(s.note),
        })
    tokens = None
    if state.tokens_before and state.tokens_after:
        tokens = {k: (state.tokens_after.get(k) or 0) - (state.tokens_before.get(k) or 0)
                  for k in ("prompt_tokens", "completion_tokens", "total_tokens", "requests")}
    by_cat: dict[str, int] = {}
    for r in rows:
        if r["status"] == REDACT:
            by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    return {
        "report_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": state.id,
        "document": {"filename": doc.filename, "kind": doc.kind, "sha256": doc.sha256,
                     "pages": len(doc.pages) or 1, "scanned_pages": [p + 1 for p in doc.scanned_pages],
                     "characters": len(doc.text)},
        "output": {"filename": state.output.filename if state.output else None,
                   "metadata_scrubbed": bool(state.output and state.output.metadata_scrubbed),
                   "residual_after_redaction": len(state.residual)},
        "policy": {"id": state.policy.id, "name": state.policy.name, "citation": state.policy.citation,
                   "chosen_by": state.plan.get("chosen_by")} if state.policy else None,
        "plan": {k: scrub(state.plan.get(k) or "") for k in ("doc_type", "rationale")},
        "models": {"agent": model_info, "detector": detector, "ocr": "Tesseract via PyMuPDF" if doc.scanned_pages else None},
        "run": {"started": state.started, "finished": state.finished,
                "wall_s": round(state.finished - state.started, 1) if state.finished and state.started else None,
                "tokens": tokens, "fallback": state.fallback or None, "review_mode": state.review_mode,
                "review_rounds": state.review_rounds, "reviewer_agreement": state.agreement},
        "counts": {"redacted": sum(r["status"] == REDACT for r in rows),
                   "kept": sum(r["status"] == KEEP for r in rows),
                   "unresolved": sum(r["status"] == REVIEW for r in rows),
                   "by_category": by_cat,
                   "human_decisions": sum(r["decided_by"] == "human" for r in rows)},
        "summary": scrub(state.summary),
        "note": "Values are masked. 'offset' and 'length' refer to the text extracted from the original document.",
        "items": rows,
    }


CSV_FIELDS = ["id", "page", "offset", "length", "category", "category_label", "value_masked", "status",
              "decided_by", "detectors", "confidence", "rule", "agent_recommendation", "agent_reason",
              "reviewer_note"]


def to_csv(report: dict) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, extrasaction="ignore")
    w.writeheader()
    for r in report["items"]:
        w.writerow(r)
    return buf.getvalue()
