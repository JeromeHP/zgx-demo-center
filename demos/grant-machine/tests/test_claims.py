"""Cross-checking a submission's figures against the institution's records."""

from __future__ import annotations

import json

from app.checks.claims import check_claims, extract_numeric_claims


class _Hit:
    def __init__(self, doc_id, snippet):
        self.doc_id, self.snippet = doc_id, snippet


class _Index:
    def __init__(self, snippet=""):
        self.snippet = snippet

    def search(self, query, k=3):
        return [_Hit("prior-outcomes-data", self.snippet)] if self.snippet else []


class _LLM:
    def __init__(self, verdict="contradicted", detail="records show 84, not 120"):
        self.payload = json.dumps({"verdict": verdict, "detail": detail})
        self.calls = 0

    def chat(self, profile, messages, **kwargs):
        self.calls += 1

        class R:
            pass

        r = R()
        r.content = self.payload
        return r


def test_only_sentences_carrying_numbers_are_checked():
    claims = extract_numeric_claims(
        "We graduated 120 completers. The programme is excellent and transformative. "
        "Placement reached 95% within six months."
    )
    assert [n for _, n in claims] == [["120"], ["95"]]
    assert all(any(ch.isdigit() for ch in c) for c, _ in claims)


def test_a_figure_contradicted_by_the_records_is_reported():
    """The case this exists for: the submission says 120, the records say 84."""
    index = _Index("Completers: 84 against a target of 120.")
    out = check_claims("The project graduated 120 completers against a target of 120.", index, _LLM())
    assert len(out) == 1
    assert out[0].verdict == "contradicted"
    assert out[0].evidence == ["prior-outcomes-data"]


def test_matching_figures_are_still_judged_against_the_evidence():
    """There is no "the numbers appear, so it is supported" shortcut, and there must
    not be: for "120 completers against a target of 120", a record reading
    "Completers: 84 against a target of 120" contains 120 — as the target."""
    llm = _LLM(verdict="supported", detail="enrollment matches")
    index = _Index("Enrollment is 4,180 students across all programmes.")
    out = check_claims("Total enrollment is 4,180 students.", index, llm)
    assert out[0].verdict == "supported"
    assert llm.calls == 1, "the evidence must actually be judged, not pattern-matched"


def test_a_claim_with_no_supporting_document_is_unverifiable_not_false():
    out = check_claims("We placed 95% of completers.", _Index(""), _LLM())
    assert out[0].verdict == "unverifiable"
    assert "no supporting document" in out[0].detail


def test_a_judging_failure_degrades_to_unverifiable():
    class Broken:
        def chat(self, *a, **k):
            raise RuntimeError("model down")

    out = check_claims("We served 400 students.", _Index("Served 250 students."), Broken())
    assert out[0].verdict == "unverifiable"


def test_an_unexpected_verdict_string_is_not_trusted():
    out = check_claims("We served 400 students.", _Index("Served 250 students."), _LLM(verdict="definitely true"))
    assert out[0].verdict == "unverifiable"
