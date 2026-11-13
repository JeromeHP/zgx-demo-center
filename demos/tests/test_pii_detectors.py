"""PII agent: rules, span routing, propagation and policies -- the parts that
decide what gets redacted without any model in the loop.

The invariant these protect: a detector hit is redacted unless a POLICY says
otherwise, and nothing a model says can quietly turn a redaction into a keep.
"""

from __future__ import annotations


import pytest

from _pii_import import load

categories, ner, patterns, policies, spans = load(
    "backend.categories", "backend.detectors.ner", "backend.detectors.patterns", "backend.policies", "backend.spans")
POLICIES = policies.POLICIES
KEEP, REDACT, REVIEW = spans.KEEP, spans.REDACT, spans.REVIEW
Span, SpanSet, apply_propagation, name_parts, route = (
    spans.Span, spans.SpanSet, spans.apply_propagation, spans.name_parts, spans.route)


# -- checksums ----------------------------------------------------------------

def test_checksums():
    assert patterns.luhn_ok("4111111111111111") and not patterns.luhn_ok("4111111111111112")
    assert patterns.npi_ok("1234567893") and not patterns.npi_ok("1234567890")
    assert patterns.aba_ok("021000021") and not patterns.aba_ok("021000022")
    assert patterns.iban_ok("DE89 3704 0044 0532 0130 00") and not patterns.iban_ok("DE89 3704 0044 0532 0130 01")
    assert patterns.ssn_ok("551", "32", "8847")
    for bad in (("000", "12", "3456"), ("666", "12", "3456"), ("912", "12", "3456"), ("123", "00", "4567"),
                ("123", "45", "0000")):
        assert not patterns.ssn_ok(*bad)


def _found(text):
    return {(s.category, s.text) for s in patterns.detect(text)}


def test_rules_find_the_structured_identifiers():
    t = ("SSN: 551-32-8847. Card 4111 1111 1111 1111. NPI: 1234567893. routing 021000021. "
         "Call (916) 555-0142 or +49 30 5557 8812, mail j.doe@example.com, from 203.0.113.45. "
         "DOB: 05/18/1957; admitted 14 October 2024. MRN: MRN-2024-882714. Badge #4471. "
         "VIN 4S4BTANC5M3152077. Carmichael, CA 95608. Aged 92.")
    f = _found(t)
    for want in [("SSN", "551-32-8847"), ("CREDIT_CARD", "4111 1111 1111 1111"), ("NPI", "1234567893"),
                 ("ROUTING", "021000021"), ("PHONE", "(916) 555-0142"), ("PHONE", "+49 30 5557 8812"),
                 ("EMAIL", "j.doe@example.com"), ("IP", "203.0.113.45"), ("DOB", "05/18/1957"),
                 ("DATE", "14 October 2024"), ("MRN", "MRN-2024-882714"), ("BADGE", "4471"),
                 ("ZIP", "95608"), ("AGE", "92")]:
        assert want in f, want


def test_rules_do_not_overreach():
    f = _found("DL CO 09-123-4567. License Plate BXR-2219. Report 2024 summary. Age 67. Policy holder.")
    cats = {c for c, _ in f}
    assert "SSN" not in cats                       # 2-3-4 digits is not an SSN
    assert ("LICENSE", "BXR-2219") not in f        # a plate is not a professional licence
    assert ("VEHICLE_ID", "BXR-2219") in f
    assert "CASE_NUMBER" not in cats               # bare "Report 2024" is not a case number
    assert "AGE" not in cats                       # only ages over 89 are identifiers
    assert ("CREDIT_CARD", "4111 1111 1111 1112") not in _found("Card 4111 1111 1111 1112")


def test_labels_survive_line_wraps():
    assert ("HEALTH_PLAN", "BSC-4471882-A") in _found("Member\nID: BSC-4471882-A")


# -- routing and merging -------------------------------------------------------

def test_route_is_fail_closed():
    hipaa = POLICIES["hipaa"]
    assert route(Span(0, 4, "Jane", "PERSON", "ner", 0.9), hipaa) == REDACT
    assert route(Span(0, 4, "Jane", "PERSON", "ner", 0.45), hipaa) == REVIEW     # unsure detector -> human
    assert route(Span(0, 2, "CA", "STATE", "ner", 0.99), hipaa) == KEEP          # the policy's call
    assert route(Span(-1, -1, "signature", "SIGNATURE", "vision"), hipaa) == REVIEW
    assert route(Span(0, 4, "Jane", "PERSON", "ner", 0.9), None) == REDACT       # no policy yet: redact


def test_merge_takes_union_and_never_weakens():
    text = "Patient Josephine Adele Marchetti was seen."
    ss = SpanSet(text)
    a, _ = ss.add(Span(8, 17, "Josephine", "PERSON", "ner", 0.45), POLICIES["hipaa"])
    assert a.status == REVIEW
    b, created = ss.add(Span(8, 33, "Josephine Adele Marchetti", "PERSON", "llm", 0.85), POLICIES["hipaa"])
    assert not created and len(ss) == 1
    assert b.text == "Josephine Adele Marchetti" and b.status == REDACT       # second source lifts it
    assert set(b.source_names) == {"ner", "llm"}


def test_human_keep_survives_a_new_detection():
    ss = SpanSet("Dr. Rajesh Krishnamurthy attended.")
    sp, _ = ss.add(Span(4, 24, "Rajesh Krishnamurthy", "PERSON", "ner", 0.9), POLICIES["hipaa"])
    ss.set_status(sp.id, KEEP, "human")
    again, _ = ss.add(Span(4, 24, "Rajesh Krishnamurthy", "PERSON", "verify", 0.8), POLICIES["hipaa"])
    assert again.status == KEEP


def test_propagation_finds_bare_surnames_and_holds_ambiguous_given_names():
    assert name_parts("Dr. Rajesh Krishnamurthy, MD") == (["Rajesh"], "Krishnamurthy")
    text = ("Josephine Adele Marchetti and Grace Whitfield came in. Mrs. Marchetti was discharged; "
            "MARCHETTI, J. on the wristband. Grace said Whitfield's car was outside. Josephine signed.")
    ss = SpanSet(text)
    pol = POLICIES["general"]
    ss.add(Span(0, 25, "Josephine Adele Marchetti", "PERSON", "ner", 0.95), pol)
    i = text.index("Grace Whitfield")
    ss.add(Span(i, i + 15, "Grace Whitfield", "PERSON", "ner", 0.95), pol)
    added = apply_propagation(ss, pol)
    got = {(s.text, s.status) for s in added}
    assert ("Marchetti", REDACT) in got and ("MARCHETTI", REDACT) in got
    assert ("Whitfield", REDACT) in got and ("Josephine", REDACT) in got
    assert ("Grace", REVIEW) in got                  # "grace" is also a word: a human confirms


# -- policies ------------------------------------------------------------------

def test_every_policy_has_an_answer_for_every_category():
    assert set(POLICIES) == {"hipaa", "ferpa", "cjis", "gdpr", "general"}
    for p in POLICIES.values():
        for c in categories.CATEGORIES:
            assert p.action(c) in (REDACT, REVIEW, KEEP)
            assert p.rule(c).startswith(p.citation)
        assert p.default[0] == REDACT, f"{p.id}: unlisted categories must fail closed"


def test_policy_decisions_that_the_demo_story_relies_on():
    assert POLICIES["hipaa"].action("DATE") == REDACT         # every date tied to the stay
    assert POLICIES["hipaa"].action("STATE") == KEEP
    assert POLICIES["hipaa"].action("SPECIAL") == KEEP        # diagnoses are not identifiers
    assert POLICIES["gdpr"].action("SPECIAL") == REDACT       # Art. 9
    assert POLICIES["cjis"].action("BADGE") == REVIEW
    assert POLICIES["ferpa"].action("STUDENT_ID") == REDACT


# -- NER wrapper (no weights needed) ---------------------------------------------

def test_chunks_cover_the_text_with_overlap():
    text = ("word " * 900).strip()
    cs = ner.chunks(text, size=1500, overlap=200)
    assert cs[0][0] == 0 and len(cs) > 2
    for (o1, c1), (o2, _) in zip(cs, cs[1:]):
        assert o2 < o1 + len(c1)                               # overlap, no gap
    last_o, last_c = cs[-1]
    assert last_o + len(last_c) == len(text)
    assert all(text[o:o + len(c)] == c for o, c in cs)


class _FakeGliner:
    def __init__(self):
        self.calls = []

    def extract_entities(self, text, labels, threshold, include_confidence, include_spans):
        self.calls.append(labels)
        out = {"person": [], "email": [], "first_name": []}
        i = text.find("Ana Ferreira")
        if i >= 0:
            out["person"].append({"text": "Ana Ferreira", "confidence": 0.93, "start": i, "end": i + 12})
        j = text.find("Ana ")
        out["first_name"].append({"text": "Ana", "confidence": 0.5, "start": j, "end": j + 3})   # below 0.55
        return {"entities": out}


def test_ner_wrapper_maps_labels_and_enforces_minimum_set():
    fake = _FakeGliner()
    det = ner.NerDetector(model=fake)
    spans = det.detect("Witness: Ana Ferreira, (303) 555-0177.", ["first_name"])
    assert [(s.category, s.text) for s in spans] == [("PERSON", "Ana Ferreira")]
    assert set(ner.MINIMUM_LABELS) <= set(fake.calls[0]) and "first_name" in fake.calls[0]


def test_verification_survives_more_redaction_but_not_less():
    hidden_ranges, still_covers = spans.hidden_ranges, spans.still_covers
    text = "Ana Ferreira and Marcus Reyes met Dr. Dana Whitlock."
    ss = SpanSet(text)
    pol = POLICIES["cjis"]
    a, _ = ss.add(Span(0, 12, "Ana Ferreira", "PERSON", "ner", 0.95), pol)
    then = hidden_ranges(ss)
    ss.add(Span(17, 29, "Marcus Reyes", "PERSON", "ner", 0.95), pol)       # more hidden: still verified
    assert still_covers(hidden_ranges(ss), then)
    ss.set_status(a.id, KEEP, "human")                                    # un-hidden: stale
    assert not still_covers(hidden_ranges(ss), then)


def test_special_category_floor_and_policy_decides():
    text = ("Tyler has an IEP for a speech-language impairment. She disclosed her multiple sclerosis "
            "diagnosis and her membership in the ver.di trade union, and her Lutheran faith.")
    got = {s.text for s in patterns.detect(text) if s.category == "SPECIAL"}
    assert {"IEP", "speech-language impairment", "multiple sclerosis", "trade union", "Lutheran"} <= got
    assert not any(t.startswith("her ") for t in got)
    hit = Span(0, 3, "IEP", "SPECIAL", "rules", 0.85)
    assert route(hit, POLICIES["ferpa"]) == REDACT and route(hit, POLICIES["gdpr"]) == REDACT
    assert route(hit, POLICIES["hipaa"]) == KEEP                    # clinical content stays under HIPAA


def test_vision_padding_never_covers_neighbouring_text():
    from _pii_import import load
    (tools,) = load("backend.agent.tools")
    mark = (0.30, 0.60, 0.50, 0.64)                       # the signature itself
    padded = (0.285, 0.585, 0.515, 0.655)
    words = [(0.10, 0.575, 0.40, 0.592),                  # line above: "...from the rear seat."
             (0.10, 0.61, 0.28, 0.63),                    # label left of it: "Reporting officer signature:"
             (0.35, 0.61, 0.45, 0.63)]                    # handwriting OCR'd inside the mark
    x0, y0, x1, y1 = tools.trim_to_text(mark, padded, words)
    assert y0 >= 0.592 and x0 >= 0.28                     # pulled off both neighbours
    assert x0 <= 0.30 and y0 <= 0.60 and x1 >= 0.50 and y1 >= 0.64   # still covers the mark
