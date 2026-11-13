"""PII agent: redaction inside real file formats, read back afterwards.

Each test plants values, redacts, and then extracts the OUTPUT the way a
recipient's tools would -- the only check that matters for a redaction tool.
PDF/DOCX tests need PyMuPDF/python-docx (both in the container image) and skip
cleanly without them; the scanned test also needs Tesseract.
"""

from __future__ import annotations

import io

import pytest

from _pii_import import DEMO, load

(documents,) = load("backend.documents")


def test_replace_across_runs():
    # "Angela " | "Marie Thornton" (bold) | ", mother"
    runs = ["Mother: Angela ", "Marie Thornton", ", holds custody"]
    hits = documents.find_intervals("".join(runs), ["Angela Marie Thornton"])
    assert documents._replace_in_runs(runs, [(a, b, "[NAME]") for a, b, _ in hits]) == \
        ["Mother: [NAME]", "", ", holds custody"]
    assert documents._replace_in_runs(["ab", "cd", "ef"], [(1, 5, "X")]) == ["aX", "", "f"]


def test_find_intervals_prefers_longest():
    text = "Marchetti-Ruiz and Marchetti"
    got = documents.find_intervals(text, ["Marchetti", "Marchetti-Ruiz"])
    assert [t for _, _, t in got] == ["Marchetti-Ruiz", "Marchetti"]


def test_docx_split_runs_headers_tables_and_metadata():
    docx = pytest.importorskip("docx")
    d = docx.Document()
    p = d.add_paragraph("Mother: Angela ")
    p.add_run("Marie Thornton").bold = True
    p.add_run(", phone (303) 555-0198.")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Student", "Tyler Bressler"
    m = d.add_table(rows=1, cols=2)
    m.cell(0, 0).merge(m.cell(0, 1)).text = "Merged: Tyler Bressler"
    d.sections[0].header.paragraphs[0].text = "Confidential - Tyler Bressler"
    d.core_properties.author = "Donna Vasquez"
    buf = io.BytesIO()
    d.save(buf)
    doc = documents.load("incident.docx", buf.getvalue())
    targets = {"Angela Marie Thornton": "[NAME]", "Tyler Bressler": "[NAME]", "(303) 555-0198": "[PHONE]"}
    out = documents.redact(doc, targets, [], label_mode=True)
    text = documents.output_text(doc, out)
    for v in targets:
        assert v not in text
    assert "Thornton" not in text and "Confidential - [NAME]" in text
    assert documents.residual(doc, out, list(targets)) == []
    back = docx.Document(io.BytesIO(out.data))
    assert back.core_properties.author == ""
    runs = back.paragraphs[0].runs
    assert runs[0].text == "Mother: [NAME]" and runs[1].bold        # formatting of later runs survives


def test_text_pdf_with_ligatures_and_wrapped_names():
    pymupdf = pytest.importorskip("pymupdf")
    pdf = (DEMO / "samples" / "background_investigation.pdf").read_bytes()
    doc = documents.load("bi.pdf", pdf)
    assert "Whitfield" in doc.text and "ﬁ" not in doc.text   # ligatures expanded on extraction
    targets = {"Robert James Whitfield": "[NAME]", "Whitfield": "[NAME]", "298-44-6173": "[SSN]",
               "robert.whitfield@example.gov": "[EMAIL]"}
    out = documents.redact(doc, targets, [], label_mode=False)
    assert out.not_found == []
    text = documents.output_text(doc, out)
    for v in targets:
        assert v not in text
    assert documents.residual(doc, out, list(targets)) == []
    meta = pymupdf.open("pdf", out.data).metadata
    assert not meta.get("author")


def test_txt_round_trip():
    doc = documents.load("n.txt", b"Call Ana Ferreira at (303) 555-0177 today.")
    out = documents.redact(doc, {"Ana Ferreira": "[NAME]", "(303) 555-0177": "[PHONE]"}, [], label_mode=True)
    assert out.data.decode() == "Call [NAME] at [PHONE] today."


def test_rejects_what_it_cannot_read():
    with pytest.raises(documents.DocumentError):
        documents.load("x.xlsx", b"PK..")
    with pytest.raises(documents.DocumentError):
        documents.load("x.txt", b"   ")


def test_scanned_pdf_ocr_and_pixel_redaction():
    pytest.importorskip("pymupdf")
    if not documents.ocr_available():
        pytest.skip("Tesseract not installed (it is in the container image)")
    doc = documents.load("scan.pdf", (DEMO / "samples" / "police_incident_scanned.pdf").read_bytes())
    assert doc.scanned_pages == [0] and "Reyes" in doc.text
    import gc
    gc.collect()      # the OCR layer used to die with its Page object: ReferenceError on every search
    assert documents.boxes_for(doc, "Marcus T. Reyes")
    targets = {"Marcus T. Reyes": "[NAME]", "Reyes": "[NAME]", "(720) 555-0193": "[PHONE]"}
    out = documents.redact(doc, targets, [{"page": 0, "x0": 0.3, "y0": 0.55, "x1": 0.7, "y1": 0.62}], False)
    text = documents.output_text(doc, out)            # re-OCR of the output image
    assert "Reyes" not in text and "555-0193" not in text
    assert "Ferreira" in text                         # untouched text is still readable


def test_redaction_does_not_move_neighbouring_text():
    """PyMuPDF 2.1 shifted every glyph after a redaction ~10pt left, sliding the
    next words under the black box. Pinned to 1.28.2; this keeps it pinned."""
    pymupdf = pytest.importorskip("pymupdf")

    def x_of(page, word):
        for b in page.get_text("rawdict")["blocks"]:
            for line in b.get("lines", []):
                cs = [c for s in line["spans"] for c in s["chars"]]
                i = "".join(c["c"] for c in cs).find(word)
                if i >= 0:
                    return cs[i]["bbox"][0]
    src = pymupdf.open()
    src.new_page().insert_text((72, 100), "Mrs. Marchetti presented with chest pain.", fontname="helv", fontsize=11)
    doc = documents.load("t.pdf", src.tobytes())
    before = x_of(doc._pdf[0], "presented")
    out = documents.redact(doc, {"Marchetti": "[NAME]"}, [], label_mode=False)
    after = x_of(pymupdf.open("pdf", out.data)[0], "presented")
    assert abs(after - before) < 0.5, f"'presented' moved from {before:.1f} to {after:.1f}"


def test_single_tokens_match_exactly_not_inside_other_words():
    pytest.importorskip("pymupdf")
    doc = documents.load("hc.pdf", (DEMO / "samples" / "healthcare_discharge.pdf").read_bytes())
    # "CA" occurs once as a token; case-insensitive substring search also hit
    # MEDICAL, Carmichael, California, myocardial, ...
    assert len(documents.boxes_for(doc, "CA")) == 1
    assert len(documents.boxes_for(doc, "Marchetti")) == 4      # standalone ones; not inside the email or URL
    out = documents.redact(doc, {"CA": "[STATE]"}, [], label_mode=False)
    text = documents.output_text(doc, out)
    assert "MEDICAL" in text and "myocardial" in text and "Carmichael" in text


def test_exactness_filter_never_drops_a_real_value():
    """The filter once rejected "203.0.113.45" because the sentence's full stop
    touched it, and the IP leaked. Every labelled value in the sample must be
    found and gone after redaction."""
    pytest.importorskip("pymupdf")
    doc = documents.load("bi.pdf", (DEMO / "samples" / "background_investigation.pdf").read_bytes())
    vals = ["203.0.113.45", "021000021", "567812349", "004417889921", "UXR-4471", "FI-2290", "22153"]
    for v in vals:
        assert documents.boxes_for(doc, v), v
    out = documents.redact(doc, {v: "[ID]" for v in vals}, [], label_mode=False)
    assert documents.residual(doc, out, vals) == []


@pytest.mark.parametrize("scenario,file", [("healthcare", "healthcare_discharge.pdf"),
                                           ("federal", "background_investigation.pdf")])
def test_every_must_redact_value_is_locatable_on_the_page(scenario, file):
    """Ground truth x geometry: whatever the detectors find, the PDF layer must
    be able to put a box on it. A filter that drops hits fails here, before it
    can fail as a leak in the eval."""
    import json
    pytest.importorskip("pymupdf")
    exp = json.loads((DEMO / "samples" / "expected" / f"{scenario}.json").read_text(encoding="utf-8"))
    doc = documents.load(file, (DEMO / "samples" / file).read_bytes())
    flat = " ".join(doc.text.split())
    missing = [v for v in exp["redact"] if " ".join(v.split()) in flat and not documents.boxes_for(doc, v)]
    assert missing == []


def test_label_mode_draws_one_readable_label_per_box():
    pymupdf = pytest.importorskip("pymupdf")
    doc = documents.load("hc.pdf", (DEMO / "samples" / "healthcare_discharge.pdf").read_bytes())
    targets = {"Josephine Adele Marchetti": "[NAME]", "Marchetti": "[NAME]", "551-32-8847": "[SSN]", "67": "[AGE]"}
    out = documents.redact(doc, targets, [], label_mode=True)
    page = pymupdf.open("pdf", out.data)[0]
    words = [w[4] for w in page.get_text("words")]
    patient_line = page.get_text("text", clip=documents.quads_for(doc, "Josephine Adele Marchetti")[0][0].rect)
    assert patient_line.count("[NAME]") == 1                 # not doubled by the surname match inside it
    assert "[SSN]" in words
    assert "[AGE" not in " ".join(words)                     # too narrow for a label: plain black, no stub
    assert documents.residual(doc, out, list(targets)) == []


def test_residual_ignores_a_short_value_inside_a_longer_number():
    doc = documents.load("n.txt", b"Age 67. NPI 1467552380.")
    out = documents.redact(doc, {"67": "[AGE]"}, [], label_mode=True)
    assert out.data.decode() == "Age [AGE]. NPI 14[AGE]552380."   # TXT replaces substrings...
    doc2 = documents.load("n.txt", b"NPI 1467552380 only.")
    out2 = documents.Output(b"NPI 1467552380 only.", "text/plain", "x.txt")
    assert documents.residual(doc2, out2, ["67"]) == []              # ...but "67" there is not a leak
