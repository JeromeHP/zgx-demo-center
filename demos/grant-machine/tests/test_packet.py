"""The packet is the hand-off artifact, so it has to be a real document.

Regression guard for the bug these tests were written against: the packet was served
as text/markdown and rendered in the browser as unstyled plain text.
"""

from __future__ import annotations

from app.agent.state import ComplianceEntry, CitationCheckRecord, DraftVersion, Issue, ReviewResult, RunState
from app.packet import _escape, _inline, render_packet_pdf


def _populated_state() -> RunState:
    state = RunState(run_id="abc123def456", mode="story", scope="quick", status="completed")
    state.steps = 23
    state.summary = "Budget exceeds the Track 2 cap by $38,450. **Fringe rate error** must be fixed."
    state.requirements = [{"id": "R-009", "text": "Include current letters of collaboration."}]
    state.compliance["R-009"] = ComplianceEntry("R-009", "missing", ["letter-northgate-2021"], "2021 letter is stale")
    state.compliance["R-025"] = ComplianceEntry("R-025", "partial", [], "needs diversity data")
    state.issues = [
        Issue(id="i1", source="check", severity="high", title="Budget over cap",
              detail="Total $1,038,450 exceeds the $1,000,000 cap.", code="BUDGET_OVER_CAP",
              recommended_action="Reduce equipment."),
        Issue(id="i2", source="agent", severity="medium", title="Stale letter", detail="Northgate letter is from 2021."),
    ]
    state.drafts["results_prior_support"] = [
        DraftVersion(version=1, text="## Outcomes\n\n- 84 of 120 completers [[prior-outcomes-data]]\n\n*Documented* causes.",
                     citations=["prior-outcomes-data"], word_count=120)
    ]
    state.reviews["results_prior_support"] = [
        ReviewResult(version=1, mean_score=3.4, passed=False, must_fix=["Add diversity data"])
    ]
    state.citation_checks["results_prior_support"] = [CitationCheckRecord(version=1, passed=True)]
    return state


def test_packet_is_a_real_pdf():
    pdf = render_packet_pdf(_populated_state(), institution="Harrow Creek Community College",
                            solicitation="NSF 24-584", device_label="HP ZGX Nano", model="qwen3.6:35b")
    assert pdf.startswith(b"%PDF-"), "output must be a PDF, not markdown or HTML"
    assert pdf.rstrip().endswith(b"%%EOF")
    assert len(pdf) > 3000


def test_packet_renders_without_a_completed_run():
    """An empty or cancelled run must still produce a document, not a traceback."""
    pdf = render_packet_pdf(RunState(run_id="empty"))
    assert pdf.startswith(b"%PDF-")


def test_draft_provenance_is_carried_in_the_document_metadata():
    pdf = render_packet_pdf(_populated_state(), solicitation="NSF 24-584")
    assert b"DRAFT" in pdf


def test_model_text_is_escaped_before_markdown_is_applied():
    """ReportLab's Paragraph parses mini-HTML, so unescaped model output could break
    the document or inject markup. Escape first, transform second."""
    assert _escape("<b>x</b> & y") == "&lt;b&gt;x&lt;/b&gt; &amp; y"
    out = _inline("<script>alert(1)</script> **bold**")
    assert "&lt;script&gt;" in out
    assert "<b>bold</b>" in out


def test_a_draft_full_of_hostile_markup_still_renders():
    state = RunState(run_id="hostile")
    state.drafts["s"] = [DraftVersion(version=1, text="<para>&<unclosed **x** `c` [[doc#c001]]")]
    pdf = render_packet_pdf(state)
    assert pdf.startswith(b"%PDF-")


def test_citations_survive_into_the_document():
    out = _inline("A claim [[prior-outcomes-data#c003]].")
    assert "prior-outcomes-data#c003" in out


def test_a_run_persisted_to_disk_can_be_rehydrated_for_its_packet():
    """Runs live in memory, so without this a restart made every past run's packet a
    404 while its state.json sat on disk."""
    original = _populated_state()
    restored = RunState.from_dict(original.to_dict())

    assert restored.run_id == original.run_id
    assert restored.status == original.status
    assert restored.summary == original.summary
    assert set(restored.compliance) == set(original.compliance)
    assert restored.compliance["R-009"].status == "missing"
    assert restored.drafts["results_prior_support"][0].text == original.drafts["results_prior_support"][0].text
    assert restored.latest_review("results_prior_support").mean_score == 3.4
    assert restored.latest_citation_check("results_prior_support").passed is True
    assert [i.title for i in restored.issues] == [i.title for i in original.issues]

    assert render_packet_pdf(restored).startswith(b"%PDF-")


def test_from_dict_tolerates_an_older_state_file():
    """Unknown/missing keys must not make an old run unreadable."""
    state = RunState.from_dict({"run_id": "old", "mode": "story", "unexpected_key": 1})
    assert state.run_id == "old" and state.steps == 0
    assert render_packet_pdf(state).startswith(b"%PDF-")
