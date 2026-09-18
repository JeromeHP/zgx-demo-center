from __future__ import annotations

from pathlib import Path

from app.checks.citations import verify_citations


def _write_doc(vault_dir: Path, doc_id: str, text: str) -> None:
    (vault_dir / f"{doc_id}.md").write_text(text, encoding="utf-8")


def test_supported_citation_passes(tmp_path):
    _write_doc(
        tmp_path,
        "prior-annual-report-2025",
        "# Report\n\nThe project produced 84 completers against a target of 120.\n",
    )
    draft = "The prior project produced 84 completers against a target of 120. [[prior-annual-report-2025]]"
    result = verify_citations(draft, tmp_path)
    assert result.passed
    assert result.missing_docs == []
    assert result.unsupported_claims == []


def test_unsupported_number_flagged(tmp_path):
    _write_doc(tmp_path, "prior-annual-report-2025", "# Report\n\nThe project produced 84 completers.\n")
    draft = "The prior project produced 200 completers. [[prior-annual-report-2025]]"
    result = verify_citations(draft, tmp_path)
    assert not result.passed
    assert len(result.unsupported_claims) == 1
    assert result.unsupported_claims[0].number == "200"


def test_missing_doc_flagged(tmp_path):
    draft = "The project produced 84 completers. [[does-not-exist]]"
    result = verify_citations(draft, tmp_path)
    assert not result.passed
    assert "does-not-exist" in result.missing_docs


def test_uncited_number_is_a_warning_not_a_failure(tmp_path):
    draft = "The project produced 84 completers with no citation attached."
    result = verify_citations(draft, tmp_path)
    assert result.passed
    assert len(result.uncited_numbers) == 1
    assert result.uncited_numbers[0].number == "84"


def test_currency_and_percentage_normalization(tmp_path):
    _write_doc(tmp_path, "budget-satp-draft", "# Budget\n\nTotal budget is $1,038,450 with fringe at 28.0%.\n")
    draft = "The draft budget totals $1,038,450 with a 28.0% fringe rate. [[budget-satp-draft]]"
    result = verify_citations(draft, tmp_path)
    assert result.passed


def test_chunk_id_must_exist(tmp_path):
    _write_doc(tmp_path, "doc-a", "# Heading\n\n" + " ".join(f"word{i}" for i in range(600)) + "\n")
    draft = "Some claim with 42 in it. [[doc-a#c099]]"
    result = verify_citations(draft, tmp_path)
    assert not result.passed
    assert "doc-a#c099" in result.missing_docs


def test_known_doc_ids_restricts_lookup_without_touching_disk(tmp_path):
    _write_doc(tmp_path, "doc-a", "# Heading\n\nSome text with 55 in it.\n")
    draft = "A claim with 55 in it. [[doc-a]]"
    result = verify_citations(draft, tmp_path, known_doc_ids=set())
    assert not result.passed
    assert "doc-a" in result.missing_docs
