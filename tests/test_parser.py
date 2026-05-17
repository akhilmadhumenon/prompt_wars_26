"""Tests for the document parser: format detection, clause splitting, heading capture."""

from __future__ import annotations

from pathlib import Path

import pytest

from parser import (
    Clause,
    _clean_text,
    _heading_for,
    _split_into_clauses,
    parse_document,
)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_clean_text_normalises_whitespace():
    raw = "Foo  \r\n\r\n  bar\t\tbaz\r\n\n\n\nqux"
    cleaned = _clean_text(raw)
    assert cleaned == "Foo \n\n bar baz\n\nqux"


def test_split_returns_chunks_for_numbered_headings():
    # Each section needs >25 chars so the "merge small fragments" pass doesn't
    # collapse them - this mirrors real contract clauses, which are never tiny.
    text = (
        "1. INTRODUCTION\n"
        "This Agreement is entered into between Acme Corp and the Contractor.\n\n"
        "2. SCOPE OF SERVICES\n"
        "Contractor will provide software development services as directed by the Company.\n\n"
        "3. PAYMENT TERMS\n"
        "Company shall pay Contractor at the agreed rate within thirty days of invoice receipt.\n"
    )
    chunks = _split_into_clauses(text)
    assert len(chunks) >= 3, f"expected >=3 chunks, got {len(chunks)}: {chunks}"
    flat = "\n".join(chunks)
    assert "INTRODUCTION" in flat
    assert "SCOPE" in flat
    assert "PAYMENT" in flat


def test_split_falls_back_to_paragraph_split_for_unstructured_text():
    text = (
        "The first paragraph contains the parties and effective date for this contract.\n\n"
        "The second paragraph describes the scope of work in reasonable detail "
        "for the agreement.\n\n"
        "The third paragraph covers payment terms, milestones, "
        "and invoicing requirements between parties."
    )
    chunks = _split_into_clauses(text)
    assert len(chunks) == 3, f"expected 3 chunks, got {len(chunks)}: {chunks}"


def test_split_returns_empty_for_empty_input():
    assert _split_into_clauses("") == []
    assert _split_into_clauses("   \n  ") == []


def test_split_caps_long_chunks_at_sentence_boundaries():
    long_text = ("This is a sentence. " * 200).strip()
    chunks = _split_into_clauses(long_text)
    assert all(len(c) <= 1800 for c in chunks)


def test_heading_for_returns_short_first_line():
    chunk = "1. INTELLECTUAL PROPERTY\nContractor assigns IP to Company."
    assert _heading_for(chunk) == "1. INTELLECTUAL PROPERTY"


def test_heading_for_skips_long_first_line():
    chunk = ("This is an extremely long first line " * 5) + "\nMore text"
    assert _heading_for(chunk) is None


def test_parse_document_handles_unknown_extension_gracefully():
    text, clauses = parse_document("mystery.xyz", b"random non-pdf bytes")
    assert text == ""
    assert clauses == []


@pytest.mark.skipif(
    not (SAMPLES_DIR / "sample_freelance_agreement.docx").exists(),
    reason="sample DOCX not built; run `python build_samples.py` first",
)
def test_parse_sample_docx_yields_substantive_clauses():
    sample = SAMPLES_DIR / "sample_freelance_agreement.docx"
    text, clauses = parse_document(sample.name, sample.read_bytes())
    assert len(text) > 1000
    assert len(clauses) >= 8
    assert all(isinstance(c, Clause) for c in clauses)
    # Each clause should be non-empty and have a valid id
    for c in clauses:
        assert c.id >= 1
        assert c.text.strip()
        assert c.char_end > c.char_start


@pytest.mark.skipif(
    not (SAMPLES_DIR / "sample_freelance_agreement.docx").exists(),
    reason="sample DOCX not built",
)
def test_parse_sample_docx_captures_known_headings():
    sample = SAMPLES_DIR / "sample_freelance_agreement.docx"
    _, clauses = parse_document(sample.name, sample.read_bytes())
    headings = {c.heading or "" for c in clauses}
    flat = "\n".join(headings)
    assert "INTELLECTUAL PROPERTY" in flat
    assert "NON-COMPETE" in flat or "NON-SOLICITATION" in flat
    assert "TERMINATION" in flat
