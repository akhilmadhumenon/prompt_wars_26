"""Pipeline tests with mocked Gemini calls. Verifies aggregation, severity buckets,
batch fallback, and the end-to-end happy path without spending API quota.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import pipeline
from parser import Clause


# -------- Aggregation ---------


def _ca(clause_id: int, severity: int, color: str = "", category: str = "general"):
    """Helper to build a ClauseAnalysis."""
    color = color or {1: "green", 2: "green", 3: "yellow", 4: "orange", 5: "red"}[severity]
    return pipeline.ClauseAnalysis(
        clause_id=clause_id,
        text="...",
        page=1,
        heading=None,
        severity=severity,
        color=color,
        category=category,
        is_substantive=True,
        one_line_verdict=f"Test sev {severity}",
    )


def test_aggregate_all_low_returns_low_label():
    score, label, _ = pipeline._aggregate([_ca(1, 1), _ca(2, 2), _ca(3, 1)])
    assert label == "Low"
    assert score < 25


def test_aggregate_one_severity_5_forces_critical():
    score, label, _ = pipeline._aggregate([_ca(1, 1), _ca(2, 1), _ca(3, 5)])
    assert label == "Critical"
    assert score >= 75


def test_aggregate_one_severity_4_pushes_to_high_minimum():
    # No 5s, but at least one 4 should land at >= 50 ("High").
    score, label, _ = pipeline._aggregate([_ca(1, 1), _ca(2, 4), _ca(3, 2)])
    assert score >= 50
    assert label in {"High", "Critical"}


def test_aggregate_category_counts_segments_by_color():
    clauses = [
        _ca(1, 5, category="liability"),
        _ca(2, 4, category="liability"),
        _ca(3, 1, category="financial"),
    ]
    _, _, counts = pipeline._aggregate(clauses)
    assert counts["liability"]["red"] == 1
    assert counts["liability"]["orange"] == 1
    assert counts["financial"]["green"] == 1


def test_aggregate_empty_clauses_returns_low_zero():
    score, label, counts = pipeline._aggregate([])
    assert score == 0
    assert label == "Low"
    assert counts == {}


def test_aggregate_only_non_substantive_returns_low_zero():
    base = pipeline.ClauseAnalysis(
        clause_id=1, text="Heading", page=1, heading=None, is_substantive=False
    )
    score, label, _ = pipeline._aggregate([base])
    assert score == 0
    assert label == "Low"


# -------- Combined-call population ---------


def test_populate_from_combined_marks_non_substantive_and_short_circuits():
    clause = pipeline.ClauseAnalysis(
        clause_id=1, text="1.", page=1, heading=None
    )
    populated = pipeline._populate_from_combined(
        clause, {"classifier": {"is_substantive": False, "category": "general"}}
    )
    assert populated.is_substantive is False
    assert populated.severity == 1
    assert populated.color == "green"
    assert "Boilerplate" in populated.one_line_verdict


def test_populate_from_combined_clamps_severity_into_range():
    clause = pipeline.ClauseAnalysis(
        clause_id=1, text="real clause", page=1, heading=None
    )
    populated = pipeline._populate_from_combined(
        clause,
        {
            "classifier": {"category": "liability", "is_substantive": True},
            "advocate": {"worst_case_scenario": "bad"},
            "counterparty": {"industry_norm": "fine"},
            "judge": {
                "severity": 99,  # nonsense - should clamp
                "color": "purple",  # invalid - should fall back to red
                "one_line_verdict": "Clamped",
                "redlined_alternative": "Better",
            },
        },
    )
    assert populated.severity == 5
    assert populated.color == "red"
    assert populated.redlined_alternative == "Better"


def test_populate_from_combined_handles_empty_dict():
    clause = pipeline.ClauseAnalysis(
        clause_id=1, text="clause", page=1, heading=None
    )
    populated = pipeline._populate_from_combined(clause, {})
    # Falls through with safe defaults
    assert populated.severity == 1
    assert populated.is_substantive is True


# -------- End-to-end with mocked Gemini ---------


@pytest.fixture
def fake_text():
    return (
        "1. SCOPE\nContractor will perform services as directed.\n\n"
        "2. PAYMENT\nCompany will pay $100. Liability is capped at $1.\n\n"
        "3. IP\nContractor assigns all IP to Company forever.\n"
    )


def test_analyse_document_end_to_end_with_mocked_gemini(monkeypatch, fake_text):
    pipeline._CACHE.clear()

    # Mock the parser to return our fixture text
    fake_clauses = [
        Clause(id=1, text="1. SCOPE\nContractor will perform services as directed.", page=1),
        Clause(id=2, text="2. PAYMENT\nCompany will pay $100. Liability is capped at $1.", page=1),
        Clause(id=3, text="3. IP\nContractor assigns all IP to Company forever.", page=1),
    ]

    monkeypatch.setattr(
        "pipeline.parse_document", lambda name, data: (fake_text, fake_clauses)
    )

    monkeypatch.setattr(
        "agents.classify_doc_type",
        lambda excerpt: {
            "doc_type": "freelance_agreement",
            "title_guess": "Test Agreement",
            "parties_guess": ["Acme", "Contractor"],
            "user_role_guess": "freelancer",
            "summary": "test",
        },
    )

    def fake_batch(items, doc_type, user_role):
        return [
            {
                "clause_id": cid,
                "classifier": {
                    "category": "liability" if cid == 2 else "intellectual_property" if cid == 3 else "general",
                    "is_substantive": True,
                    "plain_summary": "...",
                },
                "advocate": {"worst_case_scenario": "bad"},
                "counterparty": {"industry_norm": "norm"},
                "judge": {
                    "severity": 5 if cid >= 2 else 1,
                    "color": "red" if cid >= 2 else "green",
                    "one_line_verdict": f"Verdict {cid}",
                    "redlined_alternative": f"Redline {cid}",
                    "negotiation_ask": f"Ask {cid}",
                    "key_quote": "...",
                    "detailed_explanation": "...",
                },
            }
            for cid, _text in items
        ]

    monkeypatch.setattr("agents.analyse_clauses_batch", fake_batch)

    result = pipeline.analyse_document(b"unused", "fake.docx", max_clauses=10)
    assert result.doc_type == "freelance_agreement"
    assert result.user_role == "freelancer"
    assert result.overall_label == "Critical"
    assert result.overall_score >= 75
    assert len(result.clauses) == 3
    # Two severity-5 clauses
    sev5 = [c for c in result.clauses if c.severity == 5]
    assert len(sev5) == 2
    # All redlines populated
    assert all(c.redlined_alternative.startswith("Redline") for c in sev5)


def test_analyse_document_caches_by_file_hash(monkeypatch, fake_text):
    pipeline._CACHE.clear()
    call_count = {"n": 0}

    monkeypatch.setattr(
        "pipeline.parse_document",
        lambda name, data: (fake_text, [Clause(id=1, text="t", page=1)]),
    )
    monkeypatch.setattr(
        "agents.classify_doc_type",
        lambda excerpt: {"doc_type": "other", "user_role_guess": "user"},
    )

    def counting_batch(items, doc_type, user_role):
        call_count["n"] += 1
        return [
            {
                "clause_id": cid,
                "classifier": {"category": "general", "is_substantive": True},
                "advocate": {},
                "counterparty": {},
                "judge": {"severity": 2, "color": "green", "one_line_verdict": "ok"},
            }
            for cid, _ in items
        ]

    monkeypatch.setattr("agents.analyse_clauses_batch", counting_batch)

    pipeline.analyse_document(b"same-bytes", "a.docx")
    pipeline.analyse_document(b"same-bytes", "a.docx")
    pipeline.analyse_document(b"same-bytes", "a.docx")
    assert call_count["n"] == 1, "second & third call should hit the file-hash cache"
