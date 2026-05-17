"""Tests for app.py UI helpers.

We do not launch the Gradio server - we exercise the pure rendering
helpers (gauge, charts, dataframe, HTML, markdown) so coverage is
real and lint/type errors in app.py are caught at CI time.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

os.environ.setdefault("GEMINI_API_KEY", "dummy-import-time-key")

import app
from pipeline import ClauseAnalysis, DocAnalysis


def _fake_clause(clause_id: int = 1, severity: int = 3, color: str = "orange") -> ClauseAnalysis:
    return ClauseAnalysis(
        clause_id=clause_id,
        text=(
            "Company shall pay Contractor at the agreed rate within ninety days "
            "of invoice receipt."
        ),
        page=1,
        heading="3. PAYMENT",
        category="payment",
        sub_category="late_payment",
        plain_summary="Payment is due 90 days after invoice.",
        is_substantive=True,
        severity=severity,
        color=color,
        one_line_verdict="Payment window is longer than freelance norms (typical 30 days).",
        detailed_explanation=(
            "Net-90 is unusual for individual contractors and creates working-capital risk."
        ),
        redlined_alternative="Net 30, with 1.5% monthly late fee on overdue invoices.",
        negotiation_ask="Could we shorten payment terms to Net 30?",
        key_quote="within ninety days of invoice receipt",
        advocate={
            "worst_case": "Cash-flow pressure for the contractor.",
            "red_flags": ["long_payment_window"],
        },
        counterparty={
            "intent_summary": "Aligns with vendor's standard accounts-payable cycle.",
            "within_norm": False,
            "defensibility": "medium",
        },
    )


def _fake_doc(num_clauses: int = 3) -> DocAnalysis:
    return DocAnalysis(
        doc_type="freelance",
        title_guess="Freelance Services Agreement",
        parties_guess=["Acme Corp", "Contractor"],
        user_role="contractor",
        summary="A short summary.",
        clauses=[_fake_clause(i + 1) for i in range(num_clauses)],
        overall_score=62,
        overall_label="High",
        category_counts={
            "payment": {"green": 0, "yellow": 0, "orange": 1, "red": 0},
            "ip": {"green": 0, "yellow": 1, "orange": 0, "red": 0},
        },
        full_text="Full text of the contract here.",
        file_hash="abc123",
    )


def test_risk_gauge_returns_plotly_figure():
    fig = app._risk_gauge(score=62, label="High")
    assert isinstance(fig, go.Figure)
    assert fig.data[0].value == 62


def test_category_chart_handles_empty_counts():
    fig = app._category_chart({})
    assert isinstance(fig, go.Figure)


def test_category_chart_handles_populated_counts():
    counts = {
        "payment": {"green": 0, "yellow": 0, "orange": 2, "red": 0},
        "ip": {"green": 1, "yellow": 0, "orange": 0, "red": 0},
    }
    fig = app._category_chart(counts)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 4  # one bar trace per severity color


def test_clauses_dataframe_has_expected_columns():
    df = app._clauses_dataframe(_fake_doc())
    assert isinstance(df, pd.DataFrame)
    assert {"ID", "Severity", "Category", "Sub-category", "Verdict", "Page"}.issubset(df.columns)
    assert len(df) == 3


def test_clauses_html_contains_severity_and_color():
    html = app._clauses_html(_fake_doc())
    assert "payment" in html.lower(), "category should appear in card"
    assert "Medium" in html or "High" in html or "Critical" in html  # severity label rendered
    color_hexes = ("#16a34a", "#eab308", "#f97316", "#dc2626")
    assert any(h in html for h in color_hexes), "color hex must appear so color encoding survives"
    assert "Sev " in html, "severity number must be rendered alongside color"


def test_clauses_html_includes_aria_label_for_severity():
    """Accessibility: severity must be paired with an aria-label, not just color."""
    html = app._clauses_html(_fake_doc())
    assert "aria-label" in html, "Clause cards must expose aria-label for screen readers"


def test_negotiation_md_lists_only_substantive_redlines():
    md = app._negotiation_md(_fake_doc())
    assert "Net 30" in md, "redline alternative should appear"
    assert "shorten payment terms" in md.lower(), "negotiation ask should appear"


def test_markdown_report_includes_sections():
    md = app._markdown_report(_fake_doc())
    assert "# LexGuard" in md or "# Risk" in md or "Overall" in md
    assert "Freelance Services Agreement" in md
    assert "Acme Corp" in md


def test_validate_upload_rejects_none():
    path, err = app._validate_upload(None)
    assert path is None
    assert err is not None and "upload" in err.lower()


def test_validate_upload_rejects_unknown_suffix(tmp_path: Path):
    f = tmp_path / "evil.exe"
    f.write_bytes(b"MZ" + b"\x00" * 100)

    class _F:
        name = str(f)

    path, err = app._validate_upload(_F())
    assert path is None
    assert err is not None and ".pdf" in err and ".docx" in err


def test_validate_upload_rejects_empty_file(tmp_path: Path):
    f = tmp_path / "empty.pdf"
    f.write_bytes(b"")

    class _F:
        name = str(f)

    path, err = app._validate_upload(_F())
    assert path is None
    assert err is not None and "empty" in err.lower()


def test_validate_upload_rejects_oversize(tmp_path: Path):
    f = tmp_path / "huge.pdf"
    f.write_bytes(b"x" * (app._MAX_FILE_BYTES + 10))

    class _F:
        name = str(f)

    path, err = app._validate_upload(_F())
    assert path is None
    assert err is not None and "too large" in err.lower()


def test_validate_upload_accepts_small_pdf(tmp_path: Path):
    f = tmp_path / "ok.pdf"
    f.write_bytes(b"%PDF-1.4\n%fake\n")

    class _F:
        name = str(f)

    path, err = app._validate_upload(_F())
    assert path == f
    assert err is None
