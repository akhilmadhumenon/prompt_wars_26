"""Tests that all prompt templates format cleanly with the documented placeholders.

These guard against an entire class of regressions where someone renames a placeholder
in the template and forgets to update the caller (or vice-versa).
"""

from __future__ import annotations

import json

import prompts


def _render(template: str, **kwargs) -> str:
    """Render a template, raising AssertionError if any placeholder is missing."""
    return template.format(**kwargs)


def test_doc_type_prompt_formats():
    rendered = _render(
        prompts.DOC_TYPE_PROMPT,
        doc_types=", ".join(prompts.DOC_TYPES),
        document_excerpt="Sample contract text.",
    )
    assert "STRICT JSON" in rendered
    assert "doc_type" in rendered
    assert "user_role_guess" in rendered


def test_classifier_prompt_formats():
    rendered = _render(
        prompts.CLASSIFIER_PROMPT,
        categories=", ".join(prompts.CATEGORIES),
        doc_type="freelance_agreement",
        user_role="freelancer",
        clause_text="Sample clause.",
    )
    assert "is_substantive" in rendered
    assert "freelancer" in rendered


def test_advocate_prompt_formats():
    rendered = _render(
        prompts.ADVOCATE_PROMPT,
        user_role="freelancer",
        doc_type="freelance_agreement",
        clause_text="Sample clause.",
    )
    assert "worst_case_scenario" in rendered
    assert "freelancer" in rendered


def test_counterparty_prompt_formats():
    rendered = _render(
        prompts.COUNTERPARTY_PROMPT,
        user_role="freelancer",
        doc_type="freelance_agreement",
        clause_text="Sample clause.",
    )
    assert "stated_intent" in rendered
    assert "industry_norm" in rendered


def test_judge_prompt_formats_with_full_fixture():
    rendered = _render(
        prompts.JUDGE_PROMPT,
        user_role="freelancer",
        doc_type="freelance_agreement",
        clause_text="Sample clause.",
        classifier_json=json.dumps({"category": "general"}),
        advocate_json=json.dumps({"worst_case_scenario": "..."}),
        counterparty_json=json.dumps({"industry_norm": "..."}),
    )
    assert "severity" in rendered
    assert "redlined_alternative" in rendered
    assert "key_quote" in rendered


def test_combined_prompt_formats():
    rendered = _render(
        prompts.COMBINED_PROMPT,
        categories=", ".join(prompts.CATEGORIES),
        doc_type="employment_contract",
        user_role="employee",
        clause_text="Sample clause.",
    )
    # Combined prompt should reference all 4 personas
    for keyword in ("CLASSIFIER", "USER-ADVOCATE", "COUNTERPARTY", "JUDGE"):
        assert keyword in rendered.upper()


def test_batch_prompt_formats_with_n_clauses():
    blocks = "\n\n".join(
        f"[CLAUSE id={i+1}]\nClause text {i+1}.\n[/CLAUSE]" for i in range(5)
    )
    rendered = _render(
        prompts.BATCH_COMBINED_PROMPT,
        n=5,
        categories=", ".join(prompts.CATEGORIES),
        doc_type="vendor_agreement",
        user_role="customer",
        clauses_block=blocks,
    )
    assert '"analyses"' in rendered
    assert "[CLAUSE id=1]" in rendered
    assert "[CLAUSE id=5]" in rendered


def test_scenario_system_prompt_formats():
    rendered = _render(
        prompts.SCENARIO_SYSTEM,
        doc_type="employment_contract",
        user_role="employee",
        clauses_block="[Clause 1] severity 4: ...",
    )
    assert "[Clause" in rendered
    assert "employee" in rendered


def test_known_categories_are_present():
    # These categories are referenced in the README/UI/docs and must remain stable.
    for needed in (
        "privacy_data",
        "intellectual_property",
        "non_compete",
        "termination",
        "liability",
        "dispute_resolution",
    ):
        assert needed in prompts.CATEGORIES


def test_known_doc_types_are_present():
    for needed in (
        "employment_contract",
        "freelance_agreement",
        "platform_terms_of_service",
        "privacy_policy",
        "rental_agreement",
    ):
        assert needed in prompts.DOC_TYPES
