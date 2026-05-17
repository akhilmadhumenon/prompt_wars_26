"""Multi-agent analysis pipeline.

For each clause:
  1. Classifier (cheap, sets routing)
  2. Skip if non-substantive (boilerplate / heading)
  3. Advocate + Counterparty in parallel
  4. Judge synthesises

We use a thread pool to parallelise across clauses (Gemini SDK is sync) and cache
results by file hash so re-running on the demo doesn't re-spend tokens.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

import agents
from parser import Clause, parse_document

log = logging.getLogger("lexguard.pipeline")

_COLOR_FOR_SEVERITY = {1: "green", 2: "green", 3: "yellow", 4: "orange", 5: "red"}
_RISK_POINTS = {1: 0, 2: 1, 3: 3, 4: 7, 5: 12}  # weighted contribution to overall score


@dataclass
class ClauseAnalysis:
    clause_id: int
    text: str
    page: Optional[int]
    heading: Optional[str]
    category: str = "general"
    sub_category: str = ""
    plain_summary: str = ""
    is_substantive: bool = True
    severity: int = 1
    color: str = "green"
    one_line_verdict: str = ""
    detailed_explanation: str = ""
    redlined_alternative: str = ""
    negotiation_ask: str = ""
    key_quote: str = ""
    advocate: dict = field(default_factory=dict)
    counterparty: dict = field(default_factory=dict)


@dataclass
class DocAnalysis:
    doc_type: str
    title_guess: str
    parties_guess: list[str]
    user_role: str
    summary: str
    clauses: list[ClauseAnalysis]
    overall_score: int  # 0-100, higher = riskier
    overall_label: str  # 'Low' | 'Moderate' | 'High' | 'Critical'
    category_counts: dict[str, dict[str, int]]  # category -> {green,yellow,orange,red}
    full_text: str
    file_hash: str


# ---- Cache (per-process, demo-grade) ----

_CACHE: dict[str, DocAnalysis] = {}


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


# ---- Core per-clause routine ----


def _populate_from_combined(base: ClauseAnalysis, combined: dict) -> ClauseAnalysis:
    """Mutate `base` from a {classifier, advocate, counterparty, judge} dict."""
    cls = (combined.get("classifier") or {}) if combined else {}
    adv = (combined.get("advocate") or {}) if combined else {}
    cnt = (combined.get("counterparty") or {}) if combined else {}
    judgment = (combined.get("judge") or {}) if combined else {}

    if cls:
        base.category = (cls.get("category") or "general").lower()
        base.sub_category = cls.get("sub_category") or ""
        base.plain_summary = cls.get("plain_summary") or ""
        base.is_substantive = bool(cls.get("is_substantive", True))

    if not base.is_substantive:
        base.severity = 1
        base.color = "green"
        base.one_line_verdict = "Boilerplate or heading - no action needed."
        return base

    base.advocate = adv
    base.counterparty = cnt

    if judgment:
        try:
            sev = int(judgment.get("severity", 1))
        except (TypeError, ValueError):
            sev = 1
        sev = max(1, min(5, sev))
        base.severity = sev
        base.color = (judgment.get("color") or _COLOR_FOR_SEVERITY[sev]).lower()
        if base.color not in {"green", "yellow", "orange", "red"}:
            base.color = _COLOR_FOR_SEVERITY[sev]
        base.one_line_verdict = judgment.get("one_line_verdict") or ""
        base.detailed_explanation = judgment.get("detailed_explanation") or ""
        base.redlined_alternative = judgment.get("redlined_alternative") or ""
        base.negotiation_ask = judgment.get("negotiation_ask") or ""
        base.key_quote = judgment.get("key_quote") or ""
    return base


def _analyse_one_clause(
    clause: Clause, doc_type: str, user_role: str
) -> ClauseAnalysis:
    """Single-clause fallback path - 1 Gemini call per clause."""
    base = ClauseAnalysis(
        clause_id=clause.id,
        text=clause.text,
        page=clause.page,
        heading=clause.heading,
    )
    combined = agents.analyse_clause_combined(clause.text, doc_type, user_role)
    return _populate_from_combined(base, combined)


def _analyse_batch(
    batch: list[Clause], doc_type: str, user_role: str
) -> list[ClauseAnalysis]:
    """Analyse a batch of clauses in a SINGLE Gemini call. Falls back to per-clause
    if the batch response is malformed or missing entries."""
    inputs = [(c.id, c.text) for c in batch]
    items = agents.analyse_clauses_batch(inputs, doc_type, user_role)
    by_id: dict[int, dict] = {}
    if items:
        for item in items:
            try:
                cid = int(item.get("clause_id"))
            except (TypeError, ValueError):
                continue
            by_id[cid] = item

    results: list[ClauseAnalysis] = []
    for c in batch:
        base = ClauseAnalysis(
            clause_id=c.id,
            text=c.text,
            page=c.page,
            heading=c.heading,
        )
        item = by_id.get(c.id)
        if item:
            results.append(_populate_from_combined(base, item))
        else:
            log.warning("Batch missing clause %d, falling back to per-clause", c.id)
            results.append(_analyse_one_clause(c, doc_type, user_role))
    return results


def _aggregate(clauses: list[ClauseAnalysis]) -> tuple[int, str, dict]:
    if not clauses:
        return 0, "Low", {}
    substantive = [c for c in clauses if c.is_substantive]
    if not substantive:
        return 0, "Low", {}

    total_points = sum(_RISK_POINTS.get(c.severity, 0) for c in substantive)
    max_points = len(substantive) * _RISK_POINTS[5]
    raw = (total_points / max_points) * 100 if max_points else 0

    # Weighted boost: any single severity-5 clause should land us in "Critical"
    if any(c.severity == 5 for c in substantive):
        raw = max(raw, 78)
    elif any(c.severity == 4 for c in substantive):
        raw = max(raw, 55)

    score = int(round(min(100, raw)))
    if score >= 75:
        label = "Critical"
    elif score >= 50:
        label = "High"
    elif score >= 25:
        label = "Moderate"
    else:
        label = "Low"

    counts: dict[str, dict[str, int]] = {}
    for c in substantive:
        bucket = counts.setdefault(
            c.category or "general", {"green": 0, "yellow": 0, "orange": 0, "red": 0}
        )
        bucket[c.color] = bucket.get(c.color, 0) + 1
    return score, label, counts


# ---- Public entry ----


def analyse_document(
    file_bytes: bytes,
    filename: str,
    *,
    max_clauses: int = 30,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> DocAnalysis:
    """Run the full pipeline. `progress_cb(fraction, msg)` is optional."""
    file_hash = _hash_bytes(file_bytes)
    if file_hash in _CACHE:
        if progress_cb:
            progress_cb(1.0, "Loaded from cache.")
        return _CACHE[file_hash]

    if progress_cb:
        progress_cb(0.05, "Parsing document...")
    full_text, clauses = parse_document(filename, file_bytes)
    if not clauses:
        raise ValueError(
            "Could not extract any text from this file. If it is a scanned PDF, OCR may be unavailable."
        )

    # Classify document
    if progress_cb:
        progress_cb(0.15, "Classifying document type...")
    meta = agents.classify_doc_type(full_text)
    doc_type = (meta.get("doc_type") or "other").lower()
    user_role = (meta.get("user_role_guess") or "user").lower()
    title = meta.get("title_guess") or filename
    parties = meta.get("parties_guess") or []
    summary = meta.get("summary") or ""

    # Cap clauses for demo timing - keep the longest (most substantive) ones
    if len(clauses) > max_clauses:
        sorted_clauses = sorted(clauses, key=lambda c: len(c.text), reverse=True)
        kept = set(c.id for c in sorted_clauses[:max_clauses])
        clauses = [c for c in clauses if c.id in kept]

    # Group clauses into batches and run each batch in a single Gemini call.
    # On the gemini-2.5-flash-lite free tier, this drops total calls from
    # ~13/analysis (1 doc-type + 12 per-clause) to ~3-4/analysis.
    batch_size = max(1, int(os.getenv("LEXGUARD_BATCH_SIZE", "5")))
    batches: list[list[Clause]] = [
        clauses[i : i + batch_size] for i in range(0, len(clauses), batch_size)
    ]

    results: list[Optional[ClauseAnalysis]] = [None] * len(clauses)
    id_to_index = {c.id: i for i, c in enumerate(clauses)}
    started_at = time.time()

    def _runner(batch_idx: int, batch: list[Clause]) -> tuple[int, list[ClauseAnalysis]]:
        return batch_idx, _analyse_batch(batch, doc_type, user_role)

    with cf.ThreadPoolExecutor(max_workers=min(3, len(batches))) as ex:
        futures = [ex.submit(_runner, i, b) for i, b in enumerate(batches)]
        done_batches = 0
        for fut in cf.as_completed(futures):
            try:
                _, analyses = fut.result()
                for analysis in analyses:
                    idx = id_to_index.get(analysis.clause_id)
                    if idx is not None:
                        results[idx] = analysis
            except Exception as e:
                log.exception("batch analysis crashed: %s", e)
                continue
            done_batches += 1
            if progress_cb:
                frac = 0.2 + 0.75 * (done_batches / max(1, len(batches)))
                progress_cb(
                    frac,
                    f"Analysed batch {done_batches}/{len(batches)} "
                    f"(clauses {min(done_batches * batch_size, len(clauses))}/{len(clauses)})...",
                )

    final_results: list[ClauseAnalysis] = [r for r in results if r is not None]
    final_results.sort(key=lambda r: r.clause_id)
    results = final_results  # type: ignore[assignment]

    score, label, cat_counts = _aggregate(results)

    if progress_cb:
        progress_cb(1.0, f"Done in {time.time() - started_at:.1f}s.")

    analysis = DocAnalysis(
        doc_type=doc_type,
        title_guess=title,
        parties_guess=parties,
        user_role=user_role,
        summary=summary,
        clauses=results,
        overall_score=score,
        overall_label=label,
        category_counts=cat_counts,
        full_text=full_text,
        file_hash=file_hash,
    )
    _CACHE[file_hash] = analysis
    return analysis


def to_dict(d: DocAnalysis) -> dict[str, Any]:
    return {
        **{k: v for k, v in asdict(d).items() if k != "clauses"},
        "clauses": [asdict(c) for c in d.clauses],
    }
