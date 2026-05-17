"""LexGuard - AI Rights & Contract Intelligence System.

Gradio app entry point. Run locally with:
  python app.py
On Hugging Face Spaces, this file is auto-detected.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv

import agents
import pipeline
from pipeline import DocAnalysis

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("lexguard.app")


# ---------------- UI helpers ----------------

_COLOR_HEX = {
    "green": "#16a34a",
    "yellow": "#eab308",
    "orange": "#f97316",
    "red": "#dc2626",
}
_SEVERITY_LABEL = {1: "Info", 2: "Low", 3: "Medium", 4: "High", 5: "Critical"}


def _risk_gauge(score: int, label: str) -> go.Figure:
    """Render the overall-risk gauge.

    Severity is conveyed three ways for accessibility: numeric score (0-100),
    text label (Low/Moderate/High/Critical), and color band on the gauge.
    """
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 36}},
            title={"text": f"<b>Overall Risk: {label}</b>", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#111"},
                "steps": [
                    {"range": [0, 25], "color": "#bbf7d0"},
                    {"range": [25, 50], "color": "#fde68a"},
                    {"range": [50, 75], "color": "#fdba74"},
                    {"range": [75, 100], "color": "#fca5a5"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.85,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        height=280,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        title={"text": f"Risk gauge: {label} ({score}/100)"},
    )
    return fig


def _category_chart(category_counts: dict) -> go.Figure:
    if not category_counts:
        fig = go.Figure()
        fig.update_layout(height=280, title="No substantive clauses detected")
        return fig
    cats = list(category_counts.keys())
    fig = go.Figure()
    for color in ("green", "yellow", "orange", "red"):
        fig.add_trace(
            go.Bar(
                name=color.capitalize(),
                x=cats,
                y=[category_counts[c].get(color, 0) for c in cats],
                marker_color=_COLOR_HEX[color],
            )
        )
    fig.update_layout(
        barmode="stack",
        height=320,
        margin={"l": 20, "r": 20, "t": 40, "b": 80},
        title="Clauses by Category and Severity",
        xaxis_tickangle=-30,
        legend_title_text="Severity",
    )
    return fig


def _clauses_dataframe(d: DocAnalysis) -> pd.DataFrame:
    rows = [
        {
            "ID": c.clause_id,
            "Severity": f"{c.severity} - {_SEVERITY_LABEL.get(c.severity, '')}",
            "Category": c.category,
            "Sub-category": c.sub_category,
            "Verdict": c.one_line_verdict or c.plain_summary,
            "Page": c.page or "-",
        }
        for c in d.clauses
    ]
    return pd.DataFrame(rows)


def _clauses_html(d: DocAnalysis) -> str:
    """Color-coded, expandable clause cards rendered as HTML.

    Accessibility:
    - Each card is a `<section role="article">` with a unique `aria-labelledby`
      pointing at its heading. Severity is encoded as both color AND a numeric
      value AND a text label (Info/Low/Medium/High/Critical) so colour-blind
      users get the same information.
    - The severity pill carries an `aria-label` describing severity in words.
    - All `<details>` elements are native HTML and keyboard-accessible.
    """
    parts = [
        "<style>"
        ".lg-card{border-left:6px solid #ccc;background:var(--block-background-fill,#fafafa);"
        "padding:12px 16px;margin:10px 0;border-radius:8px;}"
        ".lg-card h4{margin:0 0 6px 0;font-size:15px;}"
        ".lg-pill{display:inline-block;padding:2px 10px;border-radius:999px;color:#fff;"
        "font-size:11px;font-weight:600;margin-right:8px;text-transform:uppercase;}"
        ".lg-card pre{white-space:pre-wrap;background:rgba(0,0,0,0.04);padding:8px;border-radius:6px;"
        "font-size:12px;margin:6px 0;}"
        ".lg-card details{margin-top:8px;}"
        ".lg-card summary{cursor:pointer;font-weight:600;font-size:13px;}"
        ".lg-card summary:focus{outline:2px solid #2563eb;outline-offset:2px;border-radius:4px;}"
        ".lg-card .lg-quote{font-style:italic;color:#444;border-left:3px solid #999;"
        "padding-left:8px;margin:6px 0;}"
        ".lg-card .lg-section{margin-top:6px;font-size:13px;}"
        ".lg-card .lg-section b{display:inline-block;min-width:140px;}"
        ".lg-flag{background:#fee2e2;color:#991b1b;padding:2px 8px;border-radius:999px;"
        "font-size:11px;margin-right:4px;display:inline-block;}"
        "</style>",
        '<div role="list" aria-label="Risk-analysed contract clauses">',
    ]
    for c in d.clauses:
        if not c.is_substantive and c.severity <= 1:
            continue  # hide pure boilerplate
        color = _COLOR_HEX.get(c.color, "#888")
        sev_label = _SEVERITY_LABEL.get(c.severity, "")
        clause_text = (c.text or "").strip().replace("<", "&lt;").replace(">", "&gt;")
        quote = (c.key_quote or "").strip().replace("<", "&lt;").replace(">", "&gt;")
        adv_red = c.advocate.get("red_flags") or [] if isinstance(c.advocate, dict) else []
        worst = c.advocate.get("worst_case_scenario", "") if isinstance(c.advocate, dict) else ""
        norm = c.counterparty.get("industry_norm", "") if isinstance(c.counterparty, dict) else ""
        defens = c.counterparty.get("defensibility", "") if isinstance(c.counterparty, dict) else ""
        within = (
            c.counterparty.get("is_within_norm")
            if isinstance(c.counterparty, dict)
            else None
        )

        heading_id = f"lg-clause-{c.clause_id}-h"
        sev_aria = f"Severity {c.severity} of 5 ({sev_label}). Category: {c.category}."

        flags_html = ""
        if adv_red:
            flags_html = " ".join(
                f"<span class='lg-flag' role='listitem' aria-label='Red flag: {f}'>{f}</span>"
                for f in adv_red[:6]
            )

        category_label = c.category + (f" / {c.sub_category}" if c.sub_category else "")
        page_suffix = f" - p.{c.page}" if c.page else ""

        card = (
            f"<section class='lg-card' style='border-left-color:{color};' "
            f"role='article' aria-labelledby='{heading_id}'>"
            f"<h4 id='{heading_id}'>"
            f"<span class='lg-pill' style='background:{color};' "
            f"role='img' aria-label='{sev_aria}'>"
            f"Sev {c.severity} - {sev_label}</span>"
            f"<span style='color:#666;'>#{c.clause_id} - {category_label}{page_suffix}</span>"
            f"</h4>"
            f"<div style='font-size:14px;font-weight:500;margin:6px 0;'>"
            f"{c.one_line_verdict or c.plain_summary}</div>"
        )
        if quote:
            card += (
                f"<blockquote class='lg-quote' aria-label='Key quote from clause'>"
                f"&ldquo;{quote}&rdquo;</blockquote>"
            )
        if flags_html:
            card += (
                f"<div class='lg-section' role='list' aria-label='Red-flag tags'>"
                f"{flags_html}</div>"
            )
        card += "<details><summary>Full reasoning &amp; redline</summary>"
        if c.detailed_explanation:
            card += (
                f"<div class='lg-section'><b>Why it matters:</b> {c.detailed_explanation}</div>"
            )
        if worst:
            card += f"<div class='lg-section'><b>Worst case:</b> {worst}</div>"
        if norm:
            within_str = f" (within norm: {within})" if within is not None else ""
            defens_str = f" - defensibility: {defens}" if defens else ""
            card += (
                f"<div class='lg-section'><b>Industry norm:</b> {norm}"
                f"{within_str}{defens_str}</div>"
            )
        if c.negotiation_ask:
            card += f"<div class='lg-section'><b>Negotiation ask:</b> {c.negotiation_ask}</div>"
        if c.redlined_alternative:
            card += (
                f"<div class='lg-section'><b>Suggested redline:</b>"
                f"<pre aria-label='Suggested redline alternative for clause "
                f"{c.clause_id}'>{c.redlined_alternative}</pre></div>"
            )
        card += (
            f"<details style='margin-top:8px;'>"
            f"<summary style='font-size:12px;color:#666;'>Original clause text</summary>"
            f"<pre aria-label='Original clause text'>{clause_text}</pre></details>"
            f"</details></section>"
        )
        parts.append(card)
    parts.append("</div>")
    return "".join(parts)


def _negotiation_md(d: DocAnalysis) -> str:
    rows = [
        c for c in d.clauses if c.severity >= 3 and (c.redlined_alternative or c.negotiation_ask)
    ]
    if not rows:
        return "### No high-risk clauses found - this contract looks reasonable as written."
    md = [
        f"### Negotiation Brief - {len(rows)} clause(s) to push back on\n",
        "Copy any of the redlines below and send to the counterparty.\n",
    ]
    for c in rows:
        md.append(f"---\n#### Clause {c.clause_id} - {c.category} (Sev {c.severity})")
        if c.one_line_verdict:
            md.append(f"\n**Issue:** {c.one_line_verdict}")
        if c.negotiation_ask:
            md.append(f"\n**Ask:** {c.negotiation_ask}")
        if c.redlined_alternative:
            md.append("\n**Suggested replacement clause:**\n")
            md.append("```\n" + c.redlined_alternative + "\n```")
    return "\n".join(md)


def _markdown_report(d: DocAnalysis) -> str:
    md = [
        "# LexGuard Risk Report",
        f"**Document:** {d.title_guess}",
        f"**Type:** `{d.doc_type}` | **Your role:** `{d.user_role}`",
        f"**Parties:** {', '.join(d.parties_guess) if d.parties_guess else 'Not detected'}",
        "",
        f"## Overall risk: {d.overall_label} ({d.overall_score}/100)",
        "",
        f"_{d.summary}_",
        "",
        "## Clause-by-clause findings",
    ]
    for c in d.clauses:
        if not c.is_substantive and c.severity <= 1:
            continue
        md.append(
            f"\n### #{c.clause_id} [{_SEVERITY_LABEL.get(c.severity, '')}] {c.category}"
            f"{' / ' + c.sub_category if c.sub_category else ''}"
        )
        if c.heading:
            md.append(f"_{c.heading}_")
        md.append(f"- **Verdict:** {c.one_line_verdict}")
        if c.detailed_explanation:
            md.append(f"- **Why:** {c.detailed_explanation}")
        if c.key_quote:
            md.append(f"- **Key quote:** \u201c{c.key_quote}\u201d")
        if c.negotiation_ask:
            md.append(f"- **Negotiation ask:** {c.negotiation_ask}")
        if c.redlined_alternative:
            md.append(f"- **Redline:**\n\n```\n{c.redlined_alternative}\n```")
    md.append("\n---\n_Generated by LexGuard. Not legal advice._")
    return "\n".join(md)


def _clauses_block_for_chat(d: DocAnalysis) -> str:
    lines = []
    for c in d.clauses:
        if not c.is_substantive:
            continue
        lines.append(
            f"[Clause {c.clause_id}] ({c.category}, severity {c.severity}/{5}) "
            f"verdict: {c.one_line_verdict}\n"
            f"  text: {c.text[:600]}\n"
        )
    return "\n".join(lines)


# ---------------- Gradio handlers ----------------


def _empty_outputs():
    return (
        gr.update(visible=False),  # results_block
        None,  # state
        _risk_gauge(0, "-"),
        _category_chart({}),
        "",  # clauses_html
        "",  # negotiation_md
        "",  # report_md
        gr.update(value=None),  # report_file
        "",  # status
    )


_MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB hard cap before we touch Gemini
_ALLOWED_SUFFIXES = {".pdf", ".docx"}


def _validate_upload(file_obj) -> tuple[Path | None, str | None]:
    """Validate the user's upload. Returns (path, None) on success or (None, error_msg)."""
    if file_obj is None:
        return None, "Please upload a contract first."
    path = Path(file_obj.name if hasattr(file_obj, "name") else file_obj)
    if not path.exists():
        return None, "File not found."
    if path.suffix.lower() not in _ALLOWED_SUFFIXES:
        return None, "Only .pdf and .docx files are supported."
    file_size = path.stat().st_size
    if file_size == 0:
        return None, "File is empty."
    if file_size > _MAX_FILE_BYTES:
        size_mb = file_size / (1024 * 1024)
        return None, f"File too large ({size_mb:.1f} MB). Maximum is 10 MB."
    return path, None


def analyse_handler(file_obj, progress=gr.Progress(track_tqdm=False)):
    path, err = _validate_upload(file_obj)
    if err is not None:
        empty = _empty_outputs()
        return (*empty[:-1], err)
    data = path.read_bytes()

    def _cb(frac, msg):
        progress(frac, desc=msg)

    try:
        analysis = pipeline.analyse_document(data, path.name, progress_cb=_cb, max_clauses=25)
    except Exception as e:
        log.exception("analysis failed")
        empty = _empty_outputs()
        return (*empty[:-1], f"Analysis failed: {e}")

    # Save markdown report next to a temp file Gradio can serve
    report_md = _markdown_report(analysis)
    report_path = Path(tempfile.gettempdir()) / f"lexguard_report_{analysis.file_hash}.md"
    report_path.write_text(report_md, encoding="utf-8")

    status = (
        f"Analysed {len(analysis.clauses)} clauses. "
        f"Document: {analysis.title_guess} ({analysis.doc_type}). "
        f"Your role: {analysis.user_role}."
    )

    return (
        gr.update(visible=True),
        analysis,
        _risk_gauge(analysis.overall_score, analysis.overall_label),
        _category_chart(analysis.category_counts),
        _clauses_html(analysis),
        _negotiation_md(analysis),
        report_md,
        gr.update(value=str(report_path)),
        status,
    )


def _msgs_to_tuples(history: list) -> list[tuple[str, str]]:
    """Convert openai-style messages history into (user, assistant) pairs for the agent."""
    pairs: list[tuple[str, str]] = []
    last_user: str | None = None
    for m in history or []:
        role = m.get("role")
        content = m.get("content", "") if isinstance(m, dict) else ""
        if role == "user":
            last_user = content
        elif role == "assistant" and last_user is not None:
            pairs.append((last_user, content))
            last_user = None
    return pairs


def chat_handler(message: str, history: list, analysis: DocAnalysis | None):
    history = list(history or [])
    if not analysis:
        history.append({"role": "user", "content": message})
        history.append(
            {
                "role": "assistant",
                "content": "Please analyse a contract first using the Analyse tab.",
            }
        )
        return history
    if not message or not message.strip():
        return history
    clauses_block = _clauses_block_for_chat(analysis)
    answer = agents.scenario_chat(
        user_message=message,
        history=_msgs_to_tuples(history),
        doc_type=analysis.doc_type,
        user_role=analysis.user_role,
        clauses_block=clauses_block,
    )
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return history


# ---------------- UI ----------------

INTRO_MD = """# LexGuard - AI Rights & Contract Intelligence

**Most contract AI tools summarize. LexGuard simulates the fight.**

Upload any contract (PDF or DOCX): employment, freelance, NDA, vendor, rental, terms of service, or privacy policy.
LexGuard runs a four-agent reasoning pipeline on each clause:

1. **Classifier** tags the clause (privacy, IP, liability, termination, etc.)
2. **User-Advocate** finds the worst-case interpretation for *you*
3. **Counterparty-Lens** steelmans the other side and checks industry norms
4. **Judge** synthesises a severity score (1-5), plain-language explanation, and a *redlined alternative clause* you can send back

_Powered by Google Gemini. Not legal advice._
"""

EXAMPLE_QUESTIONS = [
    "What happens if I quit during the non-compete period?",
    "If the company gets acquired, what changes for me?",
    "What is the worst financial exposure I have under this contract?",
    "Walk me through how termination would actually play out.",
    "Which clause should I push back on hardest?",
]


def build_app() -> gr.Blocks:
    with gr.Blocks(title="LexGuard", theme=gr.themes.Soft(primary_hue="indigo")) as demo:
        gr.Markdown(INTRO_MD)

        analysis_state = gr.State(value=None)

        with gr.Tab("1. Analyse"):
            with gr.Row():
                with gr.Column(scale=1):
                    file_in = gr.File(
                        label="Upload contract (PDF or DOCX)",
                        file_types=[".pdf", ".docx"],
                        type="filepath",
                    )
                    analyse_btn = gr.Button("Analyse contract", variant="primary", size="lg")
                    status = gr.Markdown()
                    samples_dir = Path(__file__).parent / "samples"
                    if samples_dir.exists():
                        samples = sorted(
                            str(p)
                            for p in samples_dir.iterdir()
                            if p.suffix.lower() in {".pdf", ".docx"}
                        )
                        if samples:
                            gr.Examples(
                                examples=[[s] for s in samples],
                                inputs=[file_in],
                                label="Try a sample contract",
                            )
                with gr.Column(scale=2):
                    gauge = gr.Plot(label="Overall Risk")

            results_block = gr.Group(visible=False)
            with results_block:
                with gr.Row():
                    cat_chart = gr.Plot(label="Clauses by Category")
                gr.Markdown("### Clause-by-clause findings")
                clauses_html = gr.HTML()

        with gr.Tab("2. Scenario Simulator"):
            gr.Markdown("Ask 'what if' questions. Answers cite the specific clauses they rely on.")
            chatbot = gr.Chatbot(
                height=420,
                label="LexGuard scenario chat",
                type="messages",
                allow_tags=False,
            )
            chat_in = gr.Textbox(
                placeholder="What if I miss a payment deadline?",
                label="Your question",
                lines=2,
            )
            with gr.Row():
                send_btn = gr.Button("Ask", variant="primary")
                clear_btn = gr.Button("Clear")
            gr.Examples(examples=EXAMPLE_QUESTIONS, inputs=[chat_in])

        with gr.Tab("3. Negotiation Helper"):
            gr.Markdown("Redlined alternative clauses for every meaningful risk.")
            negotiation_md = gr.Markdown()

        with gr.Tab("4. Full Report"):
            report_md = gr.Markdown()
            report_file = gr.File(label="Download report (.md)", interactive=False)

        # Wiring
        analyse_btn.click(
            fn=analyse_handler,
            inputs=[file_in],
            outputs=[
                results_block,
                analysis_state,
                gauge,
                cat_chart,
                clauses_html,
                negotiation_md,
                report_md,
                report_file,
                status,
            ],
        )
        send_btn.click(
            fn=chat_handler,
            inputs=[chat_in, chatbot, analysis_state],
            outputs=[chatbot],
        ).then(lambda: "", None, chat_in)
        chat_in.submit(
            fn=chat_handler,
            inputs=[chat_in, chatbot, analysis_state],
            outputs=[chatbot],
        ).then(lambda: "", None, chat_in)
        clear_btn.click(lambda: ([], ""), None, [chatbot, chat_in])

    return demo


if __name__ == "__main__":
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        log.warning("GEMINI_API_KEY not set - the app will load but analysis will fail.")
    app = build_app()
    app.queue(default_concurrency_limit=4).launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True,
    )
