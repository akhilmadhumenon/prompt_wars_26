---
title: LexGuard
emoji: ⚖️
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: mit
short_description: AI rights & contract intelligence powered by multi-agent Gemini reasoning.
---

# LexGuard — AI Rights & Contract Intelligence System

> Most contract AI tools **summarize**. LexGuard **simulates the fight** — an
> Advocate agent argues for you, a Counterparty-Lens agent argues against, and
> a Judge agent rules with a severity score, plain-language explanation, and a
> redlined alternative clause you can send back.

## Why this matters

Every adult signs roughly 50 legally-binding agreements a year. We read maybe
two of them. The exploitative clauses — broad IP grabs, three-year non-competes,
auto-renewals, one-sided arbitration, $100 liability caps, perpetual
confidentiality — hide in clauses 7 and 23 of a 40-clause document.

Existing tools either summarize or template-generate. None of them **reason
adversarially** about what a clause means *for you* and produce a counter-clause
you can paste into the negotiation.

## How LexGuard works

For every clause in the uploaded contract, four Gemini agents run in turn:

1. **Classifier** — tags the clause (privacy, IP, liability, termination,
   non-compete, indemnification, etc.) and writes a plain-English summary.
2. **User-Advocate** — fierce paranoid lawyer for the user. Surfaces worst-case
   scenarios, hidden obligations, and exploitable ambiguities.
3. **Counterparty-Lens** — steelmans the other side. Compares against industry
   norms and assesses how defensible the clause is in court.
4. **Judge** — synthesises all three into a calibrated severity (1-5),
   color, plain-language verdict, and a **redlined alternative clause** plus a
   suggested negotiation ask.

```mermaid
flowchart LR
  A[Upload PDF/DOCX] --> B[Parser + Clause Splitter]
  B --> C[Doc-Type Classifier]
  C --> D[Per-clause: Classifier]
  D --> E[Advocate]
  D --> F[Counterparty]
  E --> G[Judge]
  F --> G
  G --> H[Dashboard + Redlines + Scenario Chat]
```

## Features

| Capability | Where it lives |
| --- | --- |
| Multi-format ingestion (PDF / DOCX / scanned-PDF via OCR) | `parser.py` |
| Heading-aware clause splitting with sentence-boundary fallback | `parser.py` |
| Document-type triage (employment / freelance / NDA / vendor / ToS / privacy / rental / insurance) | `agents.py` |
| Adversarial 4-agent reasoning per clause | `agents.py`, `prompts.py` |
| Severity 1-5 with calibrated colour coding | `pipeline.py` |
| Overall risk gauge + per-category stacked bar chart | `app.py` (Plotly) |
| Color-coded clause cards with full reasoning + redline + key-quote citation | `app.py` |
| Scenario simulator chat seeded with the document | `app.py` Tab 2 |
| Negotiation helper: copy-paste-ready redlined clauses | `app.py` Tab 3 |
| Markdown report download | `app.py` Tab 4 |
| Per-file SHA cache so re-running a demo is instant | `pipeline.py` |

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then paste your Gemini API key
python app.py
```

Get a free Gemini API key from <https://aistudio.google.com/apikey>.

## Architecture notes

- **Why Gemini 2.5 Flash?** Fast, free-tier-friendly, native JSON output mode
  (`response_mime_type='application/json'`), and a 1M-token context window so
  even long contracts fit in a single Judge call.
- **Why Gradio?** File upload, tabs, plot rendering, chat, and a polished
  dashboard with no front-end code; one-command deploy to HF Spaces.
- **Why a thread pool not asyncio?** The `google-generativeai` SDK is
  synchronous; `concurrent.futures` gives us bounded parallelism (5 clauses at
  once) with the same speedup as async, plus simpler error handling.
- **Calibration.** The Judge prompt embeds the severity rubric so most
  boilerplate scores 1-2 and only genuinely lopsided clauses score 4-5. We also
  cap to the 25 longest clauses per document for demo timing.

## Limitations / honest disclosure

- **Not legal advice.** LexGuard surfaces risks for awareness; a real lawyer
  should review anything you actually sign.
- **Jurisdictional naivety.** The Counterparty-Lens agent uses general industry
  norms; specific-jurisdiction rules (e.g. CA's near-ban on non-competes) are
  not yet hardcoded. Roadmap item.
- **OCR depends on `tesseract` being installed system-side.** HF Spaces image
  has it; locally on macOS run `brew install tesseract poppler`.

## Roadmap

- RAG over the **CUAD** dataset (510 real commercial contracts) for
  benchmark-grounded comparison rather than purely model-internal norms.
- Jurisdiction selector that re-weights the Judge.
- Browser extension that intercepts "I Agree" buttons and runs LexGuard inline.
- Bilingual support (EU privacy policies, Indian rental agreements).

## License

MIT. Built for the Promptwars hackathon.
