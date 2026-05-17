---
title: LexGuard
emoji: ⚖️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Adversarial multi-agent contract analyzer
---

# LexGuard - AI Rights & Contract Intelligence

> Most contract AI tools **summarize**. LexGuard **simulates the fight**.
>
> An Advocate agent argues for *you*, a Counterparty-Lens agent argues against, and a Judge agent rules with a calibrated severity score, plain-language explanation, and a **redlined alternative clause** you can paste back into the negotiation.

**Live demo:** [huggingface.co/spaces/d3kuga/lexguard](https://huggingface.co/spaces/d3kuga/lexguard) | Cloud Run URL coming next | [60-second pitch video](#)

---

## 1. Chosen vertical

**Problem Statement 01 - LexGuard - AI Rights & Contract Intelligence System.**

Persona we design for: any individual who is about to sign a legally-binding agreement they didn't author - a freelancer signing a services contract, an employee accepting an offer letter, a tenant accepting a lease, a consumer accepting a SaaS Terms of Service or privacy policy.

These users typically:

- Have no legal training
- Will not pay $300+/hour for a lawyer to review a $50/month subscription or a 6-month freelance gig
- Want to understand the *practical* implications of each clause, not a generic summary
- Want a fix, not just a flag - "what should I push back on, and with what wording?"

LexGuard is built for them.

## 2. Approach and logic

The core architectural bet is that **adversarial multi-agent reasoning** produces materially better risk analysis than a single-shot summarization prompt. For each clause we run four cooperating roles:

```mermaid
flowchart LR
  A[Upload PDF/DOCX] --> B[Heading-aware<br/>Clause Splitter]
  B --> C[Document-Type<br/>Triage]
  C --> D[Per-clause:<br/>Classifier]
  D --> E[Per-clause:<br/>User-Advocate]
  D --> F[Per-clause:<br/>Counterparty-Lens]
  E --> G[Per-clause:<br/>Judge]
  F --> G
  G --> H[Dashboard:<br/>Gauge + Categories + Cards]
  G --> I[Scenario Simulator<br/>doc-grounded chat]
  G --> J[Negotiation Helper<br/>redlined alternatives]
```

| Role | Job | What it produces |
|---|---|---|
| **Classifier** | Neutral triage | Category tag (privacy, IP, liability, termination, etc.), sub-category, plain-English summary, is-substantive flag |
| **User-Advocate** | Fierce paranoid lawyer for the user | Worst-case scenario, hidden obligations, exploitable ambiguities, red-flag tags |
| **Counterparty-Lens** | In-house counsel for the OTHER side | Stated intent, industry norm, defensibility (high/medium/low), is-within-norm flag |
| **Judge** | Calibrated synthesiser | Severity 1-5, color, one-line verdict, detailed explanation, **redlined alternative clause**, **negotiation ask**, exact key-quote citation |

**Calibration is explicit in the Judge prompt:**

```
1 = informational / standard boilerplate, no real risk
2 = minor asymmetry, common and acceptable
3 = meaningful one-sided term the user should KNOW about
4 = significant risk - user should push back or negotiate
5 = signing this as written would be a serious mistake
```

This rubric prevents the well-known LLM failure mode of flagging *every* clause as risky.

### Efficiency: how we run all four roles in one wire call

The pipeline is intentionally engineered to fit inside the Gemini API free-tier rate limits (15 RPM, 1500 RPD on `gemini-2.5-flash-lite`). Two optimisations:

1. **Combined-call architecture.** Each clause is analysed by all four agents *in a single Gemini call*. The model is prompted to play each persona in turn and emit one structured JSON containing all four sections. (See `prompts.py::COMBINED_PROMPT`.)
2. **Batched analysis.** We further group clauses into batches of 5 and analyse a whole batch in one wire call (see `prompts.py::BATCH_COMBINED_PROMPT`). A typical 12-clause contract analysis costs **~4 API calls total** (1 doc-type triage + 3 batches), down from a naive 49 calls.

Result: a 12-clause contract is analysed in ~20 seconds end-to-end on free-tier and well under the daily quota.

## 3. How the solution works (user journey)

### Step 1 - Upload (Tab 1: "Analyse")
The user drops a PDF or DOCX. The parser uses a **three-tier OCR fallback**:
1. `pypdf` for text-native PDFs (instant, no API calls)
2. `pytesseract` + `pdf2image` for scanned PDFs when `pypdf` returns < 200 chars (local, free)
3. **Google Cloud Vision Document Text Detection** as the last-resort tier when tesseract output is also poor (poor-quality scans, photographed contracts, dense tables) - significantly higher accuracy than tesseract on real-world contract scans.

Output is a list of `Clause(id, text, page, heading, char_start, char_end)`.

### Step 2 - Triage
The full document text is sent to a *document-type classifier* that infers the doc type (employment, freelance, NDA, vendor, ToS, privacy policy, rental, insurance, etc.), the user's likely role (employee, freelancer, tenant, subscriber...), and a 2-3 sentence neutral summary. This biases the per-clause prompts (a non-compete in an employment contract is read differently from a non-compete in a vendor agreement).

### Step 3 - Multi-agent analysis
Clauses are batched and analysed via the combined four-role prompt. Output for each clause is a calibrated severity, plain-language verdict, redlined alternative, and citation.

### Step 4 - Dashboard rendering
- **Risk gauge:** weighted aggregate score (0-100) labelled Low / Moderate / High / Critical
- **Category bars:** stacked bar chart of clauses by category, coloured by severity
- **Clause cards:** color-coded (green/yellow/orange/red) cards with severity pill, key-quote citation, expandable section showing the four-agent reasoning, redline, and negotiation ask

### Step 5 - Scenario Simulator (Tab 2)
A grounded chat agent answers "what if" questions ("What happens if I quit during the non-compete period?") with citations like `[Clause 4]` pointing back to the source clauses. The chat is seeded with the full clause-list and verdicts, so answers stay consistent with the analysis.

### Step 6 - Negotiation Helper (Tab 3)
Auto-generated negotiation brief that lists every severity-3-and-up clause with its redlined replacement and a one-line "ask" the user can email back to the counterparty.

### Step 7 - Full Report (Tab 4)
Markdown report with download button. Useful as a record of the review or as input to a real lawyer for a focused second opinion.

## 4. Google Services used

| Service | Where in the code | Why |
|---|---|---|
| **Google Gemini API** (`gemini-2.5-flash`) via the [`google-generativeai`](https://pypi.org/project/google-generativeai/) SDK | `agents.py` | Core LLM for clause classification, advocacy, steelmanning, judgement, and scenario chat. Native JSON output mode (`response_mime_type="application/json"`) gives reliable structured outputs. |
| **Google Cloud Vision API** (Document Text Detection) | `parser.py::extract_text_cloud_vision` | OCR fallback for scanned PDFs that defeat tesseract. Higher accuracy on real-world contract scans (low-DPI faxes, photographed pages, dense tables). |
| **Google Cloud Run** | `Dockerfile`, `deploy.sh` | Live URL. Containerised Python app, scales to zero, same project as Gemini and Vision. |
| **Google Cloud Build** | implicit in `gcloud run deploy --source .` | Builds the container without a local Docker daemon. |
| **Google Secret Manager** | `deploy.sh` | Stores the Gemini API key out of source control; mounted as an env var into the Cloud Run service. |

## 5. Assumptions made

| # | Assumption | Why it's reasonable |
|---|---|---|
| 1 | The user is the disadvantaged party (employee/freelancer/tenant/consumer), not the drafter | Matches the user persona above. The `user_role_guess` field is exposed in every analysis, and the Advocate prompt is templated on it - so re-targeting LexGuard for "the company side" is a one-config-flag change. |
| 2 | English-language documents | Gemini handles other languages, but the heading-regex clause splitter is tuned to English contract conventions. Multilingual support is a roadmap item (Cloud Translate). |
| 3 | At most ~30 substantive clauses per document | Beyond that, we cap and analyse the longest 25 (see `pipeline.py::analyse_document`) for free-tier quota safety. The full clause list is still parsed and visible. |
| 4 | "Industry norm" as judged by a frontier model is a usable proxy for jurisdiction-specific case law | Sufficient for risk *awareness*. The README disclaims this is not legal advice. A future RAG layer over the [CUAD](https://www.atticusprojectai.org/cuad) commercial-contract dataset would replace this with grounded benchmarks. |
| 5 | Free-tier Gemini quota (~1500 RPD on `gemini-2.5-flash-lite`) is enough for the demo | Empirically yes: a typical analysis costs 4 API calls. Quota covers ~375 analyses/day per key. |

## 6. Architecture & file layout

```
prompt_wars_26/
+-- app.py             # Gradio UI (4 tabs, Plotly charts, color-coded cards)
+-- agents.py          # Gemini client: rate-limiter, hot-swap key, single + batch helpers
+-- pipeline.py        # Multi-agent orchestration, batching, aggregation, caching
+-- prompts.py         # All prompt templates + categories + doc-type taxonomy
+-- parser.py          # PDF/DOCX/scanned-PDF -> List[Clause]; pypdf -> tesseract -> Cloud Vision OCR ladder
+-- tests/             # pytest: parser, prompts, pipeline aggregation
+-- samples/           # Demo contracts
+-- Dockerfile         # Cloud Run image (Python 3.11 + tesseract + poppler)
+-- .dockerignore      # keeps the image lean
+-- deploy.sh          # one-command Cloud Run deploy via Cloud Build + Secret Manager
+-- requirements.txt
+-- README.md          # this file
```

## 7. Code quality, security, efficiency, testing, accessibility

### Code quality
- Strict module separation (parser / agents / pipeline / UI). Each file is <500 lines.
- Typed dataclasses (`Clause`, `ClauseAnalysis`, `DocAnalysis`) at every boundary.
- All four agent prompts in one file (`prompts.py`) - easy to A/B-iterate.
- Lazy imports for heavy optional deps (OCR stack, `python-docx`) so the app loads even if a dep is broken.

### Security
- API keys are loaded only from environment / `.env`; **never** logged (we log only the 6-character prefix on init).
- `.env`, OS-cache directories, and `flagged/` are in `.gitignore`.
- Hard cap on uploaded file size (10 MB) before we send anything to Gemini.
- File-type allowlist enforced both server-side and in the Gradio component (`.pdf`, `.docx`).
- Gemini calls have a per-call max-output-tokens cap; the JSON parser tolerates malformed model output without crashing the request.
- Per-file SHA-256 cache (in-memory) prevents accidental token spend on duplicate uploads.
- No third-party telemetry (the Gradio default analytics warning is documented; users can opt out via `GRADIO_ANALYTICS_ENABLED=false`).

### Efficiency
- Single-call combined prompt (4 agents -> 1 wire call per clause).
- Batched analysis (5 clauses per call). 12-clause contract = 4 total API calls.
- Threaded batch parallelism (max 3 in flight) with global RPM-aware rate limiter (default 14 RPM).
- File-hash cache means demo replays are instant.

### Testing
- `tests/test_parser.py` - clause splitter, heading detection, multi-format parse smoke
- `tests/test_prompts.py` - all prompt templates `.format()` cleanly with the documented placeholders
- `tests/test_pipeline.py` - aggregation, severity buckets, mocked-Gemini end-to-end happy path
- Run with `pytest -q`.

### Accessibility
- Color is never the *only* signal: every severity is also expressed as a number (1-5) and a word (Info/Low/Medium/High/Critical).
- Native HTML `<details>` for expandable reasoning - works with keyboard and screen readers.
- Heading hierarchy in the dashboard (h1 -> h2 -> h4 inside cards) is preserved.
- Plotly charts include `aria-label` titles for screen readers (Plotly default).
- Color palette uses WCAG-AA-compliant pairs (`#16a34a`, `#eab308`, `#f97316`, `#dc2626` against light/dark backgrounds).

## 8. Running locally

```bash
git clone https://github.com/<your-username>/lexguard.git
cd lexguard
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # paste your Gemini API key
python app.py         # opens on http://localhost:7860
```

Get a free Gemini API key from <https://aistudio.google.com/apikey>.

To run the tests:

```bash
pytest -q
```

## 9. Deployment

The same image runs on **Google Cloud Run** (preferred) and **Hugging Face Spaces** (backup).

### Cloud Run (one command)

```bash
gcloud auth login
gcloud auth application-default login   # so Cloud Vision works locally too
gcloud config set project <your-project>
./deploy.sh
```

`deploy.sh` is idempotent and:

1. Enables `run`, `cloudbuild`, `vision`, `generativelanguage`, `secretmanager`
2. Stores `GEMINI_API_KEY` (read from your `.env`) in Secret Manager
3. Grants the Cloud Run runtime service account `roles/secretmanager.secretAccessor`
4. Builds the container via Cloud Build (`gcloud run deploy --source .` - no local Docker)
5. Deploys with the secret mounted as `GEMINI_API_KEY` env var, allow-unauthenticated, scale-to-zero
6. Prints the live URL

Override defaults with env vars: `PROJECT_ID=foo REGION=us-central1 SERVICE_NAME=mything ./deploy.sh`.

### Hugging Face Spaces

Push the repo to a Space whose `README.md` has the metadata block at the top of this file (see `README.md` source). Add `GEMINI_API_KEY` as a Space secret.

## 10. Limitations and roadmap

- **Not legal advice.** LexGuard surfaces risks for awareness; a real lawyer should review anything you actually sign.
- **Jurisdictional naivety.** Industry norms come from the model's training, not a per-jurisdiction case-law index. *Roadmap*: RAG over [CUAD](https://www.atticusprojectai.org/cuad) and per-jurisdiction prompts (Cloud Translate + a country selector).
- **OCR ladder:** native `pypdf` text → `tesseract` (bundled in the Cloud Run image) → **Google Cloud Vision** Document Text Detection as a final fallback for difficult scans.
- **Browser extension** that intercepts "I Agree" buttons is the highest-impact future feature.

## 11. License

MIT.
