# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in LexGuard, please **do not open a public GitHub issue**.

Instead, email the maintainer directly with:

- A description of the vulnerability
- Steps to reproduce
- The version / commit hash where it was discovered
- The potential impact

You will receive an acknowledgement within **72 hours** and a fix or mitigation plan within **7 days** for valid reports.

## Threat Model

LexGuard is designed for **client-side / single-tenant** review of contracts. The threat model assumes:

| Trust boundary | Trusted? | Notes |
|---|---|---|
| The user uploading documents | Yes | We process files they intentionally provide |
| The Google Gemini API | Yes | Requests are authenticated; transport is TLS |
| The Google Cloud Vision API | Yes | Same as above |
| The hosting platform (Cloud Run / HF Spaces) | Yes | Standard cloud isolation guarantees |
| Network observers | No | All API traffic is over TLS 1.2+ |
| Other users on a multi-tenant deployment | No | Use file-hash caching with care; see *Known limitations* |

## Defensive Practices Implemented

- **No secrets in source.** API keys are read only from env vars / `.env` (gitignored) / Secret Manager.
- **Key prefix logging only.** We never log full API keys; only the 6-character prefix on configure.
- **File-type allowlist.** Uploads are restricted to `.pdf` and `.docx`.
- **File-size hard cap.** 10 MB max — enforced before any byte is sent to Gemini.
- **JSON-mode with parser fallback.** Malformed model output is sanitised; we never `eval`.
- **Bounded LLM output.** `max_output_tokens` is set on every Gemini call.
- **Rate limiting.** A global per-process limiter caps wire calls at the configured RPM.
- **Defensive copies & immutable dataclasses.** No accidental shared mutable state across requests.
- **Non-root container.** The Cloud Run image drops to a non-root user (`lexguard`).
- **No third-party telemetry.** Gradio analytics is disabled by default (`GRADIO_ANALYTICS_ENABLED=false`).
- **CORS / external endpoint exposure.** The app does not expose any custom HTTP endpoints beyond Gradio's own.

## Known Limitations

- **In-memory file-hash cache** is keyed by SHA-256 of the upload. On a shared deployment, two users uploading byte-identical contracts would see the same analysis. This is intentional for single-tenant demo use; disable by removing `_CACHE` lookups in `pipeline.py::analyse_document` for multi-tenant deployments.
- **No PII redaction** before sending to Gemini. Contracts often contain names, addresses, salaries, and other PII. Users should review Google's [Gemini API data-handling policy](https://ai.google.dev/gemini-api/terms) before processing sensitive documents.
- **OCR fallback to Cloud Vision** sends rasterised page images to Google. Same caveat as above.

## Out of Scope

The following are explicitly **not** addressed by LexGuard's threat model:

- Adversarial PDFs designed to exploit `pypdf` or `pdf2image` (we rely on upstream fixes).
- Model-output adversarial-prompt injection within a contract (we sanitise but do not filter).
- Resource exhaustion via crafted inputs (the 10 MB cap and clause-count cap mitigate but do not eliminate this).
