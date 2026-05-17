# Contributing to LexGuard

Thanks for considering a contribution. LexGuard is an open MIT-licensed project; PRs and issues are welcome.

## Development setup

```bash
git clone https://github.com/akhilmadhumenon/prompt_wars_26.git
cd prompt_wars_26
make dev          # creates .venv, installs runtime + dev deps
cp .env.example .env  # paste your Gemini API key
make run          # launches the Gradio app on http://localhost:7860
```

## Workflow

1. **Open an issue first** for non-trivial changes so we can align on scope.
2. **Branch off `main`** with a descriptive name: `feat/cuad-rag`, `fix/ocr-tier-fallback`, `docs/security-md`.
3. **Make your change** with as few unrelated edits as possible.
4. **Run the quality gates** before pushing:
   ```bash
   make lint     # ruff check
   make format   # ruff format + auto-fix
   make test     # pytest
   make test-cov # pytest with coverage report
   ```
5. **Open a pull request** that references the issue.

## Style

- **Linter:** [ruff](https://docs.astral.sh/ruff/) — config in `pyproject.toml`
- **Formatter:** ruff format (line length 100, double quotes)
- **Type hints:** Required on every public function. Use modern PEP 585 / 604 syntax (`list[int]`, `int | None`).
- **Docstrings:** Required on every public function/class. Triple double quotes, summary on the first line.
- **Comments:** Explain *why*, not *what*. The CI explicitly fails on narrating comments (`# call function`, `# return result`).
- **Imports:** Sorted (`ruff check` will catch this). Optional dependencies (Cloud Vision, pytesseract, docx) are lazy-imported with `# noqa: PLC0415` and a reason comment.

## Tests

- Every new feature needs at least one unit test.
- Mock external services (Gemini, Cloud Vision); never hit the network in unit tests.
- Place tests in `tests/test_<module>.py` mirroring the source layout.
- Aim for ≥80% coverage on changed files.

## Commit messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(parser): add Cloud Vision OCR fallback
fix(agents): handle 429 retry-after header
docs(readme): document new env vars
test(pipeline): add coverage for severity aggregation
chore(deps): bump gradio to 5.50.0
```

## Reporting bugs

Use the **GitHub Issues** template:

- LexGuard version / commit hash
- Python version, OS
- Minimal reproduction (a sample contract works best)
- Expected vs actual behaviour
- Logs from the Gradio terminal

## Reporting security vulnerabilities

**Do NOT open a public issue.** See [`SECURITY.md`](SECURITY.md) for the disclosure process.

## Code of Conduct

Be excellent to each other. Hostile or harassing behaviour is grounds for an immediate ban.
