.PHONY: help install dev run test lint format clean deploy-hf deploy-cloudrun

PYTHON ?= python3
VENV   ?= .venv

help:
	@echo "LexGuard - common make targets"
	@echo ""
	@echo "  make install          Create venv + install runtime deps"
	@echo "  make dev              Install dev tools (ruff, pytest, mypy, coverage)"
	@echo "  make run              Launch the Gradio app on http://localhost:7860"
	@echo "  make test             Run the pytest suite"
	@echo "  make test-cov         Run tests with coverage report"
	@echo "  make lint             Run ruff check (no fixes)"
	@echo "  make format           Run ruff format + auto-fix"
	@echo "  make clean            Remove caches, build artefacts, virtualenv"
	@echo "  make deploy-hf        Push to Hugging Face Space"
	@echo "  make deploy-cloudrun  Run ./deploy.sh against the active GCP project"

install:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt

dev: install
	$(VENV)/bin/pip install ruff pytest pytest-cov mypy

run:
	$(VENV)/bin/python app.py

test:
	$(VENV)/bin/python -m pytest tests/ -q

test-cov:
	$(VENV)/bin/python -m pytest --cov --cov-report=term-missing --cov-report=html

lint:
	$(VENV)/bin/ruff check .

format:
	$(VENV)/bin/ruff format .
	$(VENV)/bin/ruff check --fix .

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov build dist
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

deploy-hf:
	$(VENV)/bin/python -c "from huggingface_hub import HfApi; \
		HfApi().upload_folder(folder_path='.', repo_id='d3kuga/lexguard', repo_type='space', \
			ignore_patterns=['.git*', '.git/**', '.venv/**', '__pycache__/**', '*.pyc', \
				'.env', '.env.*', '*.pdf', '.cursor*', '.pytest_cache/**', \
				'.ruff_cache/**', '.gradio/**', 'flagged/**', '.DS_Store', 'terminals/**', \
				'htmlcov/**', '.coverage'])"

deploy-cloudrun:
	./deploy.sh
