PYTHON ?= python

.PHONY: install install-dev test test-fast integration coverage lint format typecheck security preflight run backend reproduce demo benchmark

install:
	$(PYTHON) -m pip install -e ".[web]"

install-dev:
	$(PYTHON) -m pip install -e ".[web,dev]"

test:
	$(PYTHON) -m pytest -v

test-fast:
	$(PYTHON) -m pytest -v -m "not slow"

integration:
	$(PYTHON) -m pytest -v -m integration

coverage:
	$(PYTHON) -m pytest -m "not slow" --cov=src --cov=backend --cov-report=term-missing --cov-report=xml

lint:
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

typecheck:
	$(PYTHON) -m mypy backend/config.py backend/rate_limit.py backend/validation.py backend/observability.py

security:
	$(PYTHON) -m bandit -q -r src backend
	$(PYTHON) -m pip_audit

preflight:
	$(PYTHON) -m pip check
	$(PYTHON) -m pytest -q -m "not slow"

run:
	$(PYTHON) -m backend

backend:
	$(PYTHON) -m backend.train

reproduce:
	$(PYTHON) -m babel.cli reproduce

demo:
	$(PYTHON) -m streamlit run src/babel/ui/app.py

benchmark:
	$(PYTHON) scripts/benchmark.py
