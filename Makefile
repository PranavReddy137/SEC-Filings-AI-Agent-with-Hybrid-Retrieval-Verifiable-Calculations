export UV_CACHE_DIR := $(CURDIR)/.local/uv-cache
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.local/python
export UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venv
export UV_PYTHON_DOWNLOADS := never
export UV_OFFLINE := true

.PHONY: test-foundation check-foundation check-context

test-foundation:
	uv lock --offline --check
	@tmp=$$(mktemp -d "$(CURDIR)/.local/pytest.XXXXXXXX") && \
		PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --offline --frozen pytest -q --basetemp="$$tmp" tests/test_budget.py tests/test_query.py

check-foundation:
	@if [ -e AGENTS.md ] || [ -e CPAI_CONTEXT.md ]; then $(MAKE) check-context; fi
	uv lock --offline --check
	uv run --offline --frozen ruff format --check src tests
	uv run --offline --frozen ruff check src tests
	uv run --offline --frozen mypy src tests

check-context:
	shasum -a 256 -c scripts/context.sha256

.PHONY: test-data check-ingest-resume test-db

test-data check-ingest-resume:
	uv lock --offline --check
	@tmp=$$(mktemp -d "$(CURDIR)/.local/pytest.XXXXXXXX") && \
		PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --offline --frozen pytest -q --basetemp="$$tmp" \
		$(if $(filter test-data,$@),tests/test_financial_data.py tests/test_ingest_resume.py,tests/test_ingest_resume.py)

test-db:
	sh scripts/test-cpai-db.sh

.PHONY: test-sec

test-sec:
	@tmp=$$(mktemp -d "$(CURDIR)/.local/pytest-sec.XXXXXXXX") && \
		PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --offline --frozen pytest -q --basetemp="$$tmp" tests/test_sec.py
