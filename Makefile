export UV_CACHE_DIR := $(CURDIR)/.local/uv-cache
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.local/python
export UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venv
export UV_PYTHON_DOWNLOADS := never
export UV_OFFLINE := true

.PHONY: test-foundation check-foundation

test-foundation:
	uv lock --offline --check
	@tmp=$$(mktemp -d "$(CURDIR)/.local/pytest.XXXXXXXX") && \
		PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --offline --frozen pytest -q --basetemp="$$tmp" tests/test_budget.py tests/test_query.py

check-foundation:
	uv lock --offline --check
	uv run --offline --frozen --extra app ruff format --check src tests
	uv run --offline --frozen --extra app ruff check src tests
	uv run --offline --frozen --extra app mypy src tests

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

.PHONY: test-retrieval

test-retrieval:
	@tmp=$$(mktemp -d "$(CURDIR)/.local/pytest-retrieval.XXXXXXXX") && \
		PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --offline --frozen python -m pytest -q --basetemp="$$tmp" \
		tests/test_retrieval.py tests/test_retrieval_search.py tests/test_retrieval_recovery.py

.PHONY: test-eval eval-dev freeze-eval eval-heldout-local verify-eval-report

test-eval:
	@tmp=$$(mktemp -d "$(CURDIR)/.local/pytest-eval.XXXXXXXX") && \
		PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --offline --frozen pytest -q --basetemp="$$tmp" \
		tests/test_agent_eval.py tests/test_retrieval_recovery.py tests/test_research.py

eval-dev:
	.venv/bin/python -m audits.m4.prepare
	.venv/bin/python -m audits.m4.run offline
	.venv/bin/python -m audits.m4.report offline

freeze-eval:
	.venv/bin/python -m audits.m4.freeze candidate

eval-heldout-local:
	@test -n "$(DATASET)" && test -n "$(APPROVAL)"
	PYTHONPATH=.local/cpai-m2/site-packages .venv/bin/python -m audits.m4.session \
		heldout "$(DATASET)" "$(APPROVAL)"

verify-eval-report:
	.venv/bin/python -m audits.m4.report "$(or $(RUN),final)" \
		--dataset "$(or $(DATASET),.local/cpai-m4/cpai-dev-v1.json)"

.PHONY: ci-local test-api-e2e serve-api serve-ui

ci-local:
	@mkdir -p .local
	uv sync --offline --locked --extra app
	$(MAKE) check-foundation
	@tmp=$$(mktemp -d "$(CURDIR)/.local/pytest-ci.XXXXXXXX") && \
		CPAI_TEST_POSTGRES=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
		uv run --offline --frozen --extra app pytest -q --basetemp="$$tmp"

test-api-e2e:
	@mkdir -p .local
	@tmp=$$(mktemp -d "$(CURDIR)/.local/pytest-app.XXXXXXXX") && \
		PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --offline --frozen --extra app \
		pytest -q --basetemp="$$tmp" tests/test_application.py

serve-api:
	uv run --offline --frozen --extra app uvicorn cpai.api:app --host 127.0.0.1 --port 8000 \
		--no-proxy-headers --no-access-log --limit-concurrency 12 --timeout-graceful-shutdown 32

serve-ui:
	uv run --offline --frozen --extra app python -m cpai.ui_server
