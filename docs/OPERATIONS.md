# cpai operations and reproduction

## Installation and offline checks

Use Python 3.12.13 and uv 0.11.24. The initial sync hydrates the locked dependencies from the public package index. After hydration, the fixture CI uses the workspace cache and requires no credentials, models or corpus.

```sh
uv sync --locked --extra app --no-offline
make ci-local
node --test tests/test_financial_presentation.cjs
```

The Python gate checks the lockfile, Ruff formatting and lint, mypy, and the offline test suite. The test guard blocks outbound access. The native PostgreSQL tests are opt-in. The CI workflow is manually triggered and uses read-only repository permissions.

## Local application

Run `make serve-api` and `make serve-ui` in separate terminals. Both listeners bind to localhost. Interrupt the processes in their respective terminals when finished.

- Select **Synthetic fixture** in [Streamlit](http://127.0.0.1:8501) for a clean-checkout demo.
- Use [API health](http://127.0.0.1:8000/healthz), [readiness](http://127.0.0.1:8000/readyz) and the [OpenAPI schema](http://127.0.0.1:8000/openapi.json) for diagnostics.
- On a fresh checkout, prepare the browser workspace before starting the API. This step uses the shipped replay bundle.

```sh
mkdir -p .local/cpai-final/preview
cp -Rn site/research/. .local/cpai-final/preview/
make serve-api
```

Open [the local browser workspace](http://127.0.0.1:8000/workspace/). It can submit new queries once the real corpus is activated. Financial questions require the SEC snapshot. Disclosure and mixed questions additionally use the sealed fixed-window generation, the native PostgreSQL/pgvector runtime and the pinned CPU encoder overlay. Mock is the default. Local Qwen is an optional bounded, preloaded runtime for narrative selection. Hosted inference is unavailable in the application.

```sh
curl -fsS http://127.0.0.1:8000/v1/fixture \
  -H 'Content-Type: application/json' -d '{"text":"Show fixture revenue"}'
uv run --offline --frozen cpai research \
  --text "Compare Apple and Microsoft operating margins for FY2024" --as-of 2026-11-30
```

The second command requires the activated SEC snapshot. An optional Compose setup provides the fixture API and UI on localhost with a non-root CPU image. After hydrating the base images and dependencies, run `docker compose up --build` and stop it with `docker compose stop`. A release-day Compose run has not been verified.

## Native data and evaluation

The native route uses project-local PostgreSQL 16.16 and pgvector 0.8.7, separate ingest and query grants, a Unix socket, and the pinned macOS ARM64 CPU ONNX overlay. Use `cpai sec --help` and `cpai retrieval --help` for acquiring and activating a snapshot and its index. SEC acquisition requires a valid user-agent contact. `scripts/cpai-postgres.sh` supports `fetch`, `build`, `start` and `stop`. Optional model and runtime acquisition scripts pin artifacts and require explicit local acquisition scopes. See [data provenance](DATA.md) and [third-party notices](../NOTICE.md).

```sh
make test-eval
make test-retrieval
make test-db      # requires the initialized project-local PostgreSQL socket
```

The archived real-corpus comparisons require their original local inputs.

| Reproduction task | Entry point | Inputs |
| --- | --- | --- |
| Regrade an archived answer run | `make verify-eval-report RUN=final DATASET=path/to/cases.json` | Archived run outputs and case file |
| Run the structured-only evaluation | `make eval-dev` | Local source audits, M2 evidence judgments and sealed SEC snapshot |
| Repeat the scoped retrieval comparison | `sh scripts/cpai-m2-db.sh scoped <new-run-id>` | Hydrated native runtime, sealed indexes, dev judgments and local models |
| Build the recorded workspace | `uv run --offline --frozen python scripts/cpai-workspace.py` | Sealed corpus, chunk manifest and saved ranking receipts |
| Check exported financial records against local inputs | `uv run --offline --frozen python scripts/cpai-review-recordings.py` | Built preview and saved execution receipts |

The source checkout ships the test fixtures and reviewed static projections. It requires the saved local sources to reconstruct the historical benchmark receipts or regenerate the real-corpus projections. [Evaluation methods and coverage](EVALUATION.md)

## Static showcase

Open `site/research/index.html` or serve the folder from a loopback static server. The site uses relative asset paths and runs without application services. The archived first showcase under `site/` uses JSON fetch and needs a static file server.

The manual **Publish cpai Pages** workflow packages the accepted research workspace at the Pages root and the first showcase at `archive/`. It deploys only on a manual run from the default branch. Pages uses **GitHub Actions** as its publishing source.
