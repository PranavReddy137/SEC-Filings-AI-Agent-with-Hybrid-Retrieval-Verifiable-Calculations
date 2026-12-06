# cpai

**Evidence-grounded financial intelligence for SEC filings**

cpai answers questions about public US companies using reported financial data and filing disclosures. It traces reported values to the original statement cells, calculates derived metrics with exact decimal arithmetic, and cites the filing passages behind supported findings. When evidence is missing or ambiguous, it returns a partial answer, asks for clarification, or abstains.

**[Open the GitHub Pages demo](https://pranavreddy137.github.io/SEC-Filings-AI-Agent-with-Hybrid-Retrieval-Verifiable-Calculations/)** · 20 recorded research questions and six reliability examples. The demo runs in the browser. Use the local application for new queries.

![cpai recorded Apple and Microsoft comparison showing FY2024 financial calculations and links to source values](docs/assets/cpai-research.png)

## What it does

- Compare revenue, net income, margins and other supported metrics across issuers and fiscal periods. Inspect the exact inputs, formula, units and source cells behind each result.
- Research disclosures alongside reported figures. Open the cited SEC filing and see where each supported finding came from.
- Browse the company catalog, original filings and available metrics. Inspect source evidence and replay execution stages in the Engineering section.
- Apply a historical filing cutoff, distinguish original and known-as-of editions, and surface missing evidence or unsupported inputs.

## Data and architecture

The verified FY2023–2025 EDGAR snapshot covers **20 issuers**, **241 filings** (240 originals and one amendment), and **430,695 normalized financial observations**. The archival section/table index contains **86,961 chunks** backed by **85,742 unique 384-dimensional vectors**. The separate fixed-window generation contains **56,267 chunks**. [Data and provenance](docs/DATA.md)

```text
SEC EDGAR HTML and inline XBRL
  -> Checksummed filing snapshots -> Typed financial facts and source cells
  -> Versioned filing chunks     -> PostgreSQL full-text search + pgvector
Question -> LangGraph -> Typed financial selection and/or hybrid retrieval
         -> Decimal calculations and source-backed drafting
         -> Evidence and numeric verification -> Answer, clarification or abstention
```

The retrieval lanes use PostgreSQL full-text search and BGE cosine similarity, with reciprocal rank fusion over the eligible candidate scope. The repository contains exact and HNSW search plus a MiniLM reranking adapter. Exact search was retained after HNSW traded away top-10 overlap, and MiniLM reduced recall on the stronger focused hybrid pool. LangGraph bounds the workflow and dispatches typed tools. Source-linked narrative selection and deterministic financial calculations have distinct verification paths. [Architecture and engineering decisions](docs/ARCHITECTURE.md)

## Measured results

| Archived experiment | Result |
| --- | --- |
| End-to-end development, 100 cases | Strict correctness rose from 75% to 88% |
| Same development run | Numerical accuracy 93.9%, citation validity 100%, citation relevance 94.1% |
| Same development run | Correct abstention recall 95.5%, serial p95 latency 5.02 s |
| Scoped focused hybrid retrieval, eight evidence-bearing development cases | Recall@10 64.6%, Recall@100 100% |
| Historical exact-dense holdout, eight evidence-bearing questions | Recall@10 18.8% for section/table chunks and 12.5% for fixed windows |

The archived benchmarks predate the final workspace. Retrieval recall, numerical accuracy and citation relevance missed their respective targets. Development labels still await independent review, no fresh holdout has been scored, and none of the 150 FinanceBench cases were scored. The recorded site illustrates workflows from the verified local corpus. [Methods, denominators, and limitations](docs/EVALUATION.md)

## Run locally

Use Python **3.12.13**, uv **0.11.24**, and Node.js for the JavaScript checks. The first setup uses the public package index. Subsequent checks and the synthetic fixture use the local dependency cache.

```sh
uv sync --locked --extra app --no-offline
make ci-local
node --test tests/test_financial_presentation.cjs
```

In separate terminals:

```sh
make serve-api
make serve-ui
```

Open the [Streamlit workspace](http://127.0.0.1:8501) and select **Synthetic fixture** to exercise the application from a clean checkout. The real SEC workflow uses a hydrated local snapshot, and disclosure retrieval additionally requires the native PostgreSQL index and pinned encoder. See the [operations guide](docs/OPERATIONS.md) for the browser workspace, live research prerequisites, Compose and evaluation reproduction.

To preview the static demo, open `site/research/index.html` in a browser or serve the directory with `python3 -m http.server 8765 --bind 127.0.0.1 --directory site/research`.

## Repository

| Path | Contents |
| --- | --- |
| `src/cpai/` | SEC ingestion, provenance, retrieval, LangGraph, verification, API and UI |
| `migrations/`, `fixtures/`, `tests/` | PostgreSQL setup, synthetic financial fixtures and regression suites |
| `audits/`, `scripts/` | Evaluation, local setup and replay export |
| `site/research/` | Static research workspace, company and filing catalogs, and Engineering |
| `docs/` | Architecture, data, evaluation, installation and reproduction |

**Stack.** Python, Pydantic, LangGraph, FastAPI, Streamlit, PostgreSQL, pgvector, ONNX Runtime, llama.cpp, uv, pytest and Docker. The static site uses HTML, CSS and JavaScript.

**Licensing and attribution.** No license has been granted for the original cpai source. Third-party assets retain their own terms. The recorded data derives from public SEC EDGAR filings, with issuer attribution and source links in the demo. cpai is for informational research. [Third-party notices](NOTICE.md)
