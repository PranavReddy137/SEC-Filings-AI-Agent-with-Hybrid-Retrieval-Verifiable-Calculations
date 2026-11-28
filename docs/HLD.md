# cpai high-level design

**Decision.** Build a Python modular monolith with two entry points, FastAPI and a CLI. Both call the same query service. Streamlit handles local interaction. PostgreSQL stores structured facts, text search and vectors together so filters, versions and evidence joins stay consistent. A bounded LangGraph coordinates plain Python tools. A generation model proposes claims. The verifier controls what reaches the user.

## System boundaries

| Component | Responsibility and boundary | Evidence of value |
|---|---|---|
| Acquisition and parser | Separate offline import from the gated SEC fetch command. Snapshot HTML, Company Facts and submissions, recover tables and text anchors, validate before activation. | M1 identical imports leave the same active corpus and evidence IDs. |
| Corpus and fact repository | SQLAlchemy/Alembic, PostgreSQL + pgvector, immutable evidence, small versioned metric dictionary. Serve parameterized queries under a reader role. | M1 records annual/quarterly, point-in-time and conflicting contexts. M3 refuses unsafe tool arguments. |
| Retrieval | Same issuer/period/corpus restrictions in PostgreSQL FTS and exact cosine search. Fuse ranks, rerank bounded candidates and assemble diverse cited spans. | M2 compares quality, latency, memory and lost evidence under equal context budgets. |
| Agent and tools | LangGraph controls finite state transitions. Business functions resolve intent, return typed observations and verify claims. Only server code grants capabilities. | M3 handles mixed queries and fails safely at every state boundary. |
| Inference and accounting | Inject one gateway for embeddings, reranking, generation and optional judges. Mock runs are deterministic. Local inference uses pinned, prehydrated weights. Hosted work requires explicit approval, scope and price limits. | M0 blocks outbound and over-budget calls. M3 exercises actual local inference. |
| Presentation | FastAPI returns the final verified response synchronously. Streamlit calls it server-side, keeping per-user state isolated. CLI and UI render the same unit and source definitions. | M3 same question through both paths yields equivalent evidence; M5 checks accessibility. |
| Evaluation and telemetry | One custom Python harness consumes the public service/CLI plus component adapters. Local typed events correlate ranks, evidence, costs and outcomes. Evaluation labels are unreachable by the runtime. | M4 replays case/config hashes and reports errors with denominators. |
| Static release | A one-way exporter reads eligible completed runs. A separate static build consumes only allowlisted reviewed files and bundled assets. | M6 replays all twenty with API, database and cloud off. |

## End-to-end flows

1. **Build a snapshot.** Import raw artifacts into a content-addressed workspace store. Parse them under a pinned transform, stage facts/spans, validate join coverage and atomically activate a corpus manifest. Build lexical/vectors against that snapshot, validate row counts, then activate an index generation. A query pins both identifiers for its entire lifetime.
2. **Answer a research question.** Resolve entity, time window and cutoff. Route to text, facts or both. Retrieve scoped evidence, calculate typed operands, assemble a claim draft, check each claim against admitted spans and calculations, render supported content and indicate omissions. Session context stores only the validated resolution and IDs.
3. **Measure and replay.** Run isolated eval cases against a fixed snapshot and config. Keep raw sanitized case outputs and generate aggregate comparisons locally. Select showcase questions separately, record real executions on a pinned corpus, export a minimal public schema and build static assets.
4. **Recover.** Interrupted imports resume at verified stages. A failed index build leaves the old index active. Query timeouts end the graph and preserve conservative reservations. A failed export produces no published replay. The query service does not resume a paid dispatch automatically.

## Dependency and resource decisions

- Target Python 3.12 with a project lock and a tested 3.11 fallback if ARM dependency resolution demands it. Pydantic for boundary validation, SQLAlchemy/Alembic for persistence, psycopg for Postgres, lxml with external resource loading disabled for HTML, Sentence Transformers/PyTorch for local retrieval, LangGraph for graph transitions. M0 pins compatible releases and records resolution on ARM64. Add a dependency only with its first consumer.
- Start with a synchronous API, one API worker and one loaded copy per inference model. A single local inference slot avoids two workers duplicating unified memory. Queued requests have a deadline. CPU Compose is portable. Native macOS MPS can accelerate retrieval where supported. Candidate generation path is a pinned 1–3B instruct GGUF via a local CPU/Metal binding, preloaded by filesystem path. Test structured output, context length, license, RAM, duration and install compatibility before selection. MLX/Ollama is an explicit alternative if that pilot fails; a model server may never auto-pull. A 7–8B comparison requires headroom and separate resource review.
- One PostgreSQL instance avoids synchronizing two retrieval services. Use B-tree entity/period indexes, GIN text search, exact vector retrieval first. HNSW stays behind a measured switch. A small transactional SQLite file on the local filesystem provides the budget ledger even before PostgreSQL starts. One host owns this ledger. [pgvector reference](https://github.com/pgvector/pgvector)
- Target ~4 GB/4 cores for the Docker portion. Leave weights native or use a separately measured CPU profile. Start at embedding batch 32, rerank 16, local evaluation concurrency 2, serialize generator calls. Measure peak process/VM memory, swap pressure, wall time and incremental disk per filing and per 1,000 chunks. Extrapolate from 2 to 5 issuers before the full corpus. Pause before predicted >30 min sustained compute, >2 GB per download or >10 GB incremental disk. Recheck free space against ~60 GB desired headroom.
- No queue service, Redis, separate vector DB or distributed tracing backend on the initial path. Content hashes already cache expensive transforms. Revisit caching only if M5 shows a reproducible bottleneck. Model deployment, CI and publishing have independent trust boundaries. [Decision records](decisions/ADRS.md)

## Sizing the first real run

Qwen2.5-1.5B-Instruct Q4_K_M through a local llama.cpp binding is one candidate for the M3 pilot. The publisher lists that GGUF at about 1.12 GB. Preflight the exact artifact, digest, license, binding and total dependency footprint before acquisition. File size alone cannot predict peak unified memory because the context cache, scratch space, retrieval weights, database and UI also consume memory. Start with one model-backed query, then run the four M3 tasks sequentially and record schema failures and peak memory. Select a serving model based on measured evidence coverage, answer correctness, latency and memory. The same gateway and evaluation cases support a stronger local candidate or a separately approved hosted candidate. [Publisher artifact inventory](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/main)

For index sizing, 100,000 unique 384-dimensional float32 vectors require 153.6 MB of vector payload before database rows, text, indexes, WAL and any overlapping rebuild generation. This is a worked estimate. Measure bytes per parsed filing and per chunk on the two-issuer pilot, include room for the old and new indexes, then project the next batch. If the projected resource envelope exceeds an owner gate, reduce the trial or request a bounded decision before the run.

## Design references

[Architecture diagrams](ARCHITECTURE.md) · [Contracts and orchestration](LLD.md) · [Data design](DATA.md) · [Security and operations](OPERATIONS.md) · [Evaluation](EVALUATION.md)
