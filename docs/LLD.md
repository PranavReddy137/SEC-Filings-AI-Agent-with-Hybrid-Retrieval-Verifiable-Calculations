# cpai low-level design

Contract notation describes implementation targets. M0 creates only the types and adapters needed for its first test. Pydantic boundary models reject unknown fields. IDs are opaque typed strings or UUIDs, dates use ISO 8601, instants carry a timezone, Decimal values serialize as strings, and enums and payloads have an explicit schema version.

## Boundaries and typed contracts

| Boundary | Proposed contract | Invariants |
|---|---|---|
| Acquisition → data | `import_bundle(Manifest, LocalObjectStore) → IngestReport` with per-stage counts, digests, rejects and resume cursor. Separate `fetch_approved(FetchScope) → Manifest`. | Only the latter can request SEC transport. Each listed asset must pass size, digest, format and rights checks. |
| Parser → repository | `parse(ArtifactRef, ParserProfile) → ParsedDoc[Span, TableCell, Observation]`. `activate(ValidatedCorpus, ReadyIndex) → SnapshotRef`. | Source accessions survive every transform. The corpus membership and index must match. [Data dictionary](DATA.md) |
| Resolution → routing | `resolve(QueryIn, SessionContext, SnapshotRef) → ResolvedScope \| Choices \| Unsupported`. Scope includes CIKs, requested fiscal windows, cutoff, vintage and metric definitions. | Unknown issuer/date or material ambiguity stops before inference. Explicit user changes override inherited scope. |
| Service → gateway | `invoke(ModelTask, InputEnvelope, RunLimits, CancelSignal) → ModelResult \| TypedFailure`. Discriminated tasks embed/rerank/generate/judge. Result carries revision, typed payload, usage, cost-status, latency and attempt ID. | Task-specific local/mock adapters and optional single hosted adapter. Same gateway enforces scope, deadlines and token bounds. Only a hosted adapter receives an approved transport. |
| Retrieval → tools | `retrieve(SearchArgs, Scope, SnapshotRef) → RankedEvidence[]`. Each hit carries chunk ID, span slices, source ID, lane rank/score, fusion rank/score and optional rerank score. | Return at most k, expose ties deterministically, recheck scope and snapshot when resolving IDs. |
| Tools → graph | `ToolResult[T] = Ok(value:T, evidence_ids, cost, elapsed_ms) \| Failure(code,retryable,safe_detail)`. Server injects reader, scope, clock and remaining budgets. | Model cannot construct a reader, widen scope or register capabilities. Every dispatch increments the tool counter including rejected attempts. |
| Draft → verifier | `ClaimDraft(id,kind,text,evidence_ids,calc_id?,subject,period)`. `verify(draft,AdmittedEvidence,CalcResults) → ClaimCheck[]` containing support status, reason code and matched source IDs. | No unverified prose bypasses this boundary. Public answer is rendered from accepted atomic claims and typed omissions. |
| Service → clients | `QueryOut(run_id,request_id,status,route,scope,corpus_id,index_id,provider_mode,claims[],sources[],calculations[],chart?,omissions[],choices[],usage,timings)`. | Status is answered, partial, clarify, abstained, failed or cancelled. Include cutoffs, units, data kind and revisions. A failed verification never becomes an ordinary answer. |
| Run sink → replay | `append(RunId, seq, EventV1)` and `export(CompletedRun, ReviewManifest) → ReplayV1 \| Ineligible`. | Monotonic sequence, private session authorization, explicit allowlist plus content review. |

## Shared evidence types

The shared evidence types keep the database, API and evaluation grader aligned.

| Value type | Required fields |
|---|---|
| `PeriodRef` | issuer CIK, instant or duration, actual start when duration, end, reported FY/FP, calendar basis. |
| `FactRef` | observation ID, metric/map version, accession, PeriodRef, context signature, exact Decimal, unit/currency, reported precision, source span ID and edition policy. |
| `CitationRef` | corpus and document digest, accession, item, source URL, ordered raw-source locators and canonical text offsets, excerpt digest, matched claim IDs. |
| `CalcResult` | formula ID/version, keyed input references, normalized units, exact result, display precision/rounding, known gaps and underlying CitationRefs. |
| `Usage` | mode, counts by task/attempt, input/output/reasoning tokens where observable, reservation, computed cost, vendor-confirmed amount if available, status and currency. Use null for unavailable measurements. |

## Retrieval design and starting settings

1. Pin the serving pair and build one allowed filing set from CIK, fiscal window, as-of cutoff, form and amendment policy. When a question concerns a comparative disclosure in another year's filing, the resolver admits that specific edition with its reason. Use identical membership filters in both retrieval lanes and before parent expansion. Apply text filters as parameterized terms.
2. Fixed baseline uses tokenizer-aligned windows of 256 tokens and overlap 32. The section-aware candidate recurses from item to heading to paragraph, targets 256–384 tokens, and overlaps at paragraph boundaries. Keep the full embedding input within the pinned encoder limit including headers. Child retrieval optionally expands to neighboring spans in a parent section subject to the same context budget. For long tables split by rows and repeat title/unit/date headers with explicit header references. Preserve caption/row/column coordinates; skip irrecoverable headers with reason. Keep one raw source span for repeated page material.
3. Sparse baseline uses PostgreSQL English `websearch_to_tsquery` and `ts_rank_cd`, weighted heading/body and GIN. Keep identifiers, fiscal labels and aliases available as metadata. Call it PostgreSQL FTS. Dense baseline uses a pinned small English encoder, normalized vectors and cosine similarity. Candidate BGE-small-en-v1.5 outputs 384 dimensions. Record query instruction, tokenizer settings and truncation counts. Offline model loads use local paths, known hashes and network-disabled settings. [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)
4. Fetch top 40 per lane, deterministic ties on chunk ID. Fuse distinct chunk IDs by sum of `1/(60 + rank)` over available lanes, ranks starting at 1. Rerank at most 24 fused candidates with a pinned MiniLM cross-encoder, batch 16, explicit pair truncation that preserves the question and source headers. Record raw logits/ranks. No universal confidence threshold from logits. Keep independent dense/sparse/fused/reranked outputs for evaluation. [MiniLM model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
5. Return the top 10 for evaluation. For generation admit at most six evidence blocks and 2,400 evidence tokens, further reduced by the model context limit. Deduplicate overlapping source intervals, prefer independent documents for comparisons, reserve space for each requested comparison leg, and flag missing legs. Log context-admission scores and coverage separately from retrieval recall. Optional decomposition produces at most two scoped subquestions with shared limits, followed by deduplication. Implement only after frozen single-query baselines. HNSW adoption requires a filtered-vs-exact recall and latency measurement. [pgvector filtering behavior](https://github.com/pgvector/pgvector)

## Agent state, transitions and budgets

`QueryState` carries run/request/session IDs, snapshot, resolved scope, route, remaining deadline/counters, evidence references, calculation IDs, claim drafts, checks and terminal reason. Keep transient question/prompt material in memory. Persist only approved events and bounded validated context. No arbitrary tool transcript becomes input to the next turn. LangGraph defines nodes and conditional edges; a plain Python dispatcher owns authorization and arithmetic. [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

| Transition | Successful edge | Refusal or recovery |
|---|---|---|
| Validate → resolve | Resolve known entity/metric/date aliases, inherit unambiguous context | Invalid schema/oversize → error. Conflict → clarify with specific options. |
| Resolve → route | Deterministic intent rules for numeric, text, mixed, comparison, unsupported. Optional constrained classifier only for unresolved supported intent, counted as inference. | No route capability for trading or exact forecasts. If intent remains unclear ask for clarification. |
| Route → gather | Server chooses typed tool plan. Gather one or more admitted sources per obligation (e.g. each issuer's risk item). | Missing fact yields typed reason. One scoped recovery can widen lexical terms or try the other supported retrieval formulation. It cannot change dates, currency or provider. |
| Assess → draft | Numeric obligations require verified inputs. Qualitative obligations require matched spans in scope. Draft structured claims using evidence IDs. | None satisfied → abstain. Some satisfied → draft supported subset and list gaps. Malformed model output can use the single remaining recovery for schema repair. |
| Draft → verify → render | Numeric verifier reexecutes formula and display rounding, text verifier matches assertion to source. Render verified claims, citations and omission fields. | Drop rejected claims and mark partial. All rejected → abstain with reason. Policy violation → blocked event. Dependency unavailable → typed failure. |
| Any active node → terminate | Deadline/cancel, counters exhausted or dependency error closes run and releases local resources | Preserve already dispatched reservations until reconciled. A model switch requires a new explicit configuration/run. |

Initial hard software maxima per standard query are 2 issuers, 5 fiscal years, 2,000 input characters, 64 KiB request body, 12 graph transitions, 8 tool dispatches including verification/chart, one shared recovery, at most two generation/classification attempts total, and 30 s wall clock. Each model call has its own timeout within the remaining deadline. Context (prompt plus evidence) ≤4,096 input tokens and output ≤512 per generation attempt, clamped to the model window and approval. Retrieval embedding/reranking have separate batch and token caps. Every inference kind including retries and judges counts against its approved request pool; authorize each separately. Higher caps require configuration review and renewed approval where applicable. Graph stops before dispatch when any bound would be exceeded. Comparison computes over preselected operands and traceable calculation helpers. It cannot recursively invoke a tool graph. Local generation concurrency starts at one.

## Tool registry

| Tool | Input → output | Capability checks |
|---|---|---|
| `search_filings` | terms, CIKs, PeriodRefs, form/item, k 1–10 → RankedEvidence[] | Intersect with resolved scope and frozen snapshot. Refuse arbitrary URLs, filters or operators. |
| `query_financials` | allowlisted metric IDs, CIKs, PeriodRefs, vintage → selected FactRefs or typed gaps | Fixed parameterized SQL template ID, read-only view/role, row cap 100, 2 s statement timeout. Each FactRef includes source edition and canonical unit. |
| `calculate_metrics` | FormulaId/version, 1–10 keyed groups of ordered FactRef or verified CalcRef IDs, output-unit enum → keyed CalcResult or gap per group | Rehydrate known run-scoped operands. Validate units, sign policy, overlap and denominator for each group. Store exact intermediate decimal and display result. No expression evaluator. |
| `compare_companies` | ordered entities/periods, compatible FactRefs or CalcRefs, alignment enum → rows, comparison or gap | Use known definitions and actual dates. Refuse a missing comparison leg or return a labeled single-leg partial. |
| `verify_citations` | atomic drafts and run-scoped evidence IDs → ClaimCheck[] | Validate accession, span offsets/digest, item, issuer, time, unit, evidence relevance and claim support. A retrieved ID alone cannot pass. |
| `generate_chart` | verified row IDs, chart type and whitelisted axis fields → typed chart series with labels/table | Render dates/Decimal values from verified rows. No model-provided HTML, script, URLs or derived numbers. |

**Worked route.** For two issuers over three fiscal years, one typed financial query requests two metrics across six issuer-period groups (12 expected facts). One calculation dispatch evaluates six pairs, one comparison dispatch aligns rows, one verification dispatch checks the claims, and an optional fifth dispatch builds the chart. Each row retains its operand IDs and its own failure status. This fits the eight-dispatch cap even when the request needs a scoped search for explanatory text. An independently answerable clause may proceed when an accompanying clause asks for an unavailable action. The dispatcher never grants a capability for the rejected clause.

**Qualitative support.** Start with verbatim extractive statements or narrow templates bound to a checked span. Establish attribution, subject, date, negation, modality and statement type (a disclosed possibility cannot support an actual event). Multi-source summaries split into atomic statements with support per issuer. Permit paraphrase only when a validated support rule can establish it or an explicitly evaluated entailment check passes the preregistered threshold. Otherwise quote the supporting clause or abstain. Record method and reason. Evaluate this conservatism through citation precision, completeness and answer coverage on labeled hard negatives.

## HTTP, session and CLI behavior

| Surface | Semantics |
|---|---|
| `GET /healthz` and `GET /readyz` | Liveness is process-only. Readiness depends on mode, schema, matching active snapshot and actual local assets. Return safe error codes and distinguish fixture readiness. |
| `POST /v1/sessions` | Create local ephemeral session binding. UI backend keeps it in per-browser session memory. Use server-issued, high-entropy handles, compare securely and expire after 30 min idle. Bind origin/host to configured loopback/private service boundary. No cross-session lookup. |
| `POST /v1/queries` | Synchronous JSON in and out. Request includes text, optional CIK/date scope and client request UUID. Server creates run ID, returns correlation ID on every result. Unique (session,client request UUID) plus payload hash deduplicates repeat requests. In progress → 409, changed payload → 409, completed duplicate returns saved result inside TTL. Unknown outcome after crash fails conservatively. |
| `POST /v1/queries/{request_id}/cancel` | Session-bound cooperative cancellation during synchronous request from a separate UI/CLI connection. Interrupt local DB statements/model workers where supported. Stop further dispatch after deadline/disconnect. Late results cannot change a terminal answer. |
| `GET /v1/runs/{id}/events` | Session binding required, bounded page and safe fields. Deny unknown/foreign runs equivalently. Never authorize by run ID alone. Session state contains at most 3 resolved turns or 1,000 tokens of validated context, no raw prior model instructions. |
| Errors | Typed envelope includes schema, request ID, stable code, retryability, safe message. 422 invalid input, 413 oversize, 429 local saturation, 503 unavailable dependency, 504 deadline. Clarifications, evidence-limited answers and abstentions are successful domain responses. |
| CLI | Shared use cases for `cpai ingest`, `query`, `eval`, `trace export` and `demo`. Human and machine-readable output. Operational failure returns nonzero. A domain abstention is a completed query. Acquisition/live benchmark commands have separate preflight. |

M3 snapshots OpenAPI and validates CLI/UI/API parity, unknown JSON fields, idempotency, run ownership, stale context, unused/invalid IDs, malformed/late outputs, cancellation, partial answers and all terminal statuses. Full generated API docs ship at M5.

## M1C implementation

The SEC boundary has two explicit phases. An allowlisted metadata batch feeds an offline plan containing exact primary-document URLs and a digest. The approved primary batch must match that digest before any request. A single private cache lock coordinates both phases and persists attempts and retry timing. Local raw and parsed objects use the existing content-addressed atomic write helper.

Real observations and document receipts reuse the PostgreSQL corpus, issuer, staging and sealing invariants. A separate SEC active pointer preserves fixture access. Only the approved writer functions can stage or activate SEC rows. Active views expose pinned inventory and facts. The PostgreSQL reader verifies the Decimal and full fact record against the digest-checked local parse, then uses the raw filing and source block to select evidence. Historical availability and comparative edition selection remain explicit. [M1C data operations](DATA.md#m1c-sec-pilot)

M1D passes the requested metric explicitly to PostgreSQL fact verification. The database query uses that metric even when the local parse contains no matching observations, so an unexpected database row fails parity. Source-kind slots are checked independently. Normalization v2 requires XBRL instance measure elements and reuses the pinned HTML source block representation. [Recorded acceptance results](../CHANGELOG.md)
