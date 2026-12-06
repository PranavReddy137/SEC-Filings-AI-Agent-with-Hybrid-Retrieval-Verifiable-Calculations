# cpai architecture

cpai keeps the source snapshot, retrieval index, query workflow and browser presentation separate. The API, Streamlit client and CLI expose the same signed-off financial and evidence contracts. The Pages edition reads saved projections of those contracts.

## Data and retrieval

1. The SEC pipeline checksums acquired metadata and HTML, normalizes inline XBRL and binds supported observations to their original cells. It stages a new snapshot before switching the active slot.
2. Section/table and fixed-window chunking retain accession, filing metadata, source offsets and parent context. Embedding identity includes model revision, chunk settings, corpus and text digest. The lexical and vector lanes use compatible metadata filters and share an index generation.
3. The lexical lane uses PostgreSQL FTS. The dense lane compares normalized 384-dimensional BGE vectors using cosine similarity in pgvector. Reciprocal rank fusion combines ranked lists with constant 60. The scoped research profile separates explicit issuer or period obligations before merging candidates. The MiniLM adapter supports an optional cross-encoder evaluation path.
4. Retrieved locators resolve to the archived HTML. Table evidence includes source-cell coordinates and can carry row or column context even when context lies outside the selected span.

## Query and verification

LangGraph executes a finite plan over resolved issuer, metric, fiscal period and filing cutoff. Typed read-only financial selection handles statement cells, original and known-as-of editions, and explicit gaps. The calculation tool uses Decimal inputs for ratios, growth and differences and checks denominator, unit, period and evidence compatibility. Each result carries its formula, operands and evidence identifiers.

Narrative and mixed routes use retrieval and bounded drafting over admitted passages. Verification checks accession, locator, exact source text, relevance and numeric derivation. Ambiguous queries request clarification. Incomplete evidence can yield a partial response or abstention. Free paraphrases remain limited by the support verifier.

The loopback API restricts hosts and cross-origin requests, caps inputs and uses a deadline for each isolated research worker. Local generation uses verified weights and a reservation ledger with request, token and wall-clock bounds. Traces describe observable stages, verification and timing. The static workspace loads same-origin saved data and links out to SEC filings on user action.

## Design decisions

| Decision | Reason and trade-off |
| --- | --- |
| Immutable source and versioned indexes | Source anchors survive rebuilds and staged imports. Raw and parsed caches require separate disk capacity. |
| Typed financial selection and exact arithmetic | Reproducible period, unit and vintage semantics with a bounded supported metric set. |
| PostgreSQL FTS and pgvector | Shared metadata filters and one local store for both retrieval lanes. Strict FTS performed poorly on natural-language phrasing in the dev comparison. |
| Exact dense default | HNSW was faster in the measured development comparison and produced lower top-10 overlap. |
| Focused scoped RRF | Per-issuer candidate generation improved development evidence coverage. MiniLM was weaker on that pool and stays available for ablation. |
| Deterministic assembly and constrained local drafting | Easier evidence verification and lower latency in the small local comparison. New disclosure topics still expose passage-selection gaps. |

[Data and provenance](DATA.md) · [Evaluation and measured trade-offs](EVALUATION.md) · [Operations](OPERATIONS.md)
