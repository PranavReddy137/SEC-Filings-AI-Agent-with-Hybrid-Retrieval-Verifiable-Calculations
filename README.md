# cpai

Evidence-grounded financial intelligence for public US corporate filings.

The v0.1.0 baseline ingests SEC filings and Company Facts, normalizes financial observations, and selects typed facts with accession-specific source evidence. It supports immutable snapshots, resumable ingestion, original-filing and known-as-of selection, and a local PostgreSQL backend. The query CLI also provides a separate offline mock demonstration using synthetic data.

The accepted FY2023–2025 corpus covers 20 issuers and 241 filings. Its saved acceptance results include 430,695 normalized observations, 246 matching offline and PostgreSQL vintage comparisons, and source anchors for 99.78% of value-bearing observations. See the [changelog](CHANGELOG.md) for denominators, test counts, and limitations.

## Offline verification

From the repository root with Python 3.12.13, uv 0.11.24, and the pinned environment already available locally:

```sh
mkdir -p .local
make test-foundation test-data test-sec check-foundation
uv run --offline --frozen cpai query --mode mock --text 'Show fixture revenue' --json
```

The synthetic fixtures are included. Reproducing the SEC acceptance requires a separate local filing cache and a PostgreSQL 16.16 runtime with pgvector 0.8.7. The application defaults to offline mock execution. Retrieval benchmarks and real model inference are outside this milestone.

[Architecture](docs/ARCHITECTURE.md) · [Financial data and provenance](docs/DATA.md) · [Development](docs/DEVELOPMENT.md)
