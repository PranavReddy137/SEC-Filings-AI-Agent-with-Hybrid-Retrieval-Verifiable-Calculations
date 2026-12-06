# cpai financial data pipeline

The accepted EDGAR snapshot covers 20 issuers, 240 original 10-K and 10-Q reports, and one 10-K amendment. Acquisition retains immutable, checksummed SEC metadata and original filing HTML. A filing edition is keyed by CIK and accession. Incremental stages reuse verified receipts and parsed objects.

## Source and normalization

The HTML parser retains visible narrative blocks and table cells, source line and column, row and column coordinates, and spans for merged cells. Inline XBRL normalization keeps the printed value, numeric transformation, exact decimal, units, fiscal window, taxonomy concept, dimensional qualifiers and the bound source cell. Company Facts supplies a corroborating comparison for eligible observations.

The metric map covers common consolidated US GAAP statement values, including revenue, net income, operating income, assets, liabilities, cash, operating cash flow, R&D, cost of revenue and gross profit. Fact selection separates instant balances, standalone durations and year-to-date durations. Conflicting assertions, reported nils, unsupported transforms and missing exact evidence have typed outcomes.

## Vintage and provenance

Original mode selects an identified filing edition. Known-as-of mode applies conservative historical availability and only admits explicitly supported amendments. A fact reference can be resolved back to the filing URL, accession, raw content digest, parsed block and original table cell. Source text can be verified without running a model.

PostgreSQL staging verifies an ordered per-filing inventory. An interrupted import can resume while the previous snapshot remains visible. Active real and synthetic slots are isolated.

## Verified corpus

| Issuers | Filings | Normalized observations | Parsed blocks |
|---:|---:|---:|---:|
| 2 | 16 | 16,444 | 178,022 |
| 5 | 60 | 131,193 | 1,062,843 |
| 10 | 121 | 197,519 | 1,609,073 |
| 20 | 241 | 430,695 | 3,373,197 |

The accepted corpus is `c672d5276428e63a7fb0b3189a414773f42ebd00ff246fd217b3681e6e636150`. Of 430,244 value-bearing observations, 429,286 have an accession-specific source anchor. The final PostgreSQL check matched 246 original and known-as-of comparisons for 123 independently sourced observations and passed ten typed controls. The 20-issuer snapshot references 921.7 MB of raw artifacts and 1.56 GB of parsed objects.

Sources are available through [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). The repository includes generated fixtures for offline testing. Original filings, SEC contact details and local state live outside version control.

## Recorded workspace catalog

The catalog projects 20 issuers, 241 filing entries and 1,440 selected-or-explicit-gap metric/filing combinations. It contains original-edition statement values and section metadata. Historical availability policies are exercised in the recorded research library. The snapshot's coverage is selected 10-K and 10-Q editions in FY2023–2025, including one 10-K amendment. Incorporated exhibits, image-only disclosures and unsupported inline XBRL transformations can leave gaps.

The research library contains 20 substantive records and six reliability examples. Financial records use the sealed snapshot. Saved-rank narrative records reuse stored candidate ranks and rerun bounded evidence selection and verification. Original filing links and source locations accompany the displayed evidence. [Third-party notices](../NOTICE.md)
