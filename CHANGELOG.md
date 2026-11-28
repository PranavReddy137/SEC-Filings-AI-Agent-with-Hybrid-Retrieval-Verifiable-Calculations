# cpai changelog

## 0.1.0

- Completed the offline CLI and deterministic mock fixtures. Added typed query contracts and a transactional request-budget ledger with conservative handling of unknown usage.
- Built resumable, checksummed SEC ingestion, inline XBRL normalization, versioned snapshots, and source-linked financial fact selection. Added PostgreSQL migrations, read-only query roles, and snapshot activation, recovery, and idempotency checks.
- Accepted the FY2023–2025 corpus for 20 issuers with 240 original reports and one amendment, 430,695 normalized observations, and 3,373,197 source blocks. Accession-specific evidence anchored 429,286 of 430,244 value-bearing observations (99.78%).
- The recorded M1 acceptance matched 246 original and known-as-of comparisons across offline and PostgreSQL selection and passed 10 typed controls. All 138 distinct regression tests passed, including 19 PostgreSQL integration cases.

Source coverage varies by filing and metric. Unlinked amendments, conflicting concepts, and missing or incorporated-by-reference disclosures can produce typed gaps. The optional historical acceptance-date proxy approximates public availability. The reported coverage measures source anchoring. Retrieval quality and real model inference were outside this milestone.
