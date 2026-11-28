# cpai architecture diagrams

These views describe the proposed implementation. Each arrow has one owner and a validation gate.

## Data movement and trust boundaries

```mermaid
flowchart LR
    SEC["SEC public endpoints"] -->|approved identity and bounded fetch| Raw
    Fixtures["Synthetic fixtures"] --> Import
    subgraph Local["Local workspace"]
      Raw["Immutable raw bytes and manifest"] --> Import["Parse and validate staging generation"]
      Import --> Active["Postgres facts, source spans, FTS and vectors"]
      UI["Streamlit or CLI"] --> Q["Query service and bounded graph"]
      Q --> Tools["Typed read-only tools"]
      Tools --> Active
      Q --> Gate["Inference gateway and transactional ledger"]
      Gate --> Model["Mock or pinned local model"]
      Q --> V["Claim, citation and numeric verifier"]
      V --> Answer["Response and safe run events"]
      Answer --> Export["Reviewed export allowlist"]
    end
    Gate -. separately approved inference .-> Hosted["Single scoped hosted provider"]
    Export --> Static["Static replay assets"]
    Static -. reviewed publication .-> Pages["GitHub Pages"]
```

The acquisition path alone knows the declared SEC contact. Query tools receive a corpus reader. The static reader receives sanitized files. M1 verifies the snapshot boundary, M0/M3 the tool boundary, and M6 the export boundary.

## Request lifecycle

```mermaid
stateDiagram-v2
    [*] --> Resolve
    Resolve --> Clarify: ambiguity
    Resolve --> Route: scoped entity and dates
    Route --> Abstain: out of scope
    Route --> Gather: approved route
    Gather --> Assess: typed observations
    Assess --> Gather: one recovery within caps
    Assess --> Abstain: no usable support
    Assess --> Draft: sufficient or partial
    Draft --> Verify
    Verify --> Return: supported claims
    Verify --> Partial: subset supported
    Verify --> Abstain: all claims rejected
    Gather --> Failed: dependency or deadline
    Draft --> Failed: dependency or deadline
    Return --> [*]
    Partial --> [*]
    Abstain --> [*]
    Clarify --> [*]
    Failed --> [*]
```

Cancellation, deadline and exhausted limits are checked before every transition and dispatch. The response uses explicit terminal codes. M3 exercises the reachable outcomes and an attempted second recovery.

## Evidence lineage

```mermaid
flowchart TD
    Entity["CIK and fiscal calendar"] --> Filing["Accession and acceptance time"]
    Filing --> Doc["Snapshot and document digest"]
    Doc --> Span["Canonical text span or table cell"]
    Span --> Chunk["Versioned child and parent chunks"]
    Chunk --> Hit["Ranked candidate within index generation"]
    Filing --> Obs["XBRL observation and context"]
    Span --> Obs
    Obs --> Selection["Metric binding and vintage policy"]
    Selection --> Calc["Formula and operand IDs"]
    Hit --> Claim["Claim with admitted evidence"]
    Calc --> Claim
    Claim --> Check["Support verdict and display provenance"]
```

M1 must replay the raw-to-span and observation-to-cell links. M3 must reconstruct each numerical claim from its operands. Chunk IDs can change across experiments while gold evidence remains addressable.

## Runtime and release topology

```mermaid
flowchart LR
    Browser["Local browser"] -->|loopback| UI["cpai-ui"]
    UI --> API["cpai-api"]
    CLI["cpai CLI"] --> Service["Shared application service"]
    API --> Service
    Service --> DB["cpai-db and pgvector"]
    Service --> Ledger["Host-local reservation store"]
    Service --> Weights["Native or CPU weights"]
    Service --> Events["Private local trace store"]
    Eval["Offline evaluation runner"] --> Service
    Events --> Build["Sanitize, review, static build"]
    Build --> Bundle["Relative-path assets and replay JSON"]
    Bundle --> Viewer["Browser-only replay"]
```

A gated AWS rehearsal runs the CPU profile on a private, short-lived host. The visitor path begins at the static bundle. M5 validates local startup and M6 repeats navigation after stopping backend services.
