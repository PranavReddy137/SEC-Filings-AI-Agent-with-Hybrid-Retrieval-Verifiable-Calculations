"use strict";

// Native buttons provide the interaction layer. SVG connectors follow the
// rendered button bounds so zoom, font size and wrapping can change freely.
const components = {
  edgar: {
    title: "SEC EDGAR acquisition",
    short: "Submissions · Company Facts · filing HTML",
    input: "A list of companies and filing periods approved for collection.",
    output: "Original annual and quarterly filings, company facts, and filing dates.",
    detail: "cpai collects its source material from the SEC’s public filing system, EDGAR. It checks that each response is the expected document type and limits request timing and retries. Subsequent research runs read from the local copy. This keeps the source material stable across runs and avoids a new network request for every question.",
    technologies: "SEC EDGAR · Company Facts · 10-K and 10-Q",
    files: ["src/cpai/sec/acquire.py"],
  },
  cache: {
    title: "Verified source cache",
    short: "Immutable assets and corpus manifest",
    input: "The original documents, their URLs, and the list of filings in the collection.",
    output: "A versioned collection with a checksum for each source artifact.",
    detail: "The cache records a fingerprint of each file’s contents. Before a new collection can replace the active one, cpai checks the files and confirms that every expected filing is present. This lets later answers refer back to the same source and keeps the last complete collection available if a refresh fails.",
    technologies: "Content-addressed storage · Corpus manifests · Checksums",
    files: ["src/cpai/sec/acquire.py", "src/cpai/sec/corpus.py"],
  },
  parse: {
    title: "HTML and inline XBRL parsing",
    short: "Filing blocks, tables and fact contexts",
    input: "Verified filing HTML and the SEC’s company facts.",
    output: "Readable sections and table cells alongside structured financial facts.",
    detail: "The parser reads the parts of a filing that people see and the tagged figures embedded in it. It keeps section names and table coordinates, along with each figure’s dates, currency, scale, and reporting scope. Keeping both views allows cpai to select a value by its accounting context and show the reader where it appeared.",
    technologies: "HTML parsing · Inline XBRL · Source coordinates",
    files: ["src/cpai/sec/html.py", "src/cpai/sec/facts.py"],
  },
  normalize: {
    title: "Normalize and anchor facts",
    short: "Fiscal windows · exact source cells",
    input: "Parsed financial facts and the tables in which they were reported.",
    output: "Comparable observations linked to the filing and, where available, the original statement cell.",
    detail: "cpai identifies the period and reporting scope of each figure before using it. A year-to-date amount, for example, stays separate from a standalone quarter. The system retains the specific table cell when it can match the value to its source. If a required value is missing, conflicting, or unanchored, that can remain an explicit gap rather than becoming an input to a calculation.",
    technologies: "Fiscal period normalization · Statement-cell anchoring",
    files: ["src/cpai/sec/facts.py", "src/cpai/sec/corpus.py"],
  },
  facts: {
    title: "Financial snapshots",
    short: "Local selector · PostgreSQL storage",
    input: "A verified filing collection with normalized financial facts and cell references.",
    output: "Locally selectable financial data and a PostgreSQL copy used for storage and comparison checks.",
    detail: "The workspace reads financial observations from cached filing documents. A PostgreSQL representation lets the project verify that its database selection agrees with the file-based results. Testing covered 246 selections from 123 audited source cells, including both original filings and information known as of a chosen date.",
    technologies: "Cached filing selector · PostgreSQL · Point-in-time selection",
    files: ["src/cpai/sec/corpus.py", "src/cpai/sec/postgres.py", "migrations/005_cpai_sec_expansion.sql"],
  },
  chunk: {
    title: "Build source-linked chunks",
    short: "Section/table-aware and fixed windows",
    input: "Filing sections, tables, and their original locations.",
    output: "Searchable passages with references back to the text or table that produced them.",
    detail: "Splitting a long filing gives search a manageable set of passages to rank. One approach preserves section and table structure. A second divides text into fixed-size windows and gives the evaluation a baseline. The accepted section and table version contains 86,961 passages. The workspace’s scoped search uses the fixed version with 56,267 passages.",
    technologies: "Section-aware chunking · Fixed windows · Source spans",
    files: ["src/cpai/retrieval/chunks.py", "src/cpai/retrieval/store.py"],
  },
  embed: {
    title: "BGE-small embeddings",
    short: "384 dimensions · CPU ONNX",
    input: "A filing passage or query and a fixed version of the text encoder.",
    output: "A reusable vector that search can compare with other passages or questions.",
    detail: "The encoder converts text into a numerical representation so related language can match even when words differ. Reusing results for identical content and encoder settings avoids repeated work. In the 96-chunk batch-8 pilot, four-thread CPU ONNX reached 46.1 chunks/s at 1.91 GB peak RSS. The tested Core ML profile reached 7.0 chunks/s at 9.97 GB.",
    technologies: "BGE-small · 384 dimensions · ONNX Runtime on CPU",
    files: ["src/cpai/retrieval/model.py", "src/cpai/retrieval/store.py"],
  },
  index: {
    title: "PostgreSQL search indices",
    short: "Full-text search · pgvector",
    input: "Searchable filing text, numerical representations, and filing metadata.",
    output: "Versioned keyword and semantic indexes that can be limited to eligible filings.",
    detail: "PostgreSQL stores the text and vectors used by the two types of search. It keeps the filing and reporting period with each passage so cpai can restrict a query before ranking the results. Storage supports exact and HNSW vector search. The workspace uses exact search against the fixed-window index for eligible filing accessions.",
    technologies: "PostgreSQL full-text search · pgvector · Exact search · HNSW support",
    files: ["src/cpai/retrieval/postgres.py", "migrations/009_cpai_retrieval_hybrid.sql", "migrations/010_cpai_scoped_retrieval.sql"],
  },
  request: {
    title: "Local workspace and API",
    short: "Question · filing cutoff · edition",
    input: "A question, filing cutoff, and filing edition from the local workspace.",
    output: "A validated request and a trace ID for the research worker.",
    detail: "The API checks input and request limits before the local worker runs. The cutoff defines which filings could have been available when answering, and the edition controls how revisions are treated. The offline showcase uses saved results and opens without this API.",
    technologies: "FastAPI · Loopback service · Request validation",
    files: ["src/cpai/api.py", "src/cpai/application.py"],
  },
  resolve: {
    title: "Resolve scope and obligations",
    short: "LangGraph · issuer · period · intent",
    input: "The question, the filing cutoff, and the available filings.",
    output: "A financial, disclosure, or combined route, with the evidence each part of the question needs.",
    detail: "This step identifies the company, period, and type of answer requested. If a key detail is missing, cpai asks for clarification before dispatching tools. LangGraph coordinates the workflow so the steps taken depend on what the question actually requires.",
    technologies: "LangGraph · Query routing · Research obligations",
    files: ["src/cpai/agent/routing.py", "src/cpai/agent/harness.py"],
  },
  financial: {
    title: "Financial selection and math",
    short: "Statement cells · Decimal operands",
    input: "The requested companies, periods, metrics, and eligible filing editions.",
    output: "Source-linked values and any comparison, margin, or growth calculation requested.",
    detail: "The system looks up the reporting period and selects figures from the eligible statements. It calculates results with decimal arithmetic and retains the source cells for each input. This makes the reported value, signed change, and calculation independently inspectable. Missing observations and invalid denominators remain visible as gaps.",
    technologies: "Typed financial queries · Python Decimal · Statement-cell citations",
    files: ["src/cpai/agent/research.py", "src/cpai/sec/corpus.py"],
  },
  retrieve: {
    title: "Scoped hybrid retrieval",
    short: "Accession filters · lexical and dense RRF",
    input: "A disclosure question and the filings that match its scope.",
    output: "Ranked filing passages for the evidence review step.",
    detail: "cpai searches for both matching words and related meaning within the eligible filings. It combines the two rankings so passages can surface through either approach. Scoped development Recall@10 reached 64.6%, below the 90% target. Testing with MiniLM was a separate experiment.",
    technologies: "BGE-small · PostgreSQL full-text search · pgvector · Reciprocal rank fusion · Experimental MiniLM",
    files: ["src/cpai/agent/research.py", "src/cpai/retrieval/search.py", "src/cpai/retrieval/postgres.py"],
  },
  assess: {
    title: "Assess evidence coverage",
    short: "Obligations · one bounded recovery pass",
    input: "Selected financial data, ranked passages, and the parts of the question that need support.",
    output: "Candidate evidence and a record of any gaps.",
    detail: "The system compares the evidence it has with the question’s requirements. When an eligible filing warrants another look, it can search within the existing scope once more. If there is no eligible disclosure evidence to prepare, the workflow proceeds to verification with what it has. Limiting recovery keeps the work bounded and makes missing evidence visible.",
    technologies: "Evidence coverage · One scoped recovery pass",
    files: ["src/cpai/agent/harness.py", "src/cpai/agent/research.py"],
  },
  draft: {
    title: "Select supported propositions",
    short: "When eligible disclosure candidates exist",
    input: "Eligible passages associated with the question’s disclosure requirements.",
    output: "Proposed findings that still need to pass source verification.",
    detail: "By default, cpai uses deterministic rules to select relevant filing evidence. An optional, separately approved local model can draft findings from a limited set of passages. Both paths must pass the same verification. A financial lookup or calculation can proceed directly to verification without this step.",
    technologies: "Deterministic selection · Optional local model · Budget limits",
    files: ["src/cpai/agent/generation.py", "src/cpai/agent/wording.py", "src/cpai/budget.py"],
  },
  verify: {
    title: "Verify and compose the answer",
    short: "Recompute math · resolve citations · assess gaps",
    input: "Selected figures, calculation inputs, and proposed findings.",
    output: "An answer with source references and an explicit status for any unsupported part.",
    detail: "cpai checks that a citation points to the relevant filing and confirms the source span or statement cell. It also recomputes financial results from the inputs. The final response includes what can be supported and identifies missing pieces. When the available evidence cannot answer the question, the result shows that limit instead of filling the gap.",
    technologies: "Claim and citation verification · Decimal recomputation · Partial answers and abstention",
    files: ["src/cpai/agent/verification.py", "src/cpai/agent/answer.py", "src/cpai/agent/harness.py"],
  },
  response: {
    title: "Local answer and trace",
    short: "API response · evidence panels · tool events",
    input: "The verified answer and the events recorded while producing it.",
    output: "A local API response with source links, results, and an optional execution breakdown.",
    detail: "The workspace puts the finding and its evidence first. Readers can then see which steps ran, their outcomes, and the observed timing. The trace contains execution events and evidence references. This helps a reader investigate a partial result and understand which parts of the process were used.",
    technologies: "Typed API response · Source inspection · Structured execution trace",
    files: ["src/cpai/application.py", "src/cpai/workspace.py", "src/cpai/agent/harness.py"],
  },
  replay: {
    title: "Offline replay export",
    short: "Saved answers · no runtime inference",
    input: "Saved research executions and their evidence references.",
    output: "An offline showcase with 20 substantive questions and six reliability examples.",
    detail: "The recorded edition packages selected real results so the same questions, conclusions, and citations can be explored without starting the API or database. It labels results as recorded and keeps execution data available for inspection. This provides a stable demonstration without inference cost or changes to the underlying runs.",
    technologies: "Static export · Saved executions · Offline assets",
    files: ["scripts/cpai-workspace.py", "site/research/workspace.js"],
  },
};

const graphs = {
  ingestion: {
    rows: [
      [["edgar", "core"]], [["cache", "core"]], [["parse", "core"]],
      [["normalize", "facts"], ["chunk", "index"]],
      [["facts", "facts"], ["embed", "index"]], [["index", "index"]],
    ],
    edges: [
      ["edgar", "cache"], ["cache", "parse"], ["parse", "normalize"], ["parse", "chunk"],
      ["normalize", "facts"], ["chunk", "embed"], ["embed", "index"],
    ],
  },
  execution: {
    rows: [
      [["request", "core"]], [["resolve", "core"]],
      [["financial", "facts"], ["retrieve", "index"]], [["assess", "core"]],
      [["draft", "core"]], [["verify", "core"]], [["response", "facts"], ["replay", "index"]],
    ],
    edges: [
      ["request", "resolve"], ["resolve", "financial"], ["resolve", "retrieve"],
      ["financial", "assess"], ["retrieve", "assess"], ["assess", "draft"], ["draft", "verify"],
      ["assess", "verify", true], ["verify", "response"], ["verify", "replay"],
    ],
  },
};

function add(parent, tag, text, className) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (className) element.className = className;
  parent.append(element);
  return element;
}

function vector(parent, tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  parent.append(element);
  return element;
}

function buildDiagram(id, graph) {
  const root = document.getElementById(id);
  const frame = add(root, "div", null, "diagram-workspace");
  const diagram = add(frame, "div", null, "diagram");
  const wires = vector(diagram, "svg", {class: "diagram-wires", "aria-hidden": "true"});
  const marker = vector(vector(wires, "defs", {}), "marker", {
    id: id + "-arrow", viewBox: "0 0 8 8", markerWidth: 7, markerHeight: 7,
    refX: 7, refY: 4, orient: "auto",
  });
  vector(marker, "path", {d: "M0 0L8 4L0 8Z"});
  const lines = vector(wires, "g", {});
  const inspector = add(frame, "section", null, "diagram-inspector");
  inspector.id = id + "-inspector";
  inspector.tabIndex = -1;
  const heading = add(inspector, "h3");
  heading.id = id + "-component-title";
  inspector.setAttribute("aria-labelledby", heading.id);
  const info = add(inspector, "dl");
  const buttons = new Map();
  let selected = graph.rows[0][0][0];
  let visible = "";

  function inspect(key) {
    if (key === visible) return;
    visible = key;
    const data = components[key];
    heading.textContent = data.title;
    info.replaceChildren();
    for (const [label, text] of [
      ["What it receives", data.input], ["What it produces", data.output], ["How it works and why", data.detail],
      ["Technologies and implementation", data.technologies],
    ]) {
      add(info, "dt", label);
      add(info, "dd", text);
    }
    add(info, "dt", "Repository source");
    const sources = add(info, "dd");
    const list = add(sources, "ul", null, "source-list");
    const checkoutPreview = location.protocol === "file:" &&
      location.pathname.endsWith("/.local/cpai-final/preview/engineering.html");
    for (const file of data.files) {
      const item = add(list, "li");
      if (checkoutPreview) {
        add(add(item, "a"), "code", file).parentElement.href = "../../../" + file;
      } else add(item, "code", file);
    }
  }

  for (const row of graph.rows) {
    const group = add(diagram, "div", null, "diagram-row");
    for (const [key, lane] of row) {
      const component = components[key];
      const button = add(group, "button", null, "diagram-node");
      button.type = "button";
      button.dataset.lane = lane;
      button.dataset.component = key;
      button.setAttribute("aria-controls", inspector.id);
      button.setAttribute("aria-pressed", String(selected === key));
      add(button, "strong", component.title);
      add(button, "span", component.short);
      button.addEventListener("focus", () => inspect(key));
      button.addEventListener("blur", () => inspect(selected));
      button.addEventListener("pointerenter", event => {
        if (event.pointerType === "mouse") inspect(key);
      });
      button.addEventListener("pointerleave", () => {
        inspect(document.activeElement === button ? key : selected);
      });
      button.addEventListener("click", event => {
        selected = key;
        for (const [id, control] of buttons) control.setAttribute("aria-pressed", String(id === key));
        inspect(key);
        if (event.pointerType === "touch") inspector.scrollIntoView({block: "nearest"});
      });
      buttons.set(key, button);
    }
  }

  const jump = add(diagram, "a", "Read selected component details", "diagram-jump");
  jump.href = "#" + inspector.id;
  if (id === "execution") add(inspector, "p", "Dashed path bypasses drafting when no disclosure candidates are eligible.", "quiet");

  function draw() {
    const box = diagram.getBoundingClientRect();
    lines.replaceChildren();
    for (const [from, to, optional] of graph.edges) {
      const a = buttons.get(from).getBoundingClientRect();
      const b = buttons.get(to).getBoundingClientRect();
      const x = (a.left + a.right) / 2 - box.left;
      const y = a.bottom - box.top + 1;
      const nextX = (b.left + b.right) / 2 - box.left;
      const nextY = b.top - box.top - 3;
      const mid = (y + nextY) / 2;
      const outside = box.width - 4;
      const path = optional
        ? `M${a.right - box.left},${a.top - box.top + a.height / 2} H${outside} V${b.top - box.top + b.height / 2} H${b.right - box.left + 3}`
        : `M${x},${y} V${mid} H${nextX} V${nextY}`;
      vector(lines, "path", {d: path, "marker-end": `url(#${id}-arrow)`, class: optional ? "optional" : "direct"});
    }
  }

  inspect(selected);
  const observer = new ResizeObserver(draw);
  observer.observe(diagram);
}

for (const [id, graph] of Object.entries(graphs)) buildDiagram(id, graph);
