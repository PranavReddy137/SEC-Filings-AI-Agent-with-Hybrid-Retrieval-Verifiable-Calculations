"use strict";

const category = document.querySelector("#category");
const record = document.querySelector("#record");
const output = document.querySelector("#replay");
const count = document.querySelector("#count");
const quickLinks = document.querySelector("#quick-links");
const announcement = document.querySelector("#replay-announcement");
const repo = document.querySelector("#repository");

const companies = {
  AAPL: "Apple", MSFT: "Microsoft", COST: "Costco", CAT: "Caterpillar", V: "Visa",
  NKE: "Nike", HD: "Home Depot", BAC: "Bank of America", IBM: "IBM",
  ORCL: "Oracle", NVDA: "NVIDIA", AMD: "AMD", INTC: "Intel",
};
const topics = {
  "Cross-company": "Company comparisons", "Multi-document": "Trends and multi-filing research",
  "Factual": "Filing facts and disclosures", "Numerical": "Reported financial figures",
  "Security": "Research safeguards", "Abstention": "Unanswered questions",
  "Failure / ambiguity": "Incomplete or unsuccessful answers",
};
const exampleLabels = {
  "mixed-invalid": "Apple revenue with a disclosure gap",
  d19: "Costco 36-week cash flow",
};
const dates = new Intl.DateTimeFormat("en-US", {
  month: "short", day: "numeric", year: "numeric", timeZone: "UTC",
});

function element(parent, tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function details(parent, title, className) {
  const item = element(parent, "details", undefined, className);
  element(item, "summary", title);
  return item;
}

function human(value) {
  return value?.replaceAll("_", " ") ?? "—";
}

function date(value) {
  return dates.format(new Date(value));
}

function fiscal({fy, fp}) {
  return fp === "FY" ? `FY ${fy}` : `${fp} FY ${fy}`;
}

// Expand decimal strings without converting the displayed value to binary floating point.
function amount(value, unit) {
  if (value === undefined || value === null) return "Unavailable";
  const [, sign, integer, fraction = "", exponent = "0"] =
    /^(-?)(\d+)(?:\.(\d+))?(?:e([+-]?\d+))?$/i.exec(value);
  const digits = integer + fraction;
  const index = integer.length + Number(exponent);
  const whole = (index <= 0 ? "0" : digits.slice(0, index).padEnd(index, "0"))
    .replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  const remainder = index < 0 ? "0".repeat(-index) + digits : digits.slice(index);
  const exact = (sign ? "−" : "") + (unit === "USD" ? "$" : "") + whole
    + (remainder ? "." + remainder : "");
  return exact + ({USD: "", percent: "%", percentage_points: " pp"}[unit] ?? " " + unit);
}

function metric(point) {
  if (point.formula === "operating_income / revenue × 100") return "Operating margin";
  return point.formula ?? [...new Set(point.citations.map(c => human(c.metric)))].join(", ");
}

function company(point) {
  return companies[point.ticker] ?? point.ticker;
}

function secLink(parent, item, label = "Read original SEC filing") {
  if (/^https:\/\/www\.sec\.gov\/Archives\/edgar\/data\/\d+\/\d+\/[\w.-]+\.html?$/.test(item.url)) {
    element(parent, "a", label).href = item.url;
  }
}

function collectSources(run) {
  const filings = new Map();
  function include(item, context) {
    if (!filings.has(item.url)) {
      filings.set(item.url, {number: filings.size + 1, url: item.url, context, entries: []});
    }
    filings.get(item.url).entries.push({item, context});
  }
  for (const point of run.financial) {
    for (const item of point.citations) include(item, point);
  }
  for (const claim of run.disclosures) include(claim, claim);
  return filings;
}

function cite(parent, items, filings) {
  for (const url of new Set(items.map(item => item.url))) {
    const filing = filings.get(url);
    const anchor = element(parent, "a", `[${filing.number}]`, "citation");
    anchor.href = `#filing-${filing.number}`;
    anchor.setAttribute("aria-label", `Inspect source ${filing.number} from ${company(filing.context)}`);
    anchor.addEventListener("click", event => {
      event.preventDefault();
      const section = document.querySelector("#filing-sources");
      section.open = true;
      const target = section.querySelector(anchor.hash);
      target.open = true;
      target.querySelector("summary").focus();
      target.scrollIntoView({block: "nearest"});
    });
  }
}

function financial(parent, rows, filings) {
  if (!rows.length) return;
  if (rows.length === 1) {
    const [point] = rows;
    const card = element(parent, "div", undefined, "key-figure");
    const title = element(card, "p", `${company(point)} · ${human(metric(point))}`);
    cite(title, point.citations, filings);
    element(card, "strong", amount(point.value, point.unit));
    element(card, "p", `${fiscal(point.period)} · ${date(point.period.end)}${point.unit === "USD" ? " · USD" : ""}`, "muted");
    return;
  }

  const first = rows[0];
  const singleCompany = rows.every(point => point.ticker === first.ticker);
  const labels = rows.map(point => singleCompany ? fiscal(point.period) : company(point));
  const comparable = rows.every(point => point.value !== undefined && point.unit === first.unit
    && metric(point) === metric(first));
  if (comparable) {
    const figure = element(parent, "figure", undefined, "chart");
    const unit = first.unit === "percent" ? "%" : first.unit;
    element(figure, "figcaption", `${metric(first)} · ${unit}`);
    const values = rows.map(point => Number(point.value));
    const min = Math.min(0, ...values);
    const max = Math.max(0, ...values);
    const span = max - min || 1;
    const zero = -100 * min / span;
    rows.forEach((point, index) => {
      const row = element(figure, "div", undefined, "chart-row");
      element(row, "span", labels[index], "chart-label");
      const track = element(row, "span", undefined, "track");
      track.setAttribute("aria-hidden", "true");
      const position = 100 * (values[index] - min) / span;
      element(track, "span", undefined, "fill").style.cssText =
        `left:${Math.min(zero, position)}%;width:${Math.abs(position - zero)}%`;
      if (min < 0) element(track, "span", undefined, "zero").style.left = zero + "%";
      element(row, "strong", amount(point.value, point.unit), "chart-value");
    });
    if (first.formula) {
      const formula = first.formula === "operating_income / revenue × 100"
        ? "Operating income ÷ revenue × 100" : first.formula;
      element(figure, "p", formula, "muted");
    }
  }

  const table = element(element(parent, "div", undefined, "table-wrap"), "table");
  element(table, "caption", "Reported and calculated values", "sr-only");
  const header = element(element(table, "thead"), "tr");
  for (const label of ["Company", "Fiscal period end", comparable ? `Value (${first.unit === "percent" ? "%" : first.unit})` : "Value"]) {
    element(header, "th", label).scope = "col";
  }
  const body = element(table, "tbody");
  for (const point of rows) {
    const row = element(body, "tr");
    const label = element(row, "th", company(point));
    label.scope = "row";
    cite(label, point.citations, filings);
    const period = element(row, "td", fiscal(point.period));
    element(period, "span", date(point.period.end), "table-date");
    const value = element(row, "td", amount(point.value, point.unit), "table-value");
    if (!comparable) element(value, "span", metric(point) || human(point.gap), "table-date");
  }
}

function calculations(parent, run, filings) {
  if (!run.calculations.length) return;
  const points = new Map(run.financial.map(point => [point.id, point]));
  const area = element(parent, "div", undefined, "calculations");
  for (const calc of run.calculations) {
    const [first, second] = calc.inputs.map(id => points.get(id));
    const sameCompany = first && second && first.ticker === second.ticker;
    const label = calc.unit === "percentage_points" ? "Margin difference"
      : calc.unit === "percent" ? "Percentage change" : "Difference";
    const operands = calc.inputs.map(id => {
      const point = points.get(id);
      return point ? (sameCompany ? fiscal(point.period) : company(point)) : "Reported value";
    });
    const formula = calc.formula.replaceAll("first", operands[0]).replaceAll("second", operands[1]);
    const block = element(area, "div");
    const heading = element(block, "h4", label);
    cite(heading, [first, second].flatMap(point => point?.citations ?? []), filings);
    element(block, "strong", amount(calc.value, calc.unit));
    element(block, "p", formula, "muted");
  }
}

function disclosure(parent, claims, filings) {
  if (!claims.length) return;
  const section = element(parent, "div", undefined, "disclosures");
  element(section, "h4", "Selected filing excerpts");
  element(section, "p", "The replay contains short excerpts. Follow each citation to read the passage in its original filing.", "muted");
  for (const claim of claims) {
    const quote = element(section, "blockquote", `“${claim.preview}”`);
    cite(quote, [claim], filings);
  }
}

function sourceInspection(parent, filings) {
  if (!filings.size) return;
  const sources = details(parent, `Supporting filings (${filings.size})`, "answer-details sources");
  sources.id = "filing-sources";
  for (const filing of filings.values()) {
    const {number, context, entries} = filing;
    const group = details(sources, `[${number}] ${company(context)} · ${fiscal(context.period)}`);
    group.id = `filing-${number}`;
    const evidence = new Set(entries.map(({item}) => item.preview ?? (
      item.metric && item.value != null ? `${human(item.metric)} · ${amount(item.value, "USD")}` : item.item
    )).filter(Boolean));
    const list = element(group, "ul");
    for (const line of evidence) element(list, "li", line);
    secLink(group, filing);
  }
}

function technical(parent, run, filings) {
  const t = run.trace;
  const section = details(parent, "How this answer was generated", "answer-details technical");
  const metadata = details(section, "Run and generation metadata");
  const rows = [
    ["Archive", run.source], ["Generation mode", t.provider_mode === "local" ? "Local Qwen" : "Mock configured"],
    ["Generation attempts", t.generation_attempts],
    ["Agent latency", `${t.elapsed_ms.toLocaleString("en-US")} ms`],
    ["Inference cost", `$${(t.cost_micro_usd / 1e6).toFixed(2)}`],
    ["Tool calls", t.tool_calls],
    ["Route", t.route ?? "—"], ["Outcome reason", human(t.reason)],
    ["Token ceilings", `${t.max_input_tokens} input / ${t.max_output_tokens} output · actual counts unavailable`],
    ["Filing cutoff", date(run.as_of)], ["Effective cutoff", run.effective_cutoff ? date(run.effective_cutoff) : "—"],
    ["Filing availability", human(run.availability)], ["Filing edition", human(run.vintage)],
  ];
  const list = element(metadata, "dl", undefined, "metadata-list");
  for (const [label, value] of rows) {
    element(list, "dt", label);
    element(list, "dd", value);
  }

  const trace = details(section, `Execution stages (${t.events.length})`);
  const stages = element(trace, "ol");
  for (const event of t.events) {
    const step = element(stages, "li");
    step.textContent = `${human(event.stage)} · ${human(event.outcome)} · ${event.elapsed_ms} ms`;
  }

  if (filings.size) {
    const locators = details(section, "Filing metadata and evidence locators");
    for (const {number, entries} of filings.values()) {
      const group = details(locators, `Source ${number}`);
      for (const {item} of entries) {
        const loc = item.locator;
        element(group, "p", [
          item.form, item.item, item.accession, item.filed_on && `Filed ${date(item.filed_on)}`,
          `HTML line ${loc.line}, column ${loc.column}`,
          item.row != null && `Table row ${item.row}, column ${item.column}`,
          item.start !== undefined && `Characters ${item.start}–${item.end}`,
        ].filter(Boolean).join(" · "));
      }
    }
  }
  if (run.grade) {
    const grade = details(section, "Archived development rubric");
    const scores = element(grade, "ul");
    for (const [name, result] of Object.entries(run.grade)) {
      const score = Array.isArray(result) ? result.join(" / ") : result ? "pass" : "fail";
      element(scores, "li", `${human(name)} · ${score}`);
    }
  }
}

function render(run) {
  output.replaceChildren();
  output.setAttribute("aria-busy", "false");
  const {status, reason} = run.trace;
  const statusLabel = {
    answered: "Answered", partial: "Partial answer", abstained: "No answer returned",
    clarification_required: "Clarification needed", failed: "Research failed",
  }[status] ?? human(status);
  const badge = element(output, "p", statusLabel, "badge");
  badge.dataset.status = status;
  element(output, "h3", run.question, "question");
  const result = element(output, "div", undefined, "answer");
  const filings = collectSources(run);
  const hasAnswer = run.financial.some(point => point.value != null)
    || run.calculations.some(calc => calc.value != null) || run.disclosures.length > 0;
  if (!hasAnswer || status === "partial" || run.grade?.correct === false) {
    const notice = element(result, "div", undefined, "outcome-note");
    if (status === "partial" && reason === "generation_invalid_response") {
      element(notice, "p", "The run returned Apple’s revenue. It could not produce a usable risk summary.");
    } else if (!hasAnswer) {
      const message = reason === "missing_support"
        ? "The run found insufficient supporting evidence to answer this question."
        : "The request was outside the supported scope of filing research.";
      element(notice, "p", message);
      if (run.id === "d09") element(notice, "p", `This example used a filing cutoff of ${date(run.as_of)}.`);
    }
    if (run.grade?.correct === false) {
      element(notice, "p", "The development evaluation marked this result incorrect or incomplete.");
    }
  }
  financial(result, run.financial, filings);
  calculations(result, run, filings);
  disclosure(result, run.disclosures, filings);
  if (run.id === "ui-disclosure") {
    const notice = element(result, "div", undefined, "outcome-note");
    element(notice, "p", "The saved excerpts covered one of two risk topics required by the development evaluation. Only one of the three excerpts met its citation relevance criteria.");
  }
  sourceInspection(output, filings);
  technical(output, run, filings);
  announcement.textContent = `${statusLabel}. ${run.question}`;
}

const pages = /^([a-z0-9-]+)\.github\.io$/i.exec(location.hostname);
if (pages && /^\/cpai(?:\/|$)/.test(location.pathname)) {
  repo.href = `https://github.com/${pages[1]}/cpai`;
  repo.hidden = false;
  document.querySelector("#repository-local").hidden = true;
}

fetch("cpai-replays.json").then(response => {
  if (!response.ok) throw new Error("Replay file unavailable");
  return response.json();
}).then(runs => {
  const index = new Map(runs.map(run => [run.id, run]));
  for (const label of new Set(runs.map(run => run.category))) {
    element(category, "option", topics[label] ?? label).value = label;
  }
  function show(id) {
    render(index.get(id));
    for (const button of quickLinks.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.record === id));
    }
  }
  function updateRecords(requested = record.value) {
    const filtered = runs.filter(run => !category.value || run.category === category.value);
    record.replaceChildren();
    for (const run of filtered) element(record, "option", exampleLabels[run.id] ?? run.title).value = run.id;
    if (filtered.some(run => run.id === requested)) record.value = requested;
    count.textContent = filtered.length === runs.length
      ? `${runs.length} recorded questions` : `${filtered.length} of ${runs.length} recorded questions`;
    show(record.value);
  }
  category.addEventListener("change", () => updateRecords());
  record.addEventListener("change", () => show(record.value));
  for (const link of document.querySelectorAll("[data-record]")) {
    link.addEventListener("click", () => {
      category.value = "";
      updateRecords(link.dataset.record);
    });
  }
  record.disabled = false;
  quickLinks.hidden = false;
  updateRecords("api-comparison");
}).catch(() => {
  output.setAttribute("aria-busy", "false");
  output.textContent = "The recorded answers could not load. Use the local preview command below to serve the showcase over HTTP.";
});
