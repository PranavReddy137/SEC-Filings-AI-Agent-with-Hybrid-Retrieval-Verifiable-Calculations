"use strict";
const {format, prose, date, fiscal: period, comparison, stageLabel, outcomeLabel, evidenceStatus} = CPAI_PRESENTATION;
const records = globalThis.CPAI_RESEARCH ?? {};
const catalog = globalThis.CPAI_CATALOG ?? {companies: [], filings: [], metrics: {}};
const views = {
  comparison: "Company comparisons", history: "Historical analysis",
  fundamentals: "Fundamentals", disclosure: "Risk and disclosures", mixed: "Financials and disclosures",
  "point-in-time": "Point-in-time research", reliability: "Reliability",
};
const live = location.origin === "http://127.0.0.1:8000" && location.pathname.startsWith("/workspace/");
const companies = Object.fromEntries(catalog.companies.map(c => [c.ticker, c]));
const filingIndex = Object.fromEntries(catalog.filings.map(f => [f.accession, f]));
const page = document.querySelector("#research-page");
const layout = document.querySelector(".layout");
const recordedAnswer = document.querySelector("#recorded-answer");
const liveForm = document.querySelector("#live-form");
const liveAnswer = document.querySelector("#live-answer");
const main = document.querySelector("#workspace");
const dialog = document.querySelector("#evidence");
let latest = null;
let recentRequest = null;

function el(parent, tag, value, cls) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (cls) node.className = cls;
  parent.append(node);
  return node;
}
const evidenceMetric = source => source.label.split(" · ")[0];
// Older exports put the observation currency in the formatted amount rather
// than a standalone field. Their statement-cell selectors are USD-only.
const evidenceUnit = source => source.unit ?? / · ([A-Z]{3}) /.exec(source.label)?.[1] ?? "";
const catalogUnit = row => row.unit ?? /^([A-Z]{3}) /.exec(row.display ?? "")?.[1] ?? "";
const shown = (row, style = "compact") => format(row.exact, row.unit, style);
function cite(node, ids, map, label = "Evidence") {
  if (!ids?.length) return;
  const button = el(node,"button",label,"cite");
  button.onclick = () => {
    const content = document.querySelector("#evidence-content");
    content.replaceChildren();
    for (const id of [...new Set(ids)]) {
      const s = map[id];
      if (!s) continue;
      const article = el(content,"article",undefined,"card");
      el(article,"h3",evidenceMetric(s));
      el(article,"p",`${s.issuer} · ${s.form} · Filed ${date(s.filed)}`,"sub");
      el(article,"p",`${period(s.period)} · Period end ${date(s.period.end)} · ${s.item ?? "Filing statement"}`,"sub");
      if (s.exact != null) el(article,"p",`Exact value: ${format(s.exact, evidenceUnit(s), "exact")}`);
      if (s.excerpt) el(article,"blockquote",s.exact != null ? prose(s.excerpt) : s.excerpt);
      const location = el(article, "details", undefined, "source-location");
      el(location, "summary", "Filing location");
      el(location,"p",`Accession ${s.accession} · Line ${s.locator.line}, column ${s.locator.column}`,"sub");
      if (s.locator.row != null) el(location,"p",`Statement row ${s.locator.row} · Column ${s.locator.cell}`,"sub");
      const link = el(article,"a","Original SEC filing");
      link.href = s.url;
      link.rel = "noopener noreferrer";
      if (s.locator.html_id) link.hash = s.locator.html_id;
    }
    dialog.showModal();
  };
}
function chart(card,group) {
  const rows=group.rows;
  if (!group.chart) return;
  const box=el(card,"div",undefined,"chart");
  if (group.chart === "bar") {
    const values = rows.map(row => Number(row.exact));
    const low = Math.min(0, ...values);
    const span = Math.max(0, ...values) - low || 1;
    const origin = -low / span * 100;
    for (const [index, row] of rows.entries()) {
      const value = values[index];
      const line = el(box, "div", undefined, "barrow");
      el(line, "span", row.issuer);
      const track = el(line, "div", undefined, "track");
      track.setAttribute("aria-hidden", "true");
      const fill = el(track, "div", undefined, value < 0 ? "bar negative" : "bar");
      fill.style.left = Math.min(origin, (value - low) / span * 100) + "%";
      fill.style.width = Math.abs(value) / span * 100 + "%";
      if (low < 0) el(track, "div", undefined, "bar-origin").style.left = origin + "%";
      el(line, "strong", shown(row));
    }
  } else if (group.chart === "line") {
    const canvas=el(box,"canvas");
    canvas.setAttribute("aria-label",rows.map(r=>`${period(r.period)} ${shown(r)}`).join(", "));
    canvas.setAttribute("role","img");
    const draw=()=>{
      if (!canvas.isConnected) return;
      const w=canvas.clientWidth,h=canvas.clientHeight,d=devicePixelRatio||1;
      if (!w||!h) return;
      canvas.width=w*d;canvas.height=h*d;
      const ctx=canvas.getContext("2d");ctx.scale(d,d);
      const values=rows.map(r=>Number(r.exact)), high=Math.max(...values),low=Math.min(...values);
      const dates=rows.map(r=>Date.parse(r.period.end)),span=Math.max(...dates)-Math.min(...dates)||1;
      const xs=dates.map(t=>57+(t-dates[0])/span*(w-114));
      const ys=values.map(v=>h-40-(v-low)/(high-low||1)*(h-73));
      const theme = getComputedStyle(canvas);
      ctx.strokeStyle = theme.getPropertyValue("--line-strong").trim();
      ctx.beginPath();ctx.moveTo(35,h-28);ctx.lineTo(w-35,h-28);ctx.stroke();
      const accent = theme.getPropertyValue("--accent").trim();
      ctx.strokeStyle = accent;ctx.lineWidth=2;ctx.beginPath();
      xs.forEach((x,i)=>i?ctx.lineTo(x,ys[i]):ctx.moveTo(x,ys[i]));ctx.stroke();
      ctx.font="12px system-ui";ctx.textAlign="center";
      xs.forEach((x,i)=>{ctx.fillStyle=accent;ctx.beginPath();ctx.arc(x,ys[i],3,0,2*Math.PI);ctx.fill();
        ctx.fillStyle=theme.getPropertyValue("--text").trim();
        const value = shown(rows[i]);
        ctx.fillText(value,x,ys[i]-11,Math.max(35,(w-20)/rows.length));
        ctx.fillStyle=theme.getPropertyValue("--muted").trim();
        ctx.fillText(period(rows[i].period),x,h-8,Math.max(35,(w-20)/rows.length));});
    };
    const observer=new ResizeObserver(()=>canvas.isConnected?draw():observer.disconnect());
    observer.observe(canvas);draw();
  }
}
function table(parent,group,map) {
  const card=el(parent,"section",undefined,"card data");
  el(card,"h2",group.label);
  chart(card,group);
  const t=el(card,"table");
  const head=el(el(t,"thead"),"tr");
  el(head,"th","Issuer / fiscal period").scope="col";
  el(head,"th",group.rows.some(row => row.formula) ? "Calculated value" : "Reported value").scope="col";
  const body=el(t,"tbody");
  for(const p of group.rows) {
    const row=el(body,"tr");
    const desc=el(row,"td",`${p.issuer} · ${period(p.period)}`);
    el(desc,"span",p.period.start?`${date(p.period.start)} to ${date(p.period.end)}`:date(p.period.end));
    cite(desc,p.evidence,map,"Source");
    el(row,"td",shown(p));
  }
}
const human = text => (text ?? "").replaceAll("_", " ");
const statusText = {
  answered: "Verified findings", partial: "Partial coverage", abstained: "Evidence unavailable",
  unsupported: "Unsupported request", clarification_required: "Clarification needed", failed: "Request failed",
};
function select(parent, label, options, selected = "") {
  const box = el(parent, "label", label);
  const control = el(box, "select");
  for (const [value, name] of options) el(control, "option", name).value = value;
  control.value = selected;
  return control;
}
function detail(parent, title) {
  const box = el(parent, "details", undefined, "card");
  el(box, "summary", title);
  return box;
}
function renderAnswer(target, r) {
  target.replaceChildren();
  if (!r) {
    const empty = el(target, "section", undefined, "card");
    el(empty, "h2", "Recorded research unavailable");
    el(empty, "p", "Build the workspace with its saved catalog and research data.");
    return;
  }
  el(target, "p", views[r.category] ?? "Local research", "breadcrumb");
  el(target, "h2", r.question, "question-title");
  const meta = [
    r.origin,
    r.cutoff ? `Filing cutoff ${date(r.cutoff)}` : null,
    r.availability === "acceptance_approximation" ? "SEC acceptance-date approximation" : null,
  ].filter(Boolean);
  el(target, "p", meta.join(" · "), "meta");
  const answer = el(target, "section", undefined, "answer");
  answer.dataset.status = r.status;
  el(answer, "p", statusText[r.status] ?? human(r.status), "label");
  if (r.highlights.length) {
    for (const f of r.highlights) cite(el(answer, "p", prose(f.text)), f.evidence, r.evidence);
  } else {
    const explanations = {
      period_required: "Specify a fiscal year or quarter.",
      issuer_required: "Specify a company or ticker.",
      unsupported_question: "This request is outside the supported scope of filing research.",
    };
    el(answer, "p", prose(r.conclusion ?? explanations[r.reason] ?? "No supported answer was available."));
  }
  if (r.series.length) {
    const grid = el(target, "div", undefined, "grids");
    r.series.forEach(group => table(grid, group, r.evidence));
  }
  const findings = r.findings.filter(f => !r.highlights.some(h => h.text === f.text));
  if (findings.length) {
    const panel = el(target, "section", undefined, "card");
    el(panel, "h2", "Supporting findings");
    for (const f of findings) cite(el(panel, "p", prose(f.text), "finding"), f.evidence, r.evidence);
  }
  const gaps = r.coverage.filter(c => !c.covered);
  if (gaps.length) {
    const box = el(target, "section", undefined, "card caveat");
    el(box, "h2", "Coverage limits");
    for (const {obligation: o, gap} of gaps) {
      const name = o.ticker ? companies[o.ticker]?.name ?? o.ticker : "";
      const scope = [name, o.period && period(o.period), o.question ?? o.metrics.map(human).join(" / ")]
        .filter(Boolean).join(" · ");
      el(box, "p", `${scope} — ${human(gap)}`);
    }
  }
  calculationBreakdown(target, r);
  executionDetails(target, r);
}

function calculationBreakdown(target, r) {
  const points = new Map(r.series.flatMap(group => group.rows.map(row => [row.id, {...row, metric: group.label}])));
  const formulas = [...points.values()].filter(row => row.formula);
  const comparisons = (r.calculations ?? []).filter(calc =>
    calc.value != null && calc.inputs.length === 2 && calc.inputs.every(id => points.has(id)));
  if (!formulas.length && !comparisons.length) return;
  const box = detail(target, "Calculation breakdown");
  const breakdown = el(box, "div", undefined, "breakdown");
  for (const calc of comparisons) {
    const operands = calc.inputs.map(id => points.get(id));
    const summary = comparison(calc, operands);
    const group = el(breakdown, "section", undefined, "breakdown-group");
    el(group, "h3", summary.title);
    const list = el(group, "ul", undefined, "calculation-operands");
    for (const [index, operand] of operands.entries()) {
      const item = el(list, "li", summary.operands[index]);
      el(item, "span", `Period ended ${date(operand.period.end)}`, "sub");
    }
    if (summary.advantage) el(group, "p", summary.advantage);
    el(group, "p", summary.description, "sub");
    el(group, "p", `${summary.math} = ${summary.result}`, "calculation-line");
    cite(group, operands.flatMap(row => row.evidence), r.evidence, "View source values");
  }
  for (const point of formulas) {
    const group = el(breakdown, "section", undefined, "breakdown-group");
    el(group, "h3", `${point.issuer} ${point.metric.toLowerCase()} — ${period(point.period)}`);
    const description = human(point.formula).replace(" / ", " ÷ ");
    el(group, "p", `${description[0].toUpperCase()}${description.slice(1)} = ${shown(point, "exact")}`, "calculation-line");
    const sourceValues = [...new Map(point.evidence.map(id => r.evidence[id]).filter(Boolean)
      .map(source => [evidenceMetric(source), source])).entries()];
    for (const [label, source] of sourceValues) {
      el(group, "p", `${label}: ${format(source.exact, evidenceUnit(source), "compact")}`, "sub");
    }
    cite(group, point.evidence, r.evidence, "View source values");
  }
}

function executionDetails(target, r) {
  const trace = r.trace;
  const box = detail(target, "Execution details");
  const summary = el(box, "dl", undefined, "execution-summary");
  const metrics = [
    ["Execution status", outcomeLabel(trace.status)],
    ["Total time", trace.elapsed_ms >= 1000 ? `${format(trace.elapsed_ms + "e-3")} s` : `${trace.elapsed_ms} ms`],
    ["Tool calls", format(trace.tool_calls, "count")],
    ["Model usage", trace.generation_attempts ? `${trace.generation_attempts} generation attempt(s)` : "No generative model used"],
  ];
  if (trace.cost_micro_usd != null) metrics.push(["Recorded API cost",
    trace.cost_micro_usd === 0 ? "$0.00" : format(trace.cost_micro_usd + "e-6", "USD", "exact")]);
  for (const [label, value] of metrics) {
    const group = el(summary, "div");
    el(group, "dt", label);
    el(group, "dd", value);
  }
  if (!trace.generation_attempts && trace.events.some(event => event.stage === "financial_tools" && event.outcome === "ok")) {
    el(box, "p", "Financial values were retrieved directly from filing data. Calculations used deterministic arithmetic.", "sub");
  } else if (!trace.generation_attempts && trace.events.some(event => event.stage === "generate")) {
    el(box, "p", "The system selected filing evidence using deterministic rules.", "sub");
  }
  const used = new Set([
    ...r.highlights.flatMap(finding => finding.evidence),
    ...r.findings.flatMap(finding => finding.evidence),
    ...r.series.flatMap(group => group.rows.flatMap(row => row.evidence)),
  ]);
  const events = el(box, "ol", undefined, "execution-stages");
  for (const stage of trace.events) {
    const item = el(events, "li");
    el(item, "strong", stageLabel(stage.stage, trace.generation_attempts));
    // The terminal timestamp is the total run time, already shown in the summary.
    const elapsed = stage.stage === "terminal" ? "" : ` · ${stage.elapsed_ms} ms`;
    const candidates = stage.candidates == null ? "" : ` · ${stage.candidates} candidates`;
    const rejected = stage.rejected == null ? "" : ` · ${stage.rejected} rejected`;
    el(item, "p", outcomeLabel(stage.outcome) + elapsed + candidates + rejected, "sub");
    const {entries, unresolved, candidates: isCandidateStage} = evidenceStatus(stage, r.evidence, used);
    if (!entries.length && !unresolved) continue;
    const evidence = el(item, "details", undefined, "stage-evidence");
    el(evidence, "summary", isCandidateStage ? "Evidence candidates" : "Source evidence");
    const filing = filingIndex[stage.accession];
    if (filing) {
      const label = [companies[filing.ticker]?.name, filing.form, period(filing.period), `Filed ${date(filing.filed)}`].filter(Boolean);
      const filingLink = el(evidence, "a", label.join(" · "));
      filingLink.href = filing.url;
    }
    for (const entry of entries) {
      const source = entry.source;
      const label = [source.issuer, evidenceMetric(source), source.form, period(source.period), `Filed ${date(source.filed)}`];
      if (source.exact != null) label.push(format(source.exact, evidenceUnit(source), "compact"));
      const line = el(evidence, "p", `${entry.label} · ${label.join(" · ")}`, "sub");
      cite(line, [entry.id], r.evidence, "View evidence");
    }
    if (unresolved) el(evidence, "p",
      `${unresolved} ${isCandidateStage ? "candidate" : "source"} ${unresolved === 1 ? "reference has" : "references have"} no matching excerpt or value in this response.`, "sub");
  }
}

function researchForm() {
  liveForm.replaceChildren();
  const box = detail(liveForm, "Ask a new question");
  box.open = true;
  const form = el(box, "form");
  const question = el(el(form, "label", "Filing research question"), "textarea");
  question.required = true;
  question.maxLength = 2000;
  question.value = recentRequest?.question ?? "";
  const controls = el(form, "div", undefined, "filters");
  const cutoff = el(el(controls, "label", "Filing cutoff"), "input");
  cutoff.type = "date";
  cutoff.value = recentRequest?.as_of ?? catalog.cutoff;
  cutoff.required = true;
  const availability = select(controls, "Availability", [
    ["observed", "Observed in snapshot"], ["acceptance_approximation", "SEC acceptance approximation"],
  ], recentRequest?.availability ?? "observed");
  const vintage = select(controls, "Edition", [
    ["original", "Original filing"], ["known_as_of", "Known as of cutoff"],
  ], recentRequest?.vintage ?? "original");
  if (latest?.reason === "period_required") {
    const periodChoice = select(controls, "Add a fiscal year", [["", "Choose a year"], ...[2023, 2024, 2025].map(y => [String(y), `FY${y}`])]);
    periodChoice.onchange = () => {
      if (!periodChoice.value) return;
      question.value = recentRequest.question.replace(/[?.]+$/, "") + ` for FY${periodChoice.value}?`;
      question.focus();
    };
  }
  const submit = el(form, "button", "Run research", "primary");
  const feedback = el(form, "p", "", "sub feedback");
  feedback.setAttribute("role", "status");
  form.onsubmit = async event => {
    event.preventDefault();
    submit.disabled = true;
    feedback.dataset.state = "loading";
    feedback.textContent = "Checking filing evidence…";
    try {
      const query = {
        question: question.value, as_of: cutoff.value, availability: availability.value, vintage: vintage.value,
      };
      const response = await fetch("/v1/workspace/research", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(query),
      });
      const payload = await response.json();
      if (!response.ok) throw Error(payload.message ?? "Local research unavailable");
      recentRequest = query;
      latest = payload;
      researchForm();
      renderAnswer(liveAnswer, latest);
      if (!page.hidden) liveAnswer.focus();
    } catch (error) {
      feedback.dataset.state = "error";
      feedback.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  };
}

function cellCitation(wrap, filing, row, label) {
  const source = {};
  for (const cell of row.cells) {
    source[cell.id] = {
      issuer: companies[filing.ticker].name, accession: filing.accession, form: filing.form,
      filed: filing.filed, period: row.period ?? filing.period, item: cell.item,
      excerpt: cell.text, exact: row.exact, unit: catalogUnit(row), label, locator: cell, url: filing.url,
    };
  }
  cite(wrap, Object.keys(source), source, "Statement cells");
}

function companyCatalog() {
  el(main, "h1", "Companies");
  el(main, "p", `${catalog.companies.length} issuers · Reported USD · Original consolidated filings`, "sub");
  const controls = el(main, "div", undefined, "filters card");
  const companyOptions = catalog.companies.map(c => [c.ticker, `${c.name} (${c.ticker})`]);
  const issuer = select(controls, "Company", companyOptions, "AAPL");
  const peer = select(controls, "Compare with", [["", "Any company"], ...companyOptions], "");
  const metric = select(controls, "Metric", Object.entries(catalog.metrics), "revenue");
  const fiscal = select(controls, "Fiscal period", [["FY", "Annual"], ["Q1", "Q1"], ["Q2", "Q2"], ["Q3", "Q3"]], "FY");
  const cutoff = el(el(controls, "label", "Latest filing date"), "input");
  cutoff.type = "date";
  const results = el(main, "section", undefined, "card data");
  const draw = () => {
    results.replaceChildren();
    const compared = new Set([issuer.value, peer.value].filter(Boolean));
    const filings = catalog.filings.filter(f => compared.has(f.ticker) && f.facts && f.period.fp === fiscal.value)
      .sort((a, b) => a.period.fy - b.period.fy || a.ticker.localeCompare(b.ticker));
    el(results, "h2", catalog.metrics[metric.value]);
    el(results, "p", "The filing-date filter uses filing dates. For a research answer constrained by availability, open the point-in-time recording or use the local filing-cutoff controls.", "sub");
    const group = {rows: filings.filter(f => !cutoff.value || f.filed <= cutoff.value).map(f => ({
      ...f.facts[metric.value], unit: catalogUnit(f.facts[metric.value]), period: f.period, issuer: companies[f.ticker].name,
    }))};
    if (compared.size === 1 && group.rows.length >= 3 && group.rows.every(row => row.exact !== null)) {
      chart(results, {...group, chart: "line"});
    }
    const grid = el(results, "table", undefined, "company-data");
    const head = el(el(grid, "thead"), "tr");
    for (const col of ["Company and fiscal period", "Filed", "Reported value"]) el(head, "th", col).scope = "col";
    const rows = el(grid, "tbody");
    for (const f of filings) {
      const tr = el(rows, "tr");
      const row = f.facts[metric.value];
      const label = el(tr, "td", `${companies[f.ticker].name} · ${period(f.period)}`);
      el(label, "span", date(f.period.end));
      el(tr, "td", date(f.filed));
      const eligible = !cutoff.value || f.filed <= cutoff.value;
      const value = el(tr, "td", eligible ? row.exact == null ? human(row.gap) || "Unavailable" : format(row.exact, catalogUnit(row), "compact") : "After date limit");
      if (eligible && row.exact !== null) cellCitation(value, f, row, catalog.metrics[metric.value]);
    }
    if (!filings.length) el(results, "p", "No original filing matches this selection.");
  };
  controls.onchange = draw;
  draw();
}

function filingsCatalog() {
  el(main, "h1", "Filings");
  el(main, "p", "Reporting periods, filing dates and statement evidence in the sealed SEC corpus.", "sub");
  const controls = el(main, "div", undefined, "filters card");
  const companyOptions = catalog.companies.map(c => [c.ticker, c.name]);
  const issuer = select(controls, "Company", [["", "All companies"], ...companyOptions]);
  const form = select(controls, "Form", [["", "All forms"], ...["10-K", "10-Q", "10-K/A", "10-Q/A"].map(v => [v, v])]);
  const fiscal = select(controls, "Fiscal period", [["", "All periods"], ...[2023, 2024, 2025].flatMap(y =>
    ["FY", "Q1", "Q2", "Q3"].map(p => [`${y}-${p}`, `FY${y} ${p === "FY" ? "annual" : p}`]))]);
  const from = el(el(controls, "label", "Filed from"), "input");
  from.type = "date";
  const through = el(el(controls, "label", "Filed through"), "input");
  through.type = "date";
  const results = el(main, "section", undefined, "card data");
  const draw = () => {
    results.replaceChildren();
    const filings = catalog.filings.filter(f =>
      (!issuer.value || f.ticker === issuer.value) && (!form.value || f.form === form.value) &&
      (!fiscal.value || `${f.period.fy}-${f.period.fp}` === fiscal.value) &&
      (!from.value || f.filed >= from.value) && (!through.value || f.filed <= through.value))
      .sort((a, b) => b.filed.localeCompare(a.filed));
    el(results, "h2", `${filings.length} filings`);
    for (const f of filings) {
      const row = el(results, "details", undefined, "filing");
      el(row, "summary", `${companies[f.ticker].name} · ${f.form} · ${period(f.period)} · Filed ${date(f.filed)}`);
      el(row, "p", `Period end ${date(f.period.end)} · ${f.form.endsWith("/A") ? "Amendment" : "Original edition"}`);
      const link = el(row, "a", "Original SEC filing");
      link.href = f.url;
      if (f.sections?.length) el(row, "p", `Indexed sections: ${f.sections.join(", ")}`);
      if (f.facts) {
        for (const [metric, value] of Object.entries(f.facts).filter(([, v]) => v.exact !== null)) {
          cellCitation(el(row, "p", `${catalog.metrics[metric]} · ${format(value.exact, catalogUnit(value), "compact")}`), f, value, catalog.metrics[metric]);
        }
      }
    }
    if (!filings.length) el(results, "p", "No filings match these filters.");
  };
  controls.onchange = draw;
  draw();
}

const filters = document.querySelector("#library-filters");
const workflow = select(filters, "Workflow", [["", "All substantive research"], ...Object.entries(views)]);
const issuerFilter = select(filters, "Issuer", [["", "All issuers"], ...catalog.companies.map(c => [c.ticker, c.name])]);
const yearFilter = select(filters, "Fiscal year", [["", "All years"], ...[2023, 2024, 2025].map(v => [String(v), `FY${v}`])]);
const picker = select(document.querySelector("#record-picker"), "Recorded question", []);
let selectedRecord = records.comparison ?? Object.values(records)[0];

function library() {
  const links = document.querySelector("#records");
  const scroll = links.scrollTop;
  links.replaceChildren();
  picker.replaceChildren();
  const all = Object.values(records).filter(r => {
    const sources = Object.values(r.evidence);
    return (workflow.value ? r.category === workflow.value : r.category !== "reliability") &&
      (!issuerFilter.value || sources.some(s => filingIndex[s.accession]?.ticker === issuerFilter.value)) &&
      (!yearFilter.value || sources.some(s => String(s.period.fy) === yearFilter.value));
  });
  document.querySelector("#record-count").textContent = all.length
    ? `${all.length} recorded questions`
    : "No recorded questions match these filters.";
  if (!all.includes(selectedRecord)) {
    el(picker, "option", all.length ? "Select a recorded question" : "No matching questions").value = "";
  }
  picker.disabled = all.length === 0;
  for (const record of all) {
    const link = el(links, "a", record.question);
    link.href = "#" + record.id;
    if (record === selectedRecord) link.setAttribute("aria-current", "page");
    el(picker, "option", record.question).value = record.id;
  }
  links.scrollTop = scroll;
  picker.value = all.includes(selectedRecord) ? selectedRecord.id : "";
}

function selectRecord(record, updateLocation = false) {
  if (!record) return;
  selectedRecord = record;
  if (updateLocation && location.hash !== "#" + record.id) {
    history.pushState(null, "", "#" + record.id);
  }
  renderAnswer(recordedAnswer, record);
  library();
}

document.querySelector("#records").addEventListener("click", event => {
  const link = event.target.closest("a");
  if (!link || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  const id = link.hash.slice(1);
  selectRecord(records[id], true);
  document.querySelector("#records [aria-current='page']")?.focus({preventScroll: true});
});
picker.onchange = () => selectRecord(records[picker.value], true);
filters.onchange = library;

function refresh() {
  const key = location.hash.slice(1);
  const catalogView = key === "companies" || key === "filings";
  page.hidden = catalogView;
  main.hidden = !catalogView;
  layout.classList.toggle("wide", catalogView);
  layout.classList.toggle("research-layout", !catalogView);
  for (const link of document.querySelectorAll("header nav a")) {
    const current = catalogView ? "#" + key : "#comparison";
    if (link.getAttribute("href") === current) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (catalogView) {
    main.replaceChildren();
    if (key === "companies") companyCatalog();
    else filingsCatalog();
  } else if (Object.hasOwn(records, key)) {
    const record = records[key];
    if (record.category === "reliability") workflow.value = "reliability";
    else if (workflow.value === "reliability") workflow.value = "";
    selectRecord(record);
  }
}

const motion = matchMedia("(prefers-reduced-motion: reduce)");
for (const link of page.querySelectorAll(".research-action")) {
  link.addEventListener("click", event => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const section = document.getElementById(link.hash.slice(1));
    history.pushState(null, "", link.hash);
    section.focus({preventScroll: true});
    section.scrollIntoView({behavior: motion.matches ? "instant" : "smooth", block: "start"});
  });
}
for (const link of document.querySelectorAll("header a[href='#comparison']")) {
  link.addEventListener("click", event => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (location.hash !== "#comparison") history.pushState(null, "", "#comparison");
    refresh();
    window.scrollTo({top: 0, behavior: "instant"});
  });
}

if (live) researchForm();
else {
  const notice = el(liveForm, "div", undefined, "card");
  el(notice, "h3", "Live research is available in the local workspace");
  el(notice, "p", "This offline edition presents recorded research. Open cpai locally with its API running to submit a question.", "sub");
}
const header = document.querySelector(".topbar");
new ResizeObserver(() => {
  page.style.setProperty("--header-height", `${header.offsetHeight}px`);
}).observe(header);
renderAnswer(recordedAnswer, selectedRecord);
library();
window.addEventListener("hashchange", refresh);
document.querySelector("#mode").textContent = live ? "Local workspace" : "Recorded workspace · Offline";
refresh();

const initialRecord = location.hash.slice(1);
if (initialRecord !== "comparison" && Object.hasOwn(records, initialRecord)) {
  requestAnimationFrame(() => document.getElementById("recorded-research").scrollIntoView());
}
