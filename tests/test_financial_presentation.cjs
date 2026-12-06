"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
require("../site/research/presentation.js");
const {format, prose, date, comparison, stageLabel, outcomeLabel, evidenceStatus} = CPAI_PRESENTATION;

test("renders signed decimal amounts at the appropriate scale without rounding", () => {
  assert.equal(format("3.91035E+11", "USD"), "$391.035 billion");
  assert.equal(format("2.45122E+11", "USD", "compact"), "$245.122B");
  assert.equal(format("-1.45913E+11", "USD"), "−$145.913 billion");
  assert.equal(format("-5.600E+9", "USD"), "−$5.600 billion");
  assert.equal(format("9.3736E+10", "USD"), "$93.736 billion");
  assert.equal(format("8.8136E+10", "USD"), "$88.136 billion");
  assert.equal(format("3.91035E+11", "USD", "exact"), "$391,035,000,000");
  assert.equal(format("9007199254740993.42", "USD", "exact"), "$9,007,199,254,740,993.42");
  assert.equal(format("1.85E+12", "USD"), "$1.850 trillion");
  assert.equal(format("3.00E+6", "USD", "compact"), "$3.000M");
  assert.equal(format("1.23E-5", "USD"), "$0.0000123");
  assert.equal(format("-0.000", "USD"), "$0");
  assert.equal(format(null, "USD"), "Unavailable");
});

test("honors financial units and source precision", () => {
  assert.equal(format("2.5e9", "CAD"), "CAD 2.500 billion");
  assert.equal(format("7.6", "JPY/share", "exact"), "JPY 7.6 per share");
  assert.equal(format("12.500", "percent"), "12.5%");
  assert.equal(format("-2.25", "percentage_points"), "−2.25 percentage points");
  assert.equal(format("2.25", "percentage_points", "compact"), "2.25 pp");
  assert.equal(format("1.25", "ratio"), "1.25×");
  assert.equal(format("25e3", "shares"), "25,000 shares");
  assert.equal(format("250", "count"), "250");
  assert.equal(prose("Apple led by USD 5.6 billion."), "Apple led by $5.600 billion.");
  assert.equal(prose("Result: -1.45913E+11 USD."), "Result: −$145.913 billion.");
  assert.equal(prose("Exposure under SEC Item 1A."), "Exposure under SEC Item 1A.");
  assert.equal(date("2024-12-31"), "Dec 31, 2024");
});

test("labels the actual comparison operands and preserves the signed result", () => {
  const apple = {issuer:"Apple", metric:"Revenue", period:{fy:2024, fp:"FY"}, exact:"3.91035E+11", unit:"USD"};
  const microsoft = {...apple, issuer:"Microsoft", exact:"2.45122E+11"};
  const calc = {formula:"second − first", value:"-1.45913E+11", unit:"USD"};
  const view = comparison(calc, [apple, microsoft]);
  assert.equal(view.title, "Revenue comparison — FY2024");
  assert.equal(view.description, "Microsoft revenue − Apple revenue");
  assert.equal(view.math, "$245.122B − $391.035B");
  assert.equal(view.result, "−$145.913 billion");
  assert.equal(view.advantage, "Apple revenue advantage: $145.913B");
  assert.equal(calc.value, "-1.45913E+11");
  const later = {...apple, period:{fy:2025, fp:"FY"}};
  const growth = comparison({formula:"(second − first) / first × 100", value:"10", unit:"percent"}, [apple, later]);
  assert.equal(growth.title, "Revenue growth — FY2024 to FY2025");
  assert.match(growth.description, /Apple revenue \(FY2025\).*Apple revenue \(FY2024\)/);
  assert.equal(growth.result, "10%");
  assert.equal(growth.advantage, null);
});

test("translates real execution stages and distinguishes candidates from used evidence", () => {
  assert.equal(stageLabel("resolve", 0), "Understand the question");
  assert.equal(stageLabel("generate", 0), "Select filing evidence for the answer");
  assert.equal(stageLabel("generate", 1), "Draft findings with the configured model");
  assert.equal(stageLabel("verify_citations", 0), "Verify findings against sources");
  assert.equal(outcomeLabel("claim_rejected"), "Some proposed claims did not pass verification");
  const map = {matched:{issuer:"Apple"}, unused:{issuer:"Microsoft"}};
  const event = {stage:"search_filings", evidence_ids:["matched", "unresolved", "unused", "matched"]};
  const candidates = evidenceStatus(event, map, new Set(["matched"]));
  assert.equal(candidates.unresolved, 1);
  assert.deepEqual(candidates.entries.map(({label}) => label), ["Candidate also used in answer", "Candidate only"]);
  const verified = evidenceStatus({...event, stage:"verify_citations"}, map, new Set(["matched"]));
  assert.equal(verified.entries[0].label, "Used in answer");
});

test("renders human-readable execution details without raw identifiers or controls", () => {
  const fs = require("node:fs");
  const vm = require("node:vm");
  const frontend = fs.readFileSync(require.resolve("../site/research/workspace.js"), "utf8");
  const render = frontend.slice(frontend.indexOf("function executionDetails("), frontend.indexOf("function researchForm("));
  const nodes = [];
  const el = (_parent, tag, text = "", cls) => {
    nodes.push({tag, text, cls});
    return {};
  };
  const {format, date, fiscal: period} = CPAI_PRESENTATION;
  const trace = {
    run_id: "b32b7a70-7279-4096-b34a-382128e992e3", model: "internal-model-id",
    status: "answered", generation_attempts: 0, tool_calls: 2, elapsed_ms: 375,
    cost_micro_usd: 0, events: [{stage: "financial_tools", outcome: "ok", elapsed_ms: 57, evidence_ids: ["a".repeat(64)]}],
  };
  const context = {
    el, trace, format, date, period, stageLabel, outcomeLabel, evidenceStatus,
    filingIndex: {}, detail: (parent, label) => el(parent, "summary", label),
  };
  vm.runInNewContext(render + "\nexecutionDetails(null, {trace, highlights: [], findings: [], series: [], evidence: {}});", context);
  const text = nodes.map(node => node.text).join(" ");
  assert.match(text, /Execution details.*Answered.*375 ms.*Retrieve financial data.*57 ms.*Source evidence/);
  assert.doesNotMatch(text, /technical trace|Download|b32b7a70|internal-model-id|a{64}/i);
  assert.equal(nodes.some(node => node.tag === "pre" || node.cls === "advanced-trace"), false);
  assert.equal(trace.events[0].evidence_ids[0], "a".repeat(64));
});
