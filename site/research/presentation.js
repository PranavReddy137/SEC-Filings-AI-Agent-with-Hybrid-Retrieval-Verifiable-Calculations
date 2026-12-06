"use strict";

// All financial text is rendered from decimal digits. Only chart coordinates
// may use binary floating point, and the original values never get rewritten.
globalThis.CPAI_PRESENTATION = (() => {
  const units = new Set(Intl.supportedValuesOf("currency"));
  const scales = [[12, "trillion", "T"], [9, "billion", "B"], [6, "million", "M"]];

  function decimal(value, scale = 0) {
    const match = /^([+−-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:e([+-]?\d+))?$/i.exec(
      String(value ?? "").trim()
    );
    if (!match) return null;
    const exponent = Number(match[5] ?? 0) + scale;
    if (!Number.isInteger(exponent) || Math.abs(exponent) > 1000) return null;
    const whole = match[2] ?? "";
    const digits = whole + (match[3] ?? match[4] ?? "");
    const position = whole.length + exponent;
    const padded = digits.padStart(digits.length + Math.max(0, -position), "0").padEnd(Math.max(0, position), "0");
    const split = Math.max(0, position);
    return {
      whole: padded.slice(0, split).replace(/^0+/, "") || "0",
      fraction: padded.slice(split).replace(/0+$/, ""),
      negative: /[-−]/.test(match[1]) && /[1-9]/.test(digits),
    };
  }

  function format(value, unit = "", style = "prose", absolute = false) {
    const amount = decimal(value);
    if (!amount) return "Unavailable";
    const normalized = unit.toLowerCase().replace(/[ -]+/g, "_");
    const perShare = /^(.*?)\s*(?:\/\s*shares?|\s+per\s+share|_per_share)$/i.exec(unit);
    const currency = (perShare?.[1] ?? unit).toUpperCase();
    const monetary = units.has(currency);
    const sign = amount.negative && !absolute ? "−" : "";
    const scale = monetary && !perShare && style !== "exact"
      ? scales.find(([places]) => amount.whole.length > places)
      : null;
    const shown = scale ? decimal(value, -scale[0]) : amount;
    const fraction = scale ? shown.fraction.padEnd(3, "0") : shown.fraction;
    const whole = shown.whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    const number = whole + (fraction ? "." + fraction : "");
    if (monetary) {
      const symbol = currency === "USD" ? "$" : currency + " ";
      const suffix = perShare ? " per share" : scale ? (style === "compact" ? scale[2] : " " + scale[1]) : "";
      return sign + symbol + number + suffix;
    }
    const suffix = {
      percent: "%", "%": "%", percentage_points: style === "compact" ? " pp" : " percentage points",
      ratio: "×", x: "×", "×": "×", count: "", counts: "", shares: " shares",
      basis_points: " bps", per_share: " per share",
    }[normalized] ?? (unit ? " " + unit.replaceAll("_", " ") : "");
    return sign + number + suffix;
  }

  function prose(text) {
    // Only transform amounts with explicit units in generated text.
    return text.replace(/\b([A-Z]{3}) ([-−+]?(?:\d[\d,]*)(?:\.\d+)?(?:e[+-]?\d+)?)( million| billion| trillion)?\b/gi,
      (original, unit, value, scale) => {
        if (!units.has(unit.toUpperCase()) || unit !== unit.toUpperCase()) return original;
        const power = {million: 6, billion: 9, trillion: 12}[scale?.trim().toLowerCase()] ?? 0;
        const expanded = decimal(value.replaceAll(",", ""), power);
        if (!expanded) return original;
        return format((expanded.negative ? "-" : "") + expanded.whole + (expanded.fraction ? "." + expanded.fraction : ""), unit);
      }).replace(/(?<![\w.$])([-+−]?\d+(?:\.\d+)?[eE][+-]?\d+)\s*(%|percentage points\b|[A-Z]{3}\b)/g,
      (original, amount, unit) => units.has(unit) || unit === "%" || unit === "percentage points"
        ? format(amount, unit) : original);
  }

  const dateFormatter = new Intl.DateTimeFormat("en-US", {year:"numeric", month:"short", day:"numeric", timeZone:"UTC"});
  function date(value) {
    return value && /^\d{4}-\d{2}-\d{2}$/.test(value) ? dateFormatter.format(new Date(value)) : (value ?? "Unavailable");
  }
  function fiscal(period) {
    return period.fp === "FY" ? `FY${period.fy}` : `FY${period.fy} ${period.fp}`;
  }

  function comparison(calc, [first, second]) {
    const firstPeriod = fiscal(first.period), secondPeriod = fiscal(second.period);
    const samePeriod = firstPeriod === secondPeriod;
    const label = row => `${row.issuer} ${row.metric.toLowerCase()}${samePeriod ? "" : " (" + fiscal(row.period) + ")"}`;
    const growth = calc.formula === "(second − first) / first × 100";
    const a = format(first.exact, first.unit, "compact");
    const b = format(second.exact, second.unit, "compact");
    const result = format(calc.value, calc.unit);
    const math = growth ? `(${b} − ${a}) ÷ ${a} × 100` : `${b} − ${a}`;
    const description = growth ? `(${label(second)} − ${label(first)}) ÷ ${label(first)} × 100`
      : `${label(second)} − ${label(first)}`;
    const value = decimal(calc.value);
    const leader = !growth && samePeriod && first.issuer !== second.issuer && value &&
      (value.whole !== "0" || value.fraction) ? (value.negative ? first.issuer : second.issuer) : null;
    return {
      title: `${first.metric} ${growth ? "growth" : first.issuer === second.issuer ? "change" : "comparison"} — ${samePeriod ? firstPeriod : firstPeriod + " to " + secondPeriod}`,
      operands: [`${label(first)}: ${a}`, `${label(second)}: ${b}`],
      description, math, result,
      advantage: leader ? `${leader} ${first.metric.toLowerCase()} advantage: ${format(calc.value, calc.unit, "compact", true)}` : null,
    };
  }

  const stageLabels = {
    resolve: "Understand the question", financial_tools: "Retrieve financial data",
    search_filings: "Find relevant filing passages", recover_evidence: "Look for supporting evidence again",
    assess: "Check evidence coverage", candidate_pack: "Prepare evidence for the answer",
    verify_citations: "Verify findings against sources", terminal: "Complete the research run",
  };
  const outcomeLabels = {
    financial: "Financial research", disclosure: "Disclosure research", combined: "Financial and disclosure research",
    ok: "Completed", no_evidence: "No eligible evidence found", retrieval_unavailable: "Filing search unavailable",
    answered: "Answered", partial: "Partial answer", abstained: "Evidence unavailable",
    unsupported: "Unsupported request", unsupported_question: "Outside supported filing research",
    clarification_required: "Clarification needed", period_required: "Fiscal period needed",
    issuer_required: "Company needed", ambiguous_scope: "Scope needs clarification",
    failed: "Execution failed", claim_rejected: "Some proposed claims did not pass verification",
    missing_support: "Supporting evidence is missing", tool_limit: "Tool call limit reached",
    deadline_exceeded: "Execution deadline reached", generation_deadline: "Model deadline reached",
    generation_invalid_response: "Model response could not be used",
  };
  function stageLabel(stage, attempts) {
    if (stage === "generate") return attempts ? "Draft findings with the configured model" : "Select filing evidence for the answer";
    return stageLabels[stage] ?? "Research step";
  }
  const outcomeLabel = outcome => Object.hasOwn(outcomeLabels, outcome)
    ? outcomeLabels[outcome] : "Outcome details unavailable";

  function evidenceStatus(event, evidence, used) {
    const candidates = ["search_filings", "recover_evidence", "assess", "candidate_pack"].includes(event.stage);
    const ids = [...new Set(event.evidence_ids ?? [])];
    return {
      entries: ids.filter(id => Object.hasOwn(evidence, id)).map(id => ({
        id, source: evidence[id], label: candidates ? (used.has(id) ? "Candidate also used in answer" : "Candidate only")
          : used.has(id) ? "Used in answer" : "Retrieved source",
      })),
      unresolved: ids.filter(id => !Object.hasOwn(evidence, id)).length,
      candidates,
    };
  }

  return {format, prose, date, fiscal, comparison, stageLabel, outcomeLabel, evidenceStatus};
})();
