"""Streamlit filing research client for the local cpai API."""

from datetime import date
from decimal import Decimal
from http.client import HTTPConnection, HTTPException
from urllib.parse import urlsplit

import streamlit as st
from pydantic import ValidationError

from cpai.application import RESPONSE_LIMIT, ErrorResponse, ResearchRequest, ResearchResponse
from cpai.contracts import MAX_QUERY_CHARS, QueryIn, QueryOut
from cpai.data.models import FiscalPeriod
from cpai.sec.acquire import limit_for

EXAMPLES = {
    "Compare operating margins": "Compare Apple and Microsoft operating margins for FY2024",
    "Inspect a disclosure": (
        "What cybersecurity risks did Microsoft disclose in its FY2025 annual report?"
    ),
    "Combine figures and disclosures": (
        "Show Apple FY2025 revenue and summarize its supply chain risks"
    ),
    "Compare annual and quarterly balances": (
        "Find Costco’s year-end 2023 and Q3 FY2024 total assets."
    ),
    "Ask your own question": "",
}
DEFAULT_EXAMPLE = next(iter(EXAMPLES))
OUTCOMES = {
    "answered": "Answered with verified evidence",
    "partial": "Partial answer",
    "abstained": "Abstained · insufficient evidence for this scope",
    "unsupported": "Request outside supported filing research",
    "infrastructure_unavailable": "Local research infrastructure unavailable",
    "clarification_required": "Clarification needed",
    "failed": "Research execution failed",
}
REASONS = {
    "missing_support": "The available filing evidence did not support every part of the question.",
    "issuer_required": "Name the company or include its ticker.",
    "period_required": "Specify a fiscal year and a quarter if applicable.",
    "ambiguous_scope": "Specify the fiscal period for each company or ask separate questions.",
    "filing_outside_inventory": "The requested filing is outside the cached inventory.",
    "unsupported_question": "Try a reported metric or a disclosure with an explicit filing period.",
    "scope_limit": "Use up to two companies and three periods.",
    "generation_assets_missing": "The pinned local model or runtime is missing.",
    "missing_approval": "The configured local generation scope has no current approval.",
    "generation_invalid_response": "Local generation returned an invalid response.",
    "scope_expired": "The local generation approval window expired.",
}


def ask(path: str, payload: str) -> bytes:
    connection = HTTPConnection("127.0.0.1", 8000, timeout=35)
    try:
        connection.request("POST", path, payload.encode(), {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            data = response.read(RESPONSE_LIMIT + 1)
            if len(data) > RESPONSE_LIMIT:
                raise ValueError("The API response exceeded its size limit.")
            if response.status != 200:
                error = ErrorResponse.model_validate_json(data)
                raise ValueError(f"{error.message} Request {error.request_id}")
            return data
    finally:
        connection.close()


def period_name(period: FiscalPeriod) -> str:
    return f"FY{period.fy}" + (f" {period.fp}" if period.fp != "FY" else "")


def amount(value: Decimal | None, unit: str) -> str:
    if value is None:
        return "Unavailable"
    if unit == "percent":
        return f"{value:,f}%"
    if unit == "percentage_points":
        return f"{value:,f} pp"
    if unit == "USD":
        return f"{'−' if value < 0 else ''}${value.copy_abs():,f}"
    return f"{value:,f} {unit}"


def filing_link(url: str) -> None:
    try:
        limit_for(url)
    except ValueError:
        return
    if urlsplit(url).path.startswith("/Archives/edgar/data/"):
        st.link_button("Open original SEC filing", url)


def render_fixture(response: QueryOut) -> None:
    st.subheader("Synthetic fixture result")
    st.info("Mock mode · synthetic values and evidence")
    if response.answer:
        st.text(response.answer)
    else:
        st.text(f"Outcome · {response.status}")
    with st.expander("Fixture evidence and execution"):
        for citation in response.evidence:
            st.text(f"{citation.title} · {citation.id}")
            st.text(f"{citation.period_start} to {citation.period_end}")
        st.json(response.event.model_dump(mode="json"), expanded=False)


def render_research(response: ResearchResponse) -> None:
    trace = response.trace
    retrieval_unavailable = any(event.outcome == "retrieval_unavailable" for event in trace.events)
    infrastructure_issue = retrieval_unavailable or response.reason in {
        "generation_assets_missing",
        "generation_assets_mismatch",
        "generation_runtime_failed",
        "generation_unavailable",
        "missing_approval",
        "scope_expired",
    }
    outcome = OUTCOMES[response.status]
    if infrastructure_issue:
        outcome = (
            "Partial answer · local infrastructure unavailable"
            if response.status == "partial"
            else "Local research infrastructure unavailable"
        )
    st.subheader(outcome)
    if retrieval_unavailable:
        st.warning("Filing retrieval could not run. Check the local PostgreSQL and encoder setup.")
    st.caption(
        f"Filing cutoff {response.as_of} · Effective cutoff {response.effective_cutoff or '—'}"
        f" · {response.availability.replace('_', ' ') if response.availability else '—'}"
    )
    if response.reason and (not retrieval_unavailable or response.reason != "missing_support"):
        st.info(REASONS.get(response.reason, response.reason.replace("_", " ").capitalize()))
    summary = st.columns(3)
    summary[0].metric("Generation", "Mock" if trace.provider_mode == "mock" else "Local Qwen")
    if not trace.generation_attempts:
        st.caption("No generation was invoked for this run.")
    summary[1].metric("Agent time", f"{trace.elapsed_ms / 1000:.2f} s")
    summary[2].metric("Inference cost", "$0.00")
    if response.data_kind == "synthetic_sec_fixture":
        st.warning("Synthetic filing evidence")

    answer_tab, sources_tab, trace_tab = st.tabs(["Answer", "Filing sources", "Execution trace"])
    with answer_tab:
        if response.answer.conclusion:
            st.text(response.answer.conclusion)
        if response.financial:
            st.markdown("#### Financial results")
            st.dataframe(
                [
                    {
                        "Series": f"F{i}",
                        "Company": point.ticker,
                        "Fiscal period": period_name(point.period),
                        "Start": point.period.start,
                        "End": point.period.end,
                        "Value": amount(point.value, point.unit),
                        "Method": point.formula or ", ".join(op.metric for op in point.operands),
                        "Evidence gap": (point.gap or "").replace("_", " "),
                    }
                    for i, point in enumerate(response.financial, 1)
                ],
                hide_index=True,
                width="stretch",
            )
            points = response.financial
            if (
                len(points) > 1
                and all(p.value is not None and p.unit == points[0].unit for p in points)
                and len({(p.formula, tuple(op.metric for op in p.operands)) for p in points}) == 1
            ):
                unit = points[0].unit
                st.bar_chart(
                    [
                        {
                            "Series": f"F{i} · {p.ticker} {period_name(p.period)}",
                            unit: float(p.value),
                        }
                        for i, p in enumerate(points, 1)
                        if p.value is not None
                    ],
                    x="Series",
                    y=unit,
                    x_label="Company and fiscal period",
                    y_label={"percent": "Percent (%)", "USD": "USD ($)"}.get(unit, unit),
                    sort=False,
                )
                st.caption(
                    "Chart uses approximate plotting values. The table preserves exact values."
                )
        if response.calculations:
            st.markdown("#### Verified calculations")
            labels = {p.id: f"F{i}" for i, p in enumerate(response.financial, 1)}
            for calculation in response.calculations:
                operands = ", ".join(labels.get(key, key) for key in calculation.inputs)
                st.text(
                    f"{amount(calculation.value, calculation.unit)} · {calculation.formula}"
                    f" · Inputs {operands}"
                )
        disclosures = [finding for finding in response.answer.findings if finding.citation]
        if disclosures:
            st.markdown("#### Disclosure findings")
            for i, finding in enumerate(disclosures, 1):
                citation = finding.citation
                assert citation is not None
                st.caption(f"N{i} · {citation.ticker} · {period_name(citation.period)}")
                if finding.text != response.answer.conclusion:
                    st.text(finding.text)
                filing_link(citation.url)
        if response.answer.limitations:
            st.caption(
                "Evidence limitations · "
                + ", ".join(item.replace("_", " ") for item in response.answer.limitations)
            )
        for gap in response.disclosure_gaps:
            st.caption(f"{gap.ticker} · {period_name(gap.period)} · {gap.reason.replace('_', ' ')}")
    with sources_tab:
        if not (response.financial or response.narrative_claims):
            st.write("No filing evidence was returned.")
        for i, point in enumerate(response.financial, 1):
            for operand in point.operands:
                selection = operand.selection
                with st.expander(f"F{i} · {point.ticker} · {operand.metric.replace('_', ' ')}"):
                    st.text(amount(selection.value, "USD"))
                    st.caption(f"{period_name(point.period)} · Period end {point.period.end}")
                    if selection.reason:
                        st.text(selection.reason.replace("_", " "))
                    if selection.filing:
                        filing = selection.filing
                        st.caption(f"{filing.form} · Filed {filing.filed_on} · {filing.accession}")
                        filing_link(filing.url)
                    for block in selection.evidence:
                        st.text(block.text)
                        st.text(
                            f"Evidence {block.id} · HTML line {block.source.line}, "
                            f"column {block.source.column} · Row {block.row}, column {block.column}"
                        )
        for i, claim in enumerate(response.narrative_claims, 1):
            loc = claim.citation
            with st.expander(f"N{i} · {loc.ticker} · {loc.item or 'Filing passage'}"):
                st.text(claim.quote)
                st.text(f"Accession {loc.accession} · Characters {loc.start}–{loc.end}")
                st.text(f"Evidence {loc.id} · HTML line {loc.locator.line}:{loc.locator.column}")
                filing_link(loc.url)
    with trace_tab:
        st.caption(f"Request {trace.run_id} · Corpus {trace.snapshot}")
        st.text(f"Route {trace.route or '—'} · {trace.tool_calls} tool calls")
        st.text(f"Model {trace.model} · Retrieval {trace.retrieval_profile}")
        st.caption(
            f"{trace.generation_attempts} generation attempts · Token ceilings "
            f"{trace.max_input_tokens} input / {trace.max_output_tokens} output. "
            "Actual token counts are unavailable."
        )
        for i, event in enumerate(trace.events, 1):
            with st.expander(
                f"{i}. {event.stage.replace('_', ' ').title()} · "
                f"{event.outcome.replace('_', ' ')} · {event.elapsed_ms} ms"
            ):
                st.json(event.model_dump(mode="json", exclude_none=True), expanded=False)


def main() -> None:
    st.set_page_config(page_title="cpai", layout="wide")
    st.title("cpai")
    st.markdown("**Evidence-grounded financial intelligence**")
    st.caption("Research public filings and inspect the evidence behind each result.")

    with st.sidebar:
        st.header("Research settings")
        dataset = st.radio("Evidence collection", ["Local SEC corpus", "Synthetic fixture"])
        fixture = dataset == "Synthetic fixture"
        if not fixture:
            mode = st.radio(
                "Generation mode",
                ["mock", "local"],
                format_func=lambda value: {
                    "mock": "Mock · deterministic excerpts",
                    "local": "Local · Qwen inference",
                }[value],
            )
            cutoff = st.date_input("Filing cutoff", value=date.today(), max_value=date.today())
            availability = st.radio(
                "Filing availability",
                ["observed", "acceptance_approximation"],
                format_func=lambda value: value.replace("_", " ").capitalize(),
                help="Observed uses local capture history. The approximation uses SEC acceptance.",
            )
            vintage = st.radio(
                "Filing edition",
                ["original", "known_as_of"],
                format_func=lambda value: value.replace("_", " ").capitalize(),
            )
            with st.expander("Coverage and limits"):
                st.write(
                    "Questions use cached 10-K and 10-Q filings, a fixed retrieval index and "
                    "an allowlist of reported metrics. Coverage varies by issuer and period."
                )
                st.write(
                    "Mock deterministically selects excerpts. Local uses the pinned Qwen model "
                    "within an approved scope. Both use the same evidence checks."
                )
        st.caption("For research use.")

    if fixture:
        question = st.text_input(
            "Fixture question", "Show fixture revenue", max_chars=MAX_QUERY_CHARS
        )
    else:

        def select_example() -> None:
            st.session_state.research_question = EXAMPLES[st.session_state.example]

        st.selectbox("Example questions", EXAMPLES.keys(), key="example", on_change=select_example)
        if "research_question" not in st.session_state:
            st.session_state.research_question = EXAMPLES[DEFAULT_EXAMPLE]
        question = st.text_area(
            "Research question",
            key="research_question",
            max_chars=MAX_QUERY_CHARS,
            placeholder="Compare Apple and Microsoft operating margins for FY2024",
            height=110,
        )

    if st.button("Run research", type="primary", disabled=not question.strip()):
        st.session_state.pop("result", None)
        try:
            with st.spinner("Checking filing evidence…"):
                if fixture:
                    body = QueryIn(text=question).model_dump_json(include={"text"})
                    st.session_state.result = QueryOut.model_validate_json(ask("/v1/fixture", body))
                else:
                    body = ResearchRequest.model_validate(
                        dict(
                            question=question,
                            as_of=cutoff,
                            mode=mode,
                            availability=availability,
                            vintage=vintage,
                        )
                    ).model_dump_json()
                    st.session_state.result = ResearchResponse.model_validate_json(
                        ask("/v1/research", body)
                    )
        except ValidationError:
            st.error("Enter a valid question and filing cutoff.")
        except (OSError, HTTPException):
            st.error("Local API unavailable at 127.0.0.1:8000. Start it with make serve-api.")
        except ValueError as exc:
            st.error(str(exc))

    result = st.session_state.get("result")
    if fixture and isinstance(result, QueryOut):
        render_fixture(result)
    elif not fixture and isinstance(result, ResearchResponse):
        render_research(result)


if __name__ == "__main__":
    main()
