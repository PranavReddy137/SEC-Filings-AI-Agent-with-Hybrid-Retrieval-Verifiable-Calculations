"""Finite, request-local LangGraph workflow for the research CLI."""

from collections import Counter
from collections.abc import Callable
from datetime import date
from time import monotonic
from typing import Literal, TypedDict, cast
from uuid import UUID, uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from cpai.budget import BudgetError
from cpai.contracts import Contract
from cpai.data.models import DataError, FiscalPeriod, Vintage
from cpai.sec.corpus import Availability, SecSnapshot, SecStore
from cpai.sec.scope import SecFiling

from .answer import Finding, ResearchAnswer, assemble, company_name
from .generation import (
    INPUT_CAP,
    OUTPUT_CAP,
    SYNTHESIS_INPUT_CAP,
    SYNTHESIS_OUTPUT_CAP,
    DeterministicGenerator,
    Draft,
    Generator,
    LocalSynthesisGenerator,
    SynthesisDraft,
)
from .research import (
    DisclosureSearch,
    FinancialPoint,
    ResearchResult,
    RetrievalProfile,
    execute_research,
)
from .routing import ResearchPlan, plan_research
from .verification import (
    Candidate,
    QuoteClaim,
    eligible_quotes,
    model_passages,
    verify_financial,
    verify_quotes,
)
from .wording import compose_proposition, verify_wording

TIME_CAP = 30
MAX_TOOLS = 8
Status = Literal[
    "answered",
    "partial",
    "abstained",
    "unsupported",
    "clarification_required",
    "infrastructure_unavailable",
    "failed",
]
INFRASTRUCTURE = frozenset(
    {
        "retrieval_unavailable",
        "generation_assets_missing",
        "generation_assets_mismatch",
        "generation_runtime_failed",
        "generation_unavailable",
    }
)


class Event(Contract):
    stage: str
    elapsed_ms: int
    outcome: str = "ok"
    evidence_ids: tuple[str, ...] = ()
    accession: str | None = None
    candidates: int | None = None
    obligations: tuple[str, ...] = ()
    rejections: tuple[str, ...] = ()
    rejected: int | None = None
    generation: str | None = None
    ranks: tuple[tuple[str, float], ...] = ()


class RunTrace(Contract):
    schema_version: Literal[1] = 1
    run_id: UUID
    snapshot: str
    provider_mode: Literal["mock", "local"]
    model: str
    retrieval_profile: RetrievalProfile
    route: str | None
    status: Status
    reason: str | None
    tool_calls: int
    generation_attempts: int
    elapsed_ms: int
    max_input_tokens: int = INPUT_CAP
    max_output_tokens: int = OUTPUT_CAP
    cost_micro_usd: Literal[0] = 0
    events: tuple[Event, ...]


class AgentRun(Contract):
    result: ResearchResult | None
    claims: tuple[QuoteClaim, ...] = ()
    answer: ResearchAnswer = ResearchAnswer()
    trace: RunTrace

    def response(self) -> dict[str, object]:
        gathered = (
            self.result.model_dump(mode="json", exclude={"disclosures"}) if self.result else {}
        )
        return {
            **gathered,
            "status": self.trace.status,
            "reason": self.trace.reason,
            "run_id": str(self.trace.run_id),
            "narrative_claims": [claim.model_dump(mode="json") for claim in self.claims],
            "answer": self.answer.model_dump(mode="json"),
            "disclosure_gaps": [
                {
                    "ticker": row.ticker,
                    "period": row.period.model_dump(mode="json"),
                    "reason": row.gap,
                }
                for row in (self.result.disclosures if self.result else ())
                if row.gap
            ],
            "trace": self.trace.model_dump(mode="json"),
        }


class State(TypedDict, total=False):
    plan: ResearchPlan
    result: ResearchResult
    candidates: tuple[Candidate, ...]
    draft: Draft | SynthesisDraft
    claims: tuple[QuoteClaim, ...]
    answer: ResearchAnswer
    reason: str
    status: Status


class ToolLimit(RuntimeError):
    pass


def run_agent(
    question: str,
    store: SecStore,
    snapshot: SecSnapshot,
    search: DisclosureSearch,
    generator: Generator,
    *,
    mode: Literal["mock", "local"],
    retrieval_profile: RetrievalProfile,
    as_of: date,
    availability: Availability = "observed",
    vintage: Vintage = "original",
    clock: Callable[[], float] = monotonic,
    seconds: float = TIME_CAP,
    run_id: UUID | None = None,
    recovery_search: DisclosureSearch | None = None,
) -> AgentRun:
    started = clock()
    deadline = started + min(seconds, TIME_CAP)
    events: list[Event] = []
    run_id = run_id or uuid4()
    tools = attempts = 0
    route = None

    def check() -> None:
        if clock() >= deadline:
            raise TimeoutError

    def dispatch() -> None:
        nonlocal tools
        check()
        if tools >= MAX_TOOLS:
            raise ToolLimit
        tools += 1

    def event(stage: str, tick: float, outcome: str = "ok", **fields: object) -> None:
        events.append(
            Event.model_validate(
                {
                    "stage": stage,
                    "elapsed_ms": max(0, round((clock() - tick) * 1000)),
                    "outcome": outcome,
                    **fields,
                }
            )
        )

    def resolve(state: State) -> State:
        nonlocal route
        check()
        tick = clock()
        plan = plan_research(
            question,
            snapshot.acquisition,
            as_of=as_of,
            availability=availability,
            vintage=vintage,
        )
        route = plan.route
        event("resolve", tick, plan.issue or route)
        return {"plan": plan}

    def scoped_search(
        text: str, filing: SecFiling, cutoff: date, *, recovery: bool = False
    ) -> tuple[dict[str, object], ...]:
        dispatch()
        tick = clock()
        stage = "recover_evidence" if recovery else "search_filings"
        backend = recovery_search if recovery and recovery_search is not None else search
        try:
            rows = backend(text, filing, cutoff)
        except (OSError, ValueError):
            event(stage, tick, "retrieval_unavailable", accession=filing.accession)
            raise
        check()
        event(
            stage,
            tick,
            "ok" if rows else "no_evidence",
            accession=filing.accession,
            evidence_ids=tuple(str(row["chunk_id"]) for row in rows if "chunk_id" in row),
            generation=rows[0].get("generation") if rows else None,
            ranks=tuple(
                (str(row["chunk_id"]), score)
                for row in rows
                if "chunk_id" in row and isinstance(score := row.get("rrf_score"), float)
            ),
        )
        return rows

    def gather(state: State) -> State:
        plan = state["plan"]
        if plan.measure:
            dispatch()
        tick = clock()
        result = execute_research(store, snapshot, plan, scoped_search, check=check)
        check()
        if plan.measure:
            ids = tuple(
                dict.fromkeys(
                    block.id
                    for pt in result.financial
                    for operand in pt.operands
                    for block in operand.selection.evidence
                )
            )
            event("financial_tools", tick, "ok" if ids else "no_evidence", evidence_ids=ids[:100])
        return {"result": result}

    def assess(state: State) -> State:
        check()
        tick = clock()
        plan, result = state["plan"], state["result"]
        candidates = eligible_quotes(plan, snapshot, result)
        covered = Counter(key for c in candidates for key in c.obligations)
        first_sections: dict[tuple[str | None, FiscalPeriod | None], set[object]] = {
            (d.ticker, d.period): {row.get("item") for row in d.evidence[:3]}
            for d in result.disclosures
        }
        missing = next(
            (
                o
                for o in plan.obligations
                if o.kind == "disclosure"
                and (
                    covered[o.id] < o.min_claims
                    or (o.item and o.item not in first_sections.get((o.ticker, o.period), set()))
                )
            ),
            None,
        )
        event(
            "assess",
            tick,
            candidates=len(candidates),
            evidence_ids=tuple(c.claim.citation.id for c in candidates),
            obligations=tuple(sorted(covered)),
        )
        if missing and recovery_search and tools < MAX_TOOLS - 1:
            filing = next(f for f in plan.filings if f.accession == missing.accession)
            for index, disclosure in enumerate(result.disclosures):
                if (
                    disclosure.ticker != missing.ticker
                    or disclosure.period != missing.period
                    or disclosure.gap not in (None, "no_evidence")
                ):
                    continue
                try:
                    rows = scoped_search(
                        missing.question or "", filing, result.effective_cutoff, recovery=True
                    )
                except (OSError, ValueError):
                    break
                merged = {str(row.get("chunk_id")): row for row in (*rows, *disclosure.evidence)}
                updated = disclosure.model_copy(
                    update={
                        "evidence": tuple(merged.values()),
                        "gap": None if merged else disclosure.gap,
                    },
                )
                result = result.model_copy(
                    update={
                        "disclosures": (
                            *result.disclosures[:index],
                            updated,
                            *result.disclosures[index + 1 :],
                        )
                    }
                )
                candidates = eligible_quotes(plan, snapshot, result)
                break
        event(
            "candidate_pack",
            tick,
            candidates=len(candidates),
            evidence_ids=tuple(c.claim.citation.id for c in candidates),
            obligations=tuple(sorted({key for c in candidates for key in c.obligations})),
        )
        return {"candidates": candidates, "result": result}

    def draft(state: State) -> State:
        nonlocal attempts
        check()
        tick = clock()
        attempts += not isinstance(generator, DeterministicGenerator)
        disclosure = state["plan"].disclosure
        assert disclosure is not None
        try:
            propose = (
                generator.synthesize
                if isinstance(generator, LocalSynthesisGenerator | DeterministicGenerator)
                else generator.select
            )
            proposal = propose(
                disclosure,
                model_passages(state["candidates"]),
                run_id,
                deadline,
            )
        except TimeoutError:
            event("generate", tick, "generation_deadline")
            return {"reason": "generation_deadline"}
        except BudgetError as exc:
            event("generate", tick, exc.code.value)
            return {"reason": exc.code.value}
        except DataError as exc:
            reason = (
                str(exc)
                if str(exc)
                in {
                    "generation_input_limit",
                    "generation_assets_missing",
                    "generation_assets_mismatch",
                    "generation_runtime_failed",
                }
                else "generation_unavailable"
            )
            event("generate", tick, reason)
            return {"reason": reason}
        except (OSError, ValueError):
            check()
            event("generate", tick, "generation_invalid_response")
            return {"reason": "generation_invalid_response"}
        check()
        event("generate", tick, "ok")
        return {"draft": proposal}

    def verify(state: State) -> State:
        plan, result = state["plan"], state["result"]
        if plan.route in ("clarify", "abstain"):
            status: Status = "clarification_required" if plan.route == "clarify" else "unsupported"
            return {"status": status, "reason": plan.issue or "unsupported_question"}
        dispatch()
        tick = clock()
        points, calculations, numeric_rejections = verify_financial(plan, snapshot, result)
        proposal = state.get("draft")
        options = state["candidates"]
        names = {issuer.ticker: issuer.name for issuer in snapshot.acquisition.issuers}
        verified_text: dict[int, str] = {}
        rejections = []
        if isinstance(proposal, SynthesisDraft):
            selected = []
            for ix, message in proposal.claims:
                if not 1 <= ix <= len(options):
                    rejections.append("evidence_id_out_of_scope")
                    continue
                claim = options[ix - 1].claim
                ticker = claim.citation.ticker
                wording = verify_wording(message, claim.quote, (ticker, names[ticker]))
                if wording == "semantic_support_unestablished":
                    rejections.append(wording)
                    continue
                selected.append(ix)
                if wording == "verified_paraphrase":
                    verified_text[ix] = message
        else:
            selected = proposal.selected if proposal else []
        rejected_text = len(rejections)
        claims, quote_rejections = verify_quotes(options, selected)
        quote_rejections += rejected_text
        count = numeric_rejections + quote_rejections
        event(
            "verify_citations",
            tick,
            "claim_rejected" if count else "ok",
            rejected=count,
            rejections=tuple(rejections),
            evidence_ids=tuple(c.citation.id for c in claims),
        )
        candidates_by_id = {c.claim.citation.id: c for c in options}
        prose = {options[ix - 1].claim.citation.id: text for ix, text in verified_text.items()}
        narrative = tuple(
            Finding(
                text=(
                    prose[claim.citation.id]
                    if claim.citation.id in prose and prose[claim.citation.id] != claim.quote
                    else compose_proposition(
                        claim.quote, company_name(names[claim.citation.ticker])
                    )
                ),
                citation=claim.citation,
                wording=(
                    "verified_paraphrase" if claim.citation.id in prose else "source_rendering"
                ),
                obligations=candidates_by_id[claim.citation.id].obligations,
                evidence_ids=(claim.citation.id,),
            )
            for claim in claims
        )
        gaps: dict[str, str] = {}
        disclosure_gaps: dict[tuple[str | None, FiscalPeriod | None], str | None] = {
            (d.ticker, d.period): d.gap for d in result.disclosures
        }
        points_by_scope: dict[
            tuple[str | None, FiscalPeriod | None, tuple[str, ...]], FinancialPoint
        ] = {(p.ticker, p.period, tuple(o.metric for o in p.operands)): p for p in points}
        metric_by_id = {p.id: tuple(o.metric for o in p.operands) for p in points}
        reason: str | None
        for obligation in plan.obligations:
            scope = (obligation.ticker, obligation.period)
            if obligation.kind == "disclosure":
                reason = disclosure_gaps.get(scope)
                if (
                    not reason
                    and sum(obligation.id in n.obligations for n in narrative)
                    < obligation.min_claims
                ):
                    reason = state.get("reason") or "disclosure_coverage_incomplete"
            elif obligation.kind == "financial":
                point = points_by_scope.get((*scope, obligation.metrics))
                reason = None
                if point and point.gap:
                    reason = next(
                        (o.selection.reason for o in point.operands if o.selection.reason),
                        point.gap,
                    )
            else:
                reason = next(
                    (
                        calc.gap
                        for calc in calculations
                        if calc.gap and metric_by_id.get(calc.inputs[0]) == obligation.metrics
                    ),
                    None,
                )
            if reason:
                gaps[obligation.id] = reason
        answer = assemble(plan, points, calculations, narrative, gaps, names)
        if not answer.findings and "unavailable_at_cutoff" in answer.limitations:
            answer = answer.model_copy(
                update={
                    "conclusion": f"The requested filing was unavailable at the "
                    f"{result.effective_cutoff.isoformat()} cutoff under the "
                    "selected availability policy."
                }
            )
        if rejected_text:
            answer = answer.model_copy(
                update={"limitations": (*answer.limitations, "unsupported_generated_claim")}
            )
        some = bool(answer.findings)
        gap = count > 0 or any(not obligation.covered for obligation in answer.coverage)
        check()
        unavailable = state.get("reason") in INFRASTRUCTURE or any(
            e.outcome == "retrieval_unavailable" for e in events
        )
        status = (
            ("partial" if gap else "answered")
            if some
            else "infrastructure_unavailable"
            if unavailable
            else "abstained"
        )
        reason = state.get("reason") or (
            "claim_rejected"
            if count
            else "retrieval_unavailable"
            if unavailable
            else "missing_support"
            if gap or not some
            else None
        )
        updates: State = {
            "status": status,
            "claims": claims,
            "answer": answer,
            "result": result.model_copy(
                update={"financial": points, "calculations": calculations},
            ),
        }
        if reason:
            updates["reason"] = reason
        return updates

    graph: StateGraph[State, None, State, State] = StateGraph(State)
    graph.add_node("resolve", resolve)
    graph.add_node("gather", gather)
    graph.add_node("assess", assess)
    graph.add_node("generate", draft)
    graph.add_node("verify", verify)
    graph.add_edge(START, "resolve")
    graph.add_edge("resolve", "gather")
    graph.add_edge("gather", "assess")
    graph.add_conditional_edges(
        "assess",
        lambda state: "generate" if state["candidates"] else "verify",
        ["generate", "verify"],
    )
    graph.add_edge("generate", "verify")
    graph.add_edge("verify", END)
    try:
        config: RunnableConfig = {"recursion_limit": 8, "callbacks": []}
        seed: State = {}
        with tracing_context(enabled=False):
            final = cast(State, graph.compile().invoke(seed, config))
        check()
    except TimeoutError:
        final = {"status": "failed", "reason": "deadline_exceeded"}
    except ToolLimit:
        final = {"status": "failed", "reason": "tool_limit"}
    status = final["status"]
    reason = final.get("reason")
    event("terminal", started, status)
    trace = RunTrace(
        run_id=run_id,
        snapshot=snapshot.id,
        provider_mode=mode,
        model=generator.profile,
        retrieval_profile=retrieval_profile,
        route=route,
        status=status,
        reason=reason,
        tool_calls=tools,
        generation_attempts=attempts,
        max_input_tokens=SYNTHESIS_INPUT_CAP
        if isinstance(generator, LocalSynthesisGenerator)
        else INPUT_CAP,
        max_output_tokens=SYNTHESIS_OUTPUT_CAP
        if isinstance(generator, LocalSynthesisGenerator)
        else OUTPUT_CAP,
        elapsed_ms=events[-1].elapsed_ms,
        events=tuple(events),
    )
    return AgentRun(
        result=final.get("result"),
        claims=final.get("claims", ()),
        trace=trace,
        answer=final.get("answer", ResearchAnswer()),
    )
