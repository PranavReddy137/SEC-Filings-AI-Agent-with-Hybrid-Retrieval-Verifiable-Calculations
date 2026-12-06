"""One owner-approved, offline comparison on frozen development questions."""

import json
import os
import resource
import signal
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import monotonic, time

from cpai.agent import generation as gen
from cpai.agent.harness import TIME_CAP, run_agent
from cpai.agent.research import SCOPED_GENERATION, local_disclosure_search
from cpai.budget import Approval, Tokens
from cpai.data.models import digest
from cpai.retrieval import postgres
from cpai.sec.acquire import Cache
from cpai.sec.corpus import SecStore

from .dataset import Dataset
from .grade import grade, quote_span
from .prepare import DEV
from .run import CORPUS, SERVING, SearchLog, alarm
from .session import PID, POSTGRES, SOCKET, disk_bytes, interrupt
from .source import Sources, matches

RUN = "cpai-p0-1"
ROOT = Path(".local/cpai-p0") / RUN
DATASET_SHA = "a20376c6c4fb4f63455abd06087f1d65e119a5024dcf70bbd650395e03af92b7"
WALL = 900
DISK = 256 * 1024**2
NARRATIVE = ("d01", "d02", "d15", "d16", "d45", "d46")
CONTROLS = ("d19", "d09", "d35", "d095", "d091", "d06", "d074")
MARGIN = "Compare Apple and Microsoft operating margins for FY2024"


def worker() -> None:
    if not SOCKET.is_socket() or digest(DEV.read_bytes()) != DATASET_SHA:
        raise RuntimeError("native prerequisites missing")
    dataset = Dataset.model_validate_json(DEV.read_bytes())
    cases = {case.id: case for case in dataset.cases}
    store = SecStore(Cache())
    snapshot = store.active()
    if snapshot.id != CORPUS or postgres.active().id != SERVING:
        raise RuntimeError("serving pins changed")
    sources = Sources(store, snapshot)
    base = local_disclosure_search(store, snapshot, "scoped-fixed")
    recover = local_disclosure_search(store, snapshot, "scoped-fixed", recovery=True)
    models = {
        "selector": gen.LocalGenerator(RUN + "-selector"),
        "deterministic": gen.DeterministicGenerator(),
        "synthesis": gen.LocalSynthesisGenerator(RUN + "-synthesis"),
    }
    signal.signal(signal.SIGALRM, alarm)
    with (ROOT / "executions.jsonl").open("x") as stream:
        for case_id in (*NARRATIVE, *CONTROLS, "margin"):
            case = cases.get(case_id)
            question = case.question if case else MARGIN
            primary_cache: dict = {}
            recovery_cache: dict = {}
            arms = tuple(models) if case_id in NARRATIVE else ("deterministic",)
            for arm in arms:
                rows: list = []
                initial = SearchLog(base, primary_cache, rows, Counter())
                recovery = SearchLog(recover, recovery_cache, rows, Counter())
                signal.setitimer(signal.ITIMER_REAL, TIME_CAP)
                try:
                    run = run_agent(
                        question,
                        store,
                        snapshot,
                        initial,
                        models[arm],
                        mode="mock" if arm == "deterministic" else "local",
                        retrieval_profile="scoped-fixed",
                        as_of=case.as_of if case else cases["d19"].as_of,
                        availability=case.availability if case else "observed",
                        vintage=case.vintage if case else "original",
                        recovery_search=recovery,
                    )
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                scored = run
                # The frozen rubric predates the more specific unsupported-request status.
                if run.trace.status == "unsupported":
                    scored = run.model_copy(
                        update={"trace": run.trace.model_copy(update={"status": "abstained"})}
                    )
                archived_grade = grade(case, scored, rows, sources, invalid=False) if case else None
                candidate_ids = {
                    key
                    for e in run.trace.events
                    if e.stage == "candidate_pack"
                    for key in e.evidence_ids
                }
                from cpai.agent.routing import plan_research
                from cpai.agent.verification import eligible_quotes

                candidate_groups = None
                if case and case.narrative and run.result:
                    plan = plan_research(
                        question,
                        snapshot.acquisition,
                        as_of=case.as_of,
                        availability=case.availability,
                        vintage=case.vintage,
                    )
                    candidates = eligible_quotes(plan, snapshot, run.result)
                    candidate_groups = [
                        sum(
                            any(
                                c.claim.citation.id in candidate_ids
                                and matches(group, (quote_span(c.claim),))
                                for c in candidates
                            )
                            for group in case.narrative
                        ),
                        len(case.narrative),
                    ]
                stream.write(
                    json.dumps(
                        {
                            "id": case_id,
                            "arm": arm,
                            "question": question,
                            "response": run.response(),
                            "trace": run.trace.model_dump(mode="json"),
                            "candidate_groups": candidate_groups,
                            "grade": archived_grade,
                        }
                    )
                    + "\n"
                )
                stream.flush()
                print(case_id, arm, run.trace.status, run.trace.elapsed_ms, flush=True)
    if store.active().id != CORPUS or postgres.active().id != SERVING:
        raise RuntimeError("postflight serving pins changed")
    (ROOT / "resources.json").write_text(
        json.dumps(
            {
                "worker_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "child_peak_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                "retrieval_generation": SCOPED_GENERATION,
            }
        )
        + "\n"
    )


def session() -> None:
    # The operator supplies this receipt only after explicit bounded approval.
    request = Path(".local/cpai-p0") / f"{RUN}-owner-approval.json"
    authorization = json.loads(request.read_bytes()) if request.is_file() else {}
    expires = authorization.pop("expires_at", None)
    if (
        type(expires) is not int
        or expires < int(time()) + WALL
        or authorization
        != {
            "run": RUN,
            "approved": True,
            "wall_seconds": WALL,
            "max_model_calls": 12,
            "cost_usd": 0,
        }
    ):
        raise ValueError("fresh bounded owner approval required")
    if (
        PID.exists()
        or SOCKET.exists()
        or not Path(".local/cpai-pg/provisioned").is_file()
        or digest(DEV.read_bytes()) != DATASET_SHA
    ):
        raise RuntimeError("expected frozen dataset and stopped provisioned cluster")
    os.umask(0o077)
    ROOT.mkdir(parents=True, mode=0o700)
    now = int(time())
    began = monotonic()
    allocated = disk_bytes()
    for arm, input_cap, output_cap, scope in (
        ("selector", gen.INPUT_CAP, gen.OUTPUT_CAP, gen.SCOPE_DIGEST),
        (
            "synthesis",
            gen.SYNTHESIS_INPUT_CAP,
            gen.SYNTHESIS_OUTPUT_CAP,
            gen.SYNTHESIS_SCOPE_DIGEST,
        ),
    ):
        scope_id = f"{RUN}-{arm}"
        policy = Approval(
            scope_id=scope_id,
            approval_ref="cpai-p0-1-owner-bounded",
            status="approved",
            provider="llama-cpp",
            revision=gen.REVISION_ID,
            task="generate",
            scope_digest=scope,
            price_id=gen.PRICE.price_id,
            effective_at=now,
            expires_at=now + WALL - TIME_CAP,
            max_per_call=Tokens(input=input_cap, output=output_cap, reasoning=0),
            max_total=Tokens(input=6 * input_cap, output=6 * output_cap, reasoning=0),
            max_requests=6,
            max_retries=0,
            max_concurrent=1,
            wall_seconds=TIME_CAP,
            batch_limit=0,
        )
        with (Path(".local/approvals") / f"{scope_id}.json").open("x") as file:
            file.write(f"[{policy.model_dump_json()}]\n")
    process = None
    code = 1
    env = {
        "PATH": os.defpath,
        "PYTHONPATH": ".local/cpai-m2/site-packages",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "UV_OFFLINE": "true",
        "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGGRAPH_TELEMETRY_ENABLED": "false",
        "TOKENIZERS_PARALLELISM": "false",
    }
    try:
        subprocess.run([*POSTGRES, "start"], check=True, timeout=30, env=env)
        with (ROOT / "session.log").open("x") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "audits.m4.p0_session", "_worker"],
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
            while True:
                try:
                    code = process.wait(timeout=4)
                    break
                except subprocess.TimeoutExpired:
                    if monotonic() - began >= WALL - 35 or disk_bytes() - allocated >= DISK:
                        raise RuntimeError("native session resource cap") from None
    finally:
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        if PID.exists():
            subprocess.run([*POSTGRES, "stop"], check=True, timeout=25, env=env)
        receipt = {
            "seconds": monotonic() - began,
            "incremental_disk_bytes": disk_bytes() - allocated,
            "exit_code": code,
            "stopped": not PID.exists() and not SOCKET.exists(),
            "cost_usd": 0,
        }
        (ROOT / "session.json").write_text(json.dumps(receipt) + "\n")
        print(json.dumps(receipt), flush=True)
    if code or not receipt["stopped"]:
        raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1:] == ["_worker"]:
        worker()
    elif sys.argv[1:] == [RUN]:
        signal.signal(signal.SIGINT, interrupt)
        signal.signal(signal.SIGTERM, interrupt)
        session()
    else:
        raise SystemExit("Requires the separately owner-approved cpai-p0-1 window.")
