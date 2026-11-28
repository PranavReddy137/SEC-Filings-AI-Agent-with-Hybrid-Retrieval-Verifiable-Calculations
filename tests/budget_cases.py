import json
from pathlib import Path
from uuid import uuid4

from cpai.budget import (
    Approval,
    ApprovalBook,
    Attempt,
    BudgetLedger,
    FictionalPrice,
    RunBudget,
    Tokens,
)

NOW = 10_000
CEILINGS = Tokens(input=15, output=10, reasoning=10)
USAGE = Tokens(input=5, output=2, reasoning=1)
SCOPE = Approval(
    scope_id="synthetic-scope",
    approval_ref="synthetic-test-only",
    status="approved",
    provider="fictional",
    revision="demo-v1",
    task="generate",
    scope_digest="a" * 64,
    price_id="fictional-v1",
    effective_at=NOW - 1,
    expires_at=NOW + 60,
    max_per_call=CEILINGS,
    max_total=Tokens(input=100, output=100, reasoning=100),
    max_requests=4,
    max_retries=1,
    max_concurrent=2,
    wall_seconds=10,
    batch_limit=200,
)
PRICE = FictionalPrice(
    price_id=SCOPE.price_id,
    revision=SCOPE.revision,
    task=SCOPE.task,
    effective_at=NOW - 1,
    expires_at=NOW + 60,
    input_rate=2,
    output_rate=3,
    reasoning_rate=4,
)


def write_scopes(root: Path, *scopes: Approval) -> None:
    directory = root / "approvals"
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / "scopes.json"
    path.write_text(
        json.dumps([scope.model_dump(mode="json") for scope in scopes]), encoding="utf-8"
    )
    path.chmod(0o600)


def ledger(
    root: Path,
    *,
    now: int = NOW,
    limit: int = 200,
    prices: tuple[FictionalPrice, ...] = (PRICE,),
) -> BudgetLedger:
    return BudgetLedger(
        root / "budget",
        approvals=ApprovalBook(root / "approvals" / "scopes.json"),
        prices=prices,
        development_limit=limit,
        clock=lambda: now,
    )


def run(limit: int = 200, max_requests: int = 3) -> RunBudget:
    return RunBudget(run_id=uuid4(), limit=limit, max_requests=max_requests, deadline=NOW + 6)


def attempt(scope: Approval = SCOPE) -> Attempt:
    return Attempt(
        scope_id=scope.scope_id,
        call_id=uuid4(),
        revision=scope.revision,
        task=scope.task,
        scope_digest=scope.scope_digest,
        ceilings=CEILINGS,
    )
