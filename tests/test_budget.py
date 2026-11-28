import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from budget_cases import CEILINGS, NOW, PRICE, SCOPE, USAGE, attempt, ledger, run, write_scopes

from cpai.budget import BudgetError, BudgetLedger, Denial, FictionalPrice, Tokens


def worker(root: Path, mode: str, slot: str = "") -> subprocess.CompletedProcess[str]:
    # Install the audit hook inside each fresh interpreter before importing the worker.
    startup = (
        "from pathlib import Path; import sys; sys.path.insert(0, str(Path('tests').resolve())); "
        "from offline_guard import install; install(); from budget_worker import main; main()"
    )
    return subprocess.run(
        [sys.executable, "-I", "-c", startup, str(root), mode, slot],
        capture_output=True,
        text=True,
        timeout=12,
        check=False,
    )


def test_default_approval_and_spend_are_zero(tmp_path: Path) -> None:
    account = BudgetLedger(tmp_path / "default")
    with pytest.raises(BudgetError, match=Denial.MISSING_APPROVAL):
        account.reserve(run(), attempt())
    assert account.snapshot().exposure_micro_usd == 0
    assert not account.snapshot().attempts
    assert run(limit=0).limit == 0


def test_default_development_limit_denies_fictional_charge(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    account = ledger(tmp_path, limit=0)
    with pytest.raises(BudgetError, match=Denial.INSUFFICIENT_BUDGET):
        account.reserve(run(), attempt())


@pytest.mark.parametrize("status", ["denied", "revoked"])
def test_nonapproved_scope_is_denied(tmp_path: Path, status: str) -> None:
    write_scopes(tmp_path, SCOPE.model_copy(update={"status": status}))
    account = ledger(tmp_path)
    with pytest.raises(BudgetError, match=Denial.MISSING_APPROVAL):
        account.reserve(run(), attempt())


@pytest.mark.parametrize(
    "prices", [(), (PRICE, PRICE), (PRICE.model_copy(update={"expires_at": NOW}),)]
)
def test_unknown_ambiguous_or_expired_price(
    tmp_path: Path, prices: tuple[FictionalPrice, ...]
) -> None:
    write_scopes(tmp_path, SCOPE)
    account = ledger(tmp_path, prices=prices)
    with pytest.raises(BudgetError, match=Denial.UNKNOWN_PRICE):
        account.reserve(run(), attempt())
    assert not account.snapshot().attempts


@pytest.mark.parametrize("cap", ["run", "batch", "development"])
def test_each_budget_ceiling_independently(tmp_path: Path, cap: str) -> None:
    scope = SCOPE.model_copy(update={"batch_limit": 99}) if cap == "batch" else SCOPE
    write_scopes(tmp_path, scope)
    account = ledger(tmp_path, limit=99 if cap == "development" else 200)
    with pytest.raises(BudgetError, match=Denial.INSUFFICIENT_BUDGET):
        account.reserve(run(limit=99 if cap == "run" else 200), attempt())
    assert account.snapshot().exposure_micro_usd == 0


def test_expired_scope_denies_reservation_and_dispatch(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE.model_copy(update={"expires_at": NOW + 1}))
    reservation = ledger(tmp_path).reserve(run(), attempt())
    later = ledger(tmp_path, now=NOW + 1)
    with pytest.raises(BudgetError, match=Denial.SCOPE_EXPIRED):
        later.mark_dispatched(reservation)
    with pytest.raises(BudgetError, match=Denial.SCOPE_EXPIRED):
        later.reserve(run(), attempt())
    assert later.recover() == (1, 0)
    assert later.snapshot().exposure_micro_usd == 0


def test_scope_digest_and_price_are_checked_before_send(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    account = ledger(tmp_path)
    with pytest.raises(BudgetError, match=Denial.SCOPE_MISMATCH):
        account.reserve(run(), attempt().model_copy(update={"scope_digest": "b" * 64}))
    reservation = account.reserve(run(), attempt())
    changed = ledger(tmp_path, prices=(PRICE.model_copy(update={"input_rate": 3}),))
    with pytest.raises(BudgetError, match=Denial.UNKNOWN_PRICE):
        changed.mark_dispatched(reservation)
    write_scopes(tmp_path, SCOPE.model_copy(update={"status": "revoked"}))
    with pytest.raises(BudgetError, match=Denial.MISSING_APPROVAL):
        account.mark_dispatched(reservation)
    assert account.snapshot().attempts == {"reserved": 1}


def test_private_scope_file_permissions_are_required(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    (tmp_path / "approvals" / "scopes.json").chmod(0o644)
    with pytest.raises(BudgetError, match=Denial.LEDGER_UNAVAILABLE):
        ledger(tmp_path).reserve(run(), attempt())


def test_duplicate_settlement_is_idempotent_and_conflicts_are_denied(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    account = ledger(tmp_path)
    reservation = account.reserve(run(), attempt())
    assert reservation.amount_micro_usd == 100
    account.mark_dispatched(reservation)
    with ThreadPoolExecutor(max_workers=2) as pool:
        settlements = [pool.submit(account.settle, reservation, USAGE) for _ in range(2)]
        assert [item.result(timeout=5) for item in settlements] == [20, 20]
    with pytest.raises(BudgetError, match=Denial.ATTEMPT_CONFLICT):
        account.settle(reservation, CEILINGS)
    assert account.snapshot().exposure_micro_usd == 20
    assert account.snapshot().attempts == {"settled": 1}


def test_timeout_preserves_hold_and_prevents_automatic_retry(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    account = ledger(tmp_path)
    request, call = run(), attempt()
    reservation = account.reserve(request, call)
    account.mark_dispatched(reservation)

    def fictional_call() -> None:
        raise TimeoutError("synthetic transport timeout")

    try:
        fictional_call()
    except TimeoutError:
        account.mark_unknown(reservation)

    restarted = ledger(tmp_path)
    assert restarted.recover() == (0, 0)
    assert restarted.snapshot().attempts == {"unknown": 1}
    assert restarted.snapshot().exposure_micro_usd == 100
    with pytest.raises(BudgetError, match=Denial.ATTEMPT_CONFLICT):
        restarted.reserve(request, call.model_copy(update={"number": 2}))
    assert restarted.settle(reservation, USAGE) == 20


def test_retry_after_settlement_consumes_a_fresh_reservation(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    account = ledger(tmp_path)
    request, call = run(), attempt()
    first = account.reserve(request, call)
    account.mark_dispatched(first)
    account.settle(first, USAGE)
    second = account.reserve(request, call.model_copy(update={"number": 2}))
    assert second.id != first.id
    assert account.snapshot().exposure_micro_usd == 120
    account.mark_dispatched(second)
    account.settle(second, USAGE)
    with pytest.raises(BudgetError, match=Denial.LIMIT_EXCEEDED):
        account.reserve(request, call.model_copy(update={"number": 3}))


def test_two_processes_compete_for_one_reservation(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    with ThreadPoolExecutor(max_workers=2) as pool:
        children = [pool.submit(worker, tmp_path, "compete", str(slot)) for slot in (1, 2)]
        results = [child.result(timeout=15) for child in children]
    assert [child.returncode for child in results] == [0, 0]
    assert sorted(child.stdout.strip() for child in results) == ["insufficient_budget", "reserved"]
    snapshot = ledger(tmp_path, limit=100).snapshot()
    assert snapshot.attempts == {"reserved": 1}
    assert snapshot.exposure_micro_usd == 100


@pytest.mark.parametrize(
    ("mode", "expected", "state", "exposure"),
    [
        ("crash_before_dispatch", (1, 0), "cancelled", 0),
        ("crash_after_dispatch", (0, 1), "unknown", 100),
    ],
)
def test_abrupt_exit_and_restart(
    tmp_path: Path, mode: str, expected: tuple[int, int], state: str, exposure: int
) -> None:
    write_scopes(tmp_path, SCOPE)
    assert worker(tmp_path, mode).returncode == 73  # os._exit, bypassing orderly cleanup.
    restarted = ledger(tmp_path, now=NOW + 6, limit=100)
    assert restarted.recover() == expected
    assert restarted.recover() == (0, 0)
    assert restarted.snapshot().attempts == {state: 1}
    assert restarted.snapshot().exposure_micro_usd == exposure
    if exposure:
        with pytest.raises(BudgetError, match=Denial.INSUFFICIENT_BUDGET):
            restarted.reserve(run().model_copy(update={"deadline": NOW + 10}), attempt())


def test_development_cap_is_shared_across_scopes_and_runs(tmp_path: Path) -> None:
    second_scope = SCOPE.model_copy(update={"scope_id": "another-synthetic-scope"})
    write_scopes(tmp_path, SCOPE, second_scope)
    account = ledger(tmp_path, limit=100)
    account.reserve(run(), attempt())
    with pytest.raises(BudgetError, match=Denial.INSUFFICIENT_BUDGET):
        account.reserve(run(), attempt(second_scope))
    with pytest.raises(BudgetError, match=Denial.SCOPE_MISMATCH):
        ledger(tmp_path, limit=200)


def test_run_caps_cannot_be_raised_mid_run(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    account = ledger(tmp_path)
    request = run(max_requests=1)
    account.reserve(request, attempt())
    with pytest.raises(BudgetError, match=Denial.LIMIT_EXCEEDED):
        account.reserve(request, attempt())
    with pytest.raises(BudgetError, match=Denial.SCOPE_MISMATCH):
        account.reserve(request.model_copy(update={"max_requests": 2}), attempt())


def test_used_scope_version_cannot_change_between_runs(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    account = ledger(tmp_path)
    account.reserve(run(), attempt())
    write_scopes(tmp_path, SCOPE.model_copy(update={"max_concurrent": 3}))
    with pytest.raises(BudgetError, match=Denial.SCOPE_MISMATCH):
        account.reserve(run(), attempt())


@pytest.mark.parametrize(
    "scope_limit",
    [{"max_concurrent": 1}, {"max_requests": 1}, {"max_total": CEILINGS}],
)
def test_scope_caps_apply_to_all_runs(tmp_path: Path, scope_limit: dict[str, object]) -> None:
    write_scopes(tmp_path, SCOPE.model_copy(update=scope_limit))
    account = ledger(tmp_path)
    account.reserve(run(), attempt())
    with pytest.raises(BudgetError, match=Denial.LIMIT_EXCEEDED):
        account.reserve(run(), attempt())


def test_unexpected_usage_records_overage_and_freezes_ledger(tmp_path: Path) -> None:
    write_scopes(tmp_path, SCOPE)
    account = ledger(tmp_path)
    reservation = account.reserve(run(), attempt())
    account.mark_dispatched(reservation)
    with pytest.raises(BudgetError, match=Denial.USAGE_EXCEEDED):
        account.settle(reservation, Tokens(input=16, output=10, reasoning=10))
    restarted = ledger(tmp_path)
    assert restarted.snapshot().exposure_micro_usd == 102
    assert restarted.snapshot().frozen
    with pytest.raises(BudgetError, match=Denial.LEDGER_FROZEN):
        restarted.reserve(run(), attempt())
