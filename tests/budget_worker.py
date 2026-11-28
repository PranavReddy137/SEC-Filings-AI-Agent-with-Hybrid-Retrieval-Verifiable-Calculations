import os
import sys
from pathlib import Path
from time import monotonic, sleep

from budget_cases import attempt, ledger, run
from offline_guard import blocked

from cpai.budget import BudgetError


def main() -> None:
    root = Path(sys.argv[1])
    mode = sys.argv[2]
    account = ledger(root, limit=100)
    if mode == "compete":
        (root / f"ready-{sys.argv[3]}").touch()
        deadline = monotonic() + 5
        while not (root / "ready-1").exists() or not (root / "ready-2").exists():
            if monotonic() >= deadline:
                raise TimeoutError("worker barrier timed out")
            sleep(0.01)
        try:
            account.reserve(run(), attempt())
        except BudgetError as exc:
            print(exc.code)
        else:
            print("reserved")
        assert not blocked
        return

    reservation = account.reserve(run(), attempt())
    if mode == "crash_after_dispatch":
        account.mark_dispatched(reservation)
    assert not blocked
    os._exit(73)
