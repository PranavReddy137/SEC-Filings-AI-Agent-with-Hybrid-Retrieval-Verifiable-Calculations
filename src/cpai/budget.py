import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from enum import StrEnum
from hashlib import sha256
from os import O_CREAT, O_EXCL, O_NOFOLLOW, O_WRONLY, close
from os import open as open_fd
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from time import time
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, StringConstraints, TypeAdapter, model_validator

from cpai.contracts import Contract

Amount = Annotated[int, Field(ge=0, le=250_000_000)]  # integer micro-USD
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9._-]{0,63}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Epoch = Annotated[int, Field(ge=0, le=253_402_300_799)]


class Denial(StrEnum):
    MISSING_APPROVAL = "missing_approval"
    SCOPE_EXPIRED = "scope_expired"
    SCOPE_MISMATCH = "scope_mismatch"
    UNKNOWN_PRICE = "unknown_price"
    INSUFFICIENT_BUDGET = "insufficient_budget"
    LIMIT_EXCEEDED = "limit_exceeded"
    ATTEMPT_CONFLICT = "attempt_conflict"
    LEDGER_FROZEN = "ledger_frozen"
    LEDGER_UNAVAILABLE = "ledger_unavailable"
    USAGE_EXCEEDED = "usage_exceeded"


class BudgetError(Exception):
    def __init__(self, code: Denial) -> None:
        self.code = code
        super().__init__(code.value)


class Tokens(Contract):
    input: Annotated[int, Field(ge=0, le=10_000_000)]
    output: Annotated[int, Field(ge=0, le=10_000_000)]
    reasoning: Annotated[int, Field(ge=0, le=10_000_000)]

    def counts(self) -> tuple[int, int, int]:
        return self.input, self.output, self.reasoning

    def fits(self, ceilings: tuple[int, int, int]) -> bool:
        return all(count <= cap for count, cap in zip(self.counts(), ceilings, strict=True))


class Approval(Contract):
    scope_id: Identifier
    approval_ref: Identifier
    status: Literal["approved", "denied", "revoked"]
    provider: Identifier
    revision: Identifier
    task: Literal["generate", "embed", "rerank", "judge"]
    scope_digest: Digest
    price_id: Identifier
    effective_at: Epoch
    expires_at: Epoch
    max_per_call: Tokens
    max_total: Tokens
    max_requests: Annotated[int, Field(ge=1, le=10_000)]
    max_retries: Annotated[int, Field(ge=0, le=3)]
    max_concurrent: Annotated[int, Field(ge=1, le=32)]
    wall_seconds: Annotated[int, Field(ge=1, le=30)]
    batch_limit: Amount

    @model_validator(mode="after")
    def validate_window(self) -> "Approval":
        if self.effective_at >= self.expires_at:
            raise ValueError("Invalid approval window")
        return self


def _check_private(path: Path, *, directory: bool) -> None:
    info = path.lstat()
    correct_type = S_ISDIR(info.st_mode) if directory else S_ISREG(info.st_mode)
    if not correct_type or info.st_mode & 0o077:
        raise BudgetError(Denial.LEDGER_UNAVAILABLE)


class ApprovalBook:
    """Read-only runtime view of the operator's sanitized grants."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path

    def find(self, scope_id: str) -> Approval:
        approvals: list[Approval] = []
        if self._path is not None:
            try:
                _check_private(self._path.parent, directory=True)
                _check_private(self._path, directory=False)
                with self._path.open("rb") as file:
                    payload = file.read(256 * 1024 + 1)
                    if len(payload) > 256 * 1024:
                        raise BudgetError(Denial.LEDGER_UNAVAILABLE)
                    approvals = TypeAdapter(list[Approval]).validate_json(payload)
            except FileNotFoundError:
                pass
            except (ValueError, OSError):
                raise BudgetError(Denial.LEDGER_UNAVAILABLE) from None
        matches = [item for item in approvals if item.scope_id == scope_id]
        if len(matches) != 1 or matches[0].status != "approved":
            raise BudgetError(Denial.MISSING_APPROVAL)
        return matches[0]


class _Price(Contract):
    price_id: Identifier
    provider: Literal["fictional", "llama-cpp"]
    revision: Identifier
    task: Literal["generate", "embed", "rerank", "judge"]
    effective_at: Epoch
    expires_at: Epoch
    # Rates are integer micro-USD per whole token. Reasoning is billed separately here.
    input_rate: Amount
    output_rate: Amount
    reasoning_rate: Amount

    def rates(self) -> tuple[int, int, int]:
        return self.input_rate, self.output_rate, self.reasoning_rate


class FictionalPrice(_Price):
    provider: Literal["fictional"] = "fictional"


class LocalPrice(_Price):
    provider: Literal["llama-cpp"] = "llama-cpp"
    input_rate: Literal[0] = 0
    output_rate: Literal[0] = 0
    reasoning_rate: Literal[0] = 0


class RunBudget(Contract):
    run_id: UUID
    limit: Amount = 0
    max_requests: Annotated[int, Field(ge=1, le=100)] = 1
    deadline: Epoch


class Attempt(Contract):
    scope_id: Identifier
    call_id: UUID
    number: Annotated[int, Field(ge=1, le=4)] = 1
    provider: Literal["fictional", "llama-cpp"] = "fictional"
    revision: Identifier
    task: Literal["generate", "embed", "rerank", "judge"]
    scope_digest: Digest
    ceilings: Tokens


class Reservation(Contract):
    id: int
    amount_micro_usd: int


class LedgerSnapshot(Contract):
    exposure_micro_usd: int
    attempts: dict[str, int]
    frozen: bool


_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    development_limit INTEGER NOT NULL CHECK (development_limit >= 0),
    frozen INTEGER NOT NULL DEFAULT 0 CHECK (frozen IN (0, 1))
);
CREATE TABLE IF NOT EXISTS approved_policy (
    scope_id TEXT PRIMARY KEY,
    scope_digest TEXT NOT NULL,
    price_digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS run (
    id TEXT PRIMARY KEY,
    scope_id TEXT NOT NULL REFERENCES approved_policy(scope_id),
    limit_amount INTEGER NOT NULL,
    max_requests INTEGER NOT NULL,
    deadline INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS attempt (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES run(id),
    scope_id TEXT NOT NULL,
    call_id TEXT NOT NULL,
    number INTEGER NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('reserved','dispatched','settled','unknown','cancelled')),
    expires_at INTEGER NOT NULL,
    reserved_amount INTEGER NOT NULL,
    exposure INTEGER NOT NULL CHECK (exposure >= 0),
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL,
    input_rate INTEGER NOT NULL,
    output_rate INTEGER NOT NULL,
    reasoning_rate INTEGER NOT NULL,
    UNIQUE (run_id, call_id, number)
);
CREATE INDEX IF NOT EXISTS attempt_scope_state ON attempt(scope_id, state);
CREATE INDEX IF NOT EXISTS attempt_expiry ON attempt(state, expires_at);
"""


def _quote(tokens: Tokens, rates: tuple[int, int, int]) -> int:
    return sum(count * rate for count, rate in zip(tokens.counts(), rates, strict=True))


class BudgetLedger:
    """Single-host reservations for fixture accounting and the zero-cost local provider."""

    def __init__(
        self,
        directory: Path,
        *,
        approvals: ApprovalBook | None = None,
        prices: tuple[FictionalPrice | LocalPrice, ...] = (),
        development_limit: Amount = 0,
        clock: Callable[[], float] = time,
    ) -> None:
        self._limit = TypeAdapter(Amount).validate_python(development_limit, strict=True)
        self._approvals = approvals if approvals is not None else ApprovalBook()
        self._prices = prices
        self._clock = clock
        self._path = directory / "budget.sqlite3"
        try:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            _check_private(directory, directory=True)
            with suppress(FileExistsError):
                close(open_fd(self._path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0o600))
            _check_private(self._path, directory=False)
        except OSError:
            raise BudgetError(Denial.LEDGER_UNAVAILABLE) from None
        with self._transaction() as db:
            for statement in _SCHEMA.split(";"):
                if statement.strip():
                    db.execute(statement)
            db.execute("INSERT OR IGNORE INTO account VALUES (1, ?, 0)", (self._limit,))
            if self._account(db)["development_limit"] != self._limit:
                raise BudgetError(Denial.SCOPE_MISMATCH)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            db = sqlite3.connect(self._path, timeout=2, isolation_level=None)
            try:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys = ON")
                db.execute("PRAGMA synchronous = FULL")
                db.execute("BEGIN IMMEDIATE")
                yield db
                db.commit()
            finally:
                db.close()  # Also rolls back an incomplete transaction.
        except sqlite3.Error:
            raise BudgetError(Denial.LEDGER_UNAVAILABLE) from None

    @staticmethod
    def _account(db: sqlite3.Connection) -> sqlite3.Row:
        row = db.execute("SELECT * FROM account WHERE singleton = 1").fetchone()
        if not isinstance(row, sqlite3.Row):
            raise BudgetError(Denial.LEDGER_UNAVAILABLE)
        return row

    @staticmethod
    def _policy(scope: Approval, price: FictionalPrice | LocalPrice) -> tuple[str, str]:
        return (
            sha256(scope.model_dump_json().encode()).hexdigest(),
            sha256(price.model_dump_json().encode()).hexdigest(),
        )

    def _scope(self, scope_id: str, now: int) -> Approval:
        scope = self._approvals.find(scope_id)
        if not scope.effective_at <= now < scope.expires_at:
            raise BudgetError(Denial.SCOPE_EXPIRED)
        return scope

    def _price(self, scope: Approval, now: int) -> FictionalPrice | LocalPrice:
        matches = [
            price
            for price in self._prices
            if (price.price_id, price.provider, price.revision, price.task)
            == (scope.price_id, scope.provider, scope.revision, scope.task)
        ]
        if len(matches) != 1 or not matches[0].effective_at <= now < matches[0].expires_at:
            raise BudgetError(Denial.UNKNOWN_PRICE)
        return matches[0]

    def reserve(self, run: RunBudget, attempt: Attempt) -> Reservation:
        with self._transaction() as db:
            now = int(self._clock())
            account = self._account(db)
            if account["frozen"]:
                raise BudgetError(Denial.LEDGER_FROZEN)
            scope = self._scope(attempt.scope_id, now)
            if (attempt.provider, attempt.revision, attempt.task, attempt.scope_digest) != (
                scope.provider,
                scope.revision,
                scope.task,
                scope.scope_digest,
            ):
                raise BudgetError(Denial.SCOPE_MISMATCH)
            price = self._price(scope, now)
            if not now < run.deadline <= now + scope.wall_seconds:
                raise BudgetError(Denial.LIMIT_EXCEEDED)
            expiry = min(run.deadline, scope.expires_at, price.expires_at)
            if not attempt.ceilings.fits(scope.max_per_call.counts()):
                raise BudgetError(Denial.LIMIT_EXCEEDED)

            policy = self._policy(scope, price)
            db.execute(
                "INSERT OR IGNORE INTO approved_policy VALUES (?, ?, ?)", (scope.scope_id, *policy)
            )
            self._check_policy(db, scope, price)
            run_id = str(run.run_id)
            run_policy = (scope.scope_id, run.limit, run.max_requests, run.deadline)
            db.execute("INSERT OR IGNORE INTO run VALUES (?, ?, ?, ?, ?)", (run_id, *run_policy))
            record = db.execute("SELECT * FROM run WHERE id = ?", (run_id,)).fetchone()
            if tuple(record)[1:] != run_policy:
                raise BudgetError(Denial.SCOPE_MISMATCH)

            previous = db.execute(
                "SELECT number, state FROM attempt WHERE run_id = ? AND call_id = ? "
                "ORDER BY number DESC LIMIT 1",
                (run_id, str(attempt.call_id)),
            ).fetchone()
            if previous is None:
                valid_sequence = attempt.number == 1
            else:
                valid_sequence = attempt.number == previous["number"] + 1 and previous["state"] in (
                    "settled",
                    "cancelled",
                )
            if not valid_sequence:
                raise BudgetError(Denial.ATTEMPT_CONFLICT)
            if attempt.number > scope.max_retries + 1:
                raise BudgetError(Denial.LIMIT_EXCEEDED)

            # Include unknown outcomes in the slot count until authoritative settlement.
            totals = db.execute(
                """
                SELECT count(*) AS requests, coalesce(sum(exposure), 0) AS exposure,
                       coalesce(sum(state IN ('reserved','dispatched','unknown')), 0) AS active,
                       coalesce(sum(input_tokens), 0), coalesce(sum(output_tokens), 0),
                       coalesce(sum(reasoning_tokens), 0)
                FROM attempt WHERE scope_id = ? AND state != 'cancelled'
                """,
                (scope.scope_id,),
            ).fetchone()
            run_total = db.execute(
                "SELECT count(*), coalesce(sum(exposure), 0) FROM attempt "
                "WHERE run_id = ? AND state != 'cancelled'",
                (run_id,),
            ).fetchone()
            lifetime = db.execute("SELECT coalesce(sum(exposure), 0) FROM attempt").fetchone()[0]
            tokens_over_cap = any(
                total + requested > cap
                for total, requested, cap in zip(
                    totals[3:], attempt.ceilings.counts(), scope.max_total.counts(), strict=True
                )
            )
            if (
                totals["requests"] >= scope.max_requests
                or totals["active"] >= scope.max_concurrent
                or run_total[0] >= run.max_requests
                or tokens_over_cap
            ):
                raise BudgetError(Denial.LIMIT_EXCEEDED)
            amount = _quote(attempt.ceilings, price.rates())
            if amount > min(
                scope.batch_limit - totals["exposure"],
                run.limit - run_total[1],
                account["development_limit"] - lifetime,
            ):
                raise BudgetError(Denial.INSUFFICIENT_BUDGET)

            row_id = db.execute(
                "INSERT INTO attempt VALUES "
                "(NULL, ?, ?, ?, ?, 'reserved', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    scope.scope_id,
                    str(attempt.call_id),
                    attempt.number,
                    expiry,
                    amount,
                    amount,
                    *attempt.ceilings.counts(),
                    *price.rates(),
                ),
            ).lastrowid
            if row_id is None:
                raise BudgetError(Denial.LEDGER_UNAVAILABLE)
        return Reservation(id=row_id, amount_micro_usd=amount)

    def _check_policy(
        self, db: sqlite3.Connection, scope: Approval, price: FictionalPrice | LocalPrice
    ) -> None:
        recorded = db.execute(
            "SELECT scope_digest, price_digest FROM approved_policy WHERE scope_id = ?",
            (scope.scope_id,),
        ).fetchone()
        scope_digest, price_digest = self._policy(scope, price)
        if recorded[0] != scope_digest:
            raise BudgetError(Denial.SCOPE_MISMATCH)
        if recorded[1] != price_digest:
            raise BudgetError(Denial.UNKNOWN_PRICE)

    @staticmethod
    def _attempt(db: sqlite3.Connection, reservation: Reservation) -> sqlite3.Row:
        row = db.execute("SELECT * FROM attempt WHERE id = ?", (reservation.id,)).fetchone()
        if (
            not isinstance(row, sqlite3.Row)
            or row["reserved_amount"] != reservation.amount_micro_usd
        ):
            raise BudgetError(Denial.ATTEMPT_CONFLICT)
        return row

    def mark_dispatched(self, reservation: Reservation) -> None:
        with self._transaction() as db:
            if self._account(db)["frozen"]:
                raise BudgetError(Denial.LEDGER_FROZEN)
            now = int(self._clock())
            row = self._attempt(db, reservation)
            if row["state"] != "reserved":
                raise BudgetError(Denial.ATTEMPT_CONFLICT)
            scope = self._scope(row["scope_id"], now)
            if now >= row["expires_at"]:
                raise BudgetError(Denial.LIMIT_EXCEEDED)
            price = self._price(scope, now)
            self._check_policy(db, scope, price)
            db.execute("UPDATE attempt SET state = 'dispatched' WHERE id = ?", (reservation.id,))

    def mark_unknown(self, reservation: Reservation) -> None:
        with self._transaction() as db:
            row = self._attempt(db, reservation)
            if row["state"] not in ("dispatched", "unknown"):
                raise BudgetError(Denial.ATTEMPT_CONFLICT)
            db.execute("UPDATE attempt SET state = 'unknown' WHERE id = ?", (reservation.id,))

    def settle(self, reservation: Reservation, usage: Tokens) -> int:
        with self._transaction() as db:
            row = self._attempt(db, reservation)
            previous = (row["input_tokens"], row["output_tokens"], row["reasoning_tokens"])
            if row["state"] == "settled" and previous == usage.counts():
                return int(row["exposure"])
            if row["state"] not in ("dispatched", "unknown"):
                raise BudgetError(Denial.ATTEMPT_CONFLICT)
            if row["exposure"] > row["reserved_amount"]:
                raise BudgetError(Denial.USAGE_EXCEEDED)
            amount = _quote(usage, (row["input_rate"], row["output_rate"], row["reasoning_rate"]))
            over_limit = not usage.fits(previous)
            if over_limit:
                db.execute("UPDATE account SET frozen = 1 WHERE singleton = 1")
                db.execute(
                    "UPDATE attempt SET state = 'unknown', exposure = ? WHERE id = ?",
                    (max(amount, row["exposure"]), reservation.id),
                )
            else:
                db.execute(
                    "UPDATE attempt SET state = 'settled', exposure = ?, input_tokens = ?, "
                    "output_tokens = ?, reasoning_tokens = ? WHERE id = ?",
                    (amount, *usage.counts(), reservation.id),
                )
                return amount
        raise BudgetError(Denial.USAGE_EXCEEDED)

    def recover(self) -> tuple[int, int]:
        """Release expired pre-send holds and preserve expired dispatched exposure."""
        with self._transaction() as db:
            now = int(self._clock())
            released = db.execute(
                "UPDATE attempt SET state = 'cancelled', exposure = 0 "
                "WHERE state = 'reserved' AND expires_at <= ?",
                (now,),
            ).rowcount
            held = db.execute(
                "UPDATE attempt SET state = 'unknown' "
                "WHERE state = 'dispatched' AND expires_at <= ?",
                (now,),
            ).rowcount
        return released, held

    def snapshot(self) -> LedgerSnapshot:
        with self._transaction() as db:
            rows = db.execute("SELECT state, count(*), sum(exposure) FROM attempt GROUP BY state")
            totals = list(rows)
            return LedgerSnapshot(
                exposure_micro_usd=sum(row[2] for row in totals),
                attempts={row[0]: row[1] for row in totals},
                frozen=bool(self._account(db)["frozen"]),
            )
