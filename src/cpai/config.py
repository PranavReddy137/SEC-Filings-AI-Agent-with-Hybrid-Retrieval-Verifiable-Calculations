import os
from pathlib import Path
from typing import Literal

from cpai.contracts import Contract, Mode, RunLimits


class Settings(Contract):
    mode: Mode = Mode.MOCK
    hosted_enabled: Literal[False] = False
    authorized_spend_micro_usd: Literal[0] = 0
    local_weights: Path | None = None
    limits: RunLimits = RunLimits()

    @classmethod
    def from_environment(cls, mode: str | None = None) -> "Settings":
        selected_mode = Mode(mode if mode is not None else os.environ.get("CPAI_MODE", "mock"))
        weights = os.environ.get("CPAI_LOCAL_WEIGHTS") if selected_mode == Mode.LOCAL else None
        return cls(mode=selected_mode, local_weights=Path(weights) if weights else None)
