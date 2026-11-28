import hashlib
import json
import shutil
from datetime import date
from pathlib import Path
from typing import Any

from cpai.data.models import FiscalPeriod
from cpai.data.selection import FactRequest

BUNDLE = Path("fixtures/cpai-financial-v1")
ORIGINAL = "9900000001-25-000002"
AMENDED = "9900000001-25-000003"
ANNUAL = "cpai-orchard-annual.csv"
AMENDMENT = "cpai-orchard-amendment.csv"
FY = FiscalPeriod(kind="duration", start=date(2024, 1, 1), end=date(2024, 12, 31), fy=2024, fp="FY")


def copy_bundle(root: Path) -> Path:
    return shutil.copytree(BUNDLE, root / "bundle") / "manifest.json"


def metadata(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def change_asset(path: Path, name: str, data: bytes) -> None:
    (path.parent / name).write_bytes(data)
    manifest = metadata(path)
    entry = next(f for f in manifest["filings"] if f["asset"] == name)
    entry.update(
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
        row_count=len(data.splitlines()) - 1,
    )
    manifest["expected"]["observations"] = sum(f["row_count"] for f in manifest["filings"])
    path.write_text(json.dumps(manifest))


def request(**overrides: object) -> FactRequest:
    return FactRequest.model_validate(
        {
            "cik": "9900000001",
            "metric": "revenue",
            "period": FY,
            "as_of": date(2025, 5, 31),
            **overrides,
        }
    )
