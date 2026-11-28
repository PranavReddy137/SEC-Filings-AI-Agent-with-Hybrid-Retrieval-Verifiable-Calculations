from datetime import date
from decimal import Decimal

from cpai.contracts import Evidence

# Fictional issuer and amount specifically authored for the M0 smoke test.
FOUNDATION_REVENUE = Evidence(
    period_start=date(2024, 1, 1),
    period_end=date(2024, 12, 31),
    value=Decimal("1234567"),
)
