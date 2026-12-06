"""Claim preservation checks independent of model output and retrieval rank."""

import pytest

from cpai.agent.wording import render_disclosure, verify_wording

SOURCE = "We conduct transactions that could result in USD 5 million in costs in FY2025."
VERIFIED = "Nike conducts transactions that could lead to USD 5 million in costs in FY2025."


@pytest.mark.parametrize(
    ("claim", "result"),
    [
        (SOURCE, "quotation"),
        (VERIFIED, "verified_paraphrase"),
        (VERIFIED.replace("could lead to", "caused"), "semantic_support_unestablished"),
        (VERIFIED.replace("5 million", "6 million"), "semantic_support_unestablished"),
        (VERIFIED.replace("Nike", "NVIDIA"), "semantic_support_unestablished"),
        (VERIFIED.replace("FY2025", "FY2024"), "semantic_support_unestablished"),
        (VERIFIED.replace("could", "could not"), "semantic_support_unestablished"),
        (VERIFIED.replace("could", "will"), "semantic_support_unestablished"),
        (VERIFIED.replace("costs", "crippling losses"), "semantic_support_unestablished"),
        ("Nike conducts transactions that could lead to costs.", "semantic_support_unestablished"),
    ],
)
def test_evidence_preserving_wording(claim: str, result: str) -> None:
    assert verify_wording(claim, SOURCE, ("Nike, Inc.", "NKE")) == result


def test_reordered_causal_clause_is_a_paraphrase_and_keeps_direction() -> None:
    source = "Because the Company depends on suppliers, the Company faces supply risk."
    assert render_disclosure(source, "Example Inc.") == (
        "Example faces supply risk because it depends on suppliers."
    )
    assert (
        verify_wording(
            "Example depends on suppliers because it faces supply risk.", source, ("Example",)
        )
        == "semantic_support_unestablished"
    )
    exact = "Suppliers could face higher costs."
    assert render_disclosure(exact, "Example") == f"Example disclosed: “{exact}”"


def test_composition_retains_conditions_negation_and_company_relationship() -> None:
    from cpai.agent.wording import compose_proposition

    source = (
        "Under the terms of our standard agreements, our suppliers must comply with our "
        "inspection rules, which cover traceability, including imported products."
    )
    composed = compose_proposition(source, "Example")
    assert composed == (
        "Example's suppliers must comply with Example's inspection rules under Example's "
        "standard agreements. The standards cover traceability, including imported products."
    )
    condition = "Export restrictions could disrupt our distribution if permits are not renewed."
    assert compose_proposition(condition, "Example") == (
        "Export restrictions could disrupt Example's distribution if permits are not renewed."
    )
