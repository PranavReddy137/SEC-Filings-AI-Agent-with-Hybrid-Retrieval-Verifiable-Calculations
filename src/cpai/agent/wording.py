"""Small, auditable source-to-claim transformations for disclosure prose."""

import re
from typing import Literal

Wording = Literal["quotation", "verified_paraphrase", "semantic_support_unestablished"]
OPENING = re.compile(r"^(?:In addition|For example|Specifically),\s+", re.I)
ISSUER_SUFFIX = re.compile(r"[, ]+(?:inc\.?|corp\.?|corporation|co\.?|company)$", re.I)
FIRST_PERSON = {
    "are": "is",
    "conduct": "conducts",
    "depend": "depends",
    "face": "faces",
    "have": "has",
    "maintain": "maintains",
    "operate": "operates",
    "rely": "relies",
    "require": "requires",
    "use": "uses",
}


def normalized(text: str) -> str:
    return " ".join(text.split()).lstrip("•").lstrip().replace("’", "'")


def attributed(text: str, issuer: str) -> str:
    """Convert a filing's own subject only when its first verb is unambiguous."""
    clean = OPENING.sub("", normalized(text))
    if (
        (match := re.match(r"^We ([a-z]+) (.+)$", clean))
        and (verb := FIRST_PERSON.get(match[1]))
        and not re.search(r"\b(?:we|our|ours|us)\b", match[2], re.I)
    ):
        return f"{issuer} {verb} {match[2]}"
    if match := re.match(r"^[Tt]he Company (.+)$", clean):
        return f"{issuer} {match[1]}"
    cause = re.fullmatch(r"Because the Company ([^,.]+), the Company ([^.]+)\.", clean)
    if cause and not any(mark in clean for mark in ('"', "“", "”")):
        return f"{issuer} {cause[2]} because it {cause[1]}."
    return clean[0].upper() + clean[1:] if clean else clean


def _canonical(text: str) -> str:
    text = normalized(text)
    # These substitutions retain the subject, causal verb, modality and all arguments.
    return re.sub(r"\b(may|could) (?:lead to|result in)\b", r"\1 result in", text)


def verify_wording(draft: str, evidence: str, issuer_names: tuple[str, ...]) -> Wording:
    raw = normalized(draft)
    source = normalized(evidence)
    if raw == source or raw == OPENING.sub("", source):
        return "quotation"
    for name in issuer_names:
        issuer = ISSUER_SUFFIX.sub("", name)
        rendering = attributed(source, issuer)
        if _canonical(raw) == _canonical(rendering):
            return "verified_paraphrase"
    # An unrecognized rewrite can still be supported. It requires independent review.
    return "semantic_support_unestablished"


def render_disclosure(source: str, issuer: str) -> str:
    issuer = ISSUER_SUFFIX.sub("", issuer)
    text = attributed(source, issuer)
    clean = OPENING.sub("", normalized(source))
    capitalized = clean[:1].upper() + clean[1:]
    if text != capitalized:
        return text
    return f"{issuer} disclosed: “{source}”"


def compose_proposition(source: str, issuer: str) -> str:
    """Render a verified filing sentence, retaining its actors and qualifiers."""
    clean = OPENING.sub("", normalized(source))
    if not clean or any(mark in clean for mark in ('"', "“", "”")):
        return render_disclosure(source, issuer)
    company = attributed(clean, issuer)
    company = re.sub(r"\b(?:our|the Company)'s\b|\bour\b", issuer + "'s", company)
    company = re.sub(r"\band we have ([a-z]+)\b", rf"and {issuer} has \1", company)
    company = re.sub(r"\bnegatively impacting (.+)\.$", r"reducing \1.", company)
    # Preserve the complete filing reference while putting the event first.
    reference = re.fullmatch(
        r"(as previously disclosed in .+? amended on [A-Z][a-z]+ \d+, \d{4}), (.+)\.", company, re.I
    )
    if reference:
        context, event = reference.groups()
        return f"{event[0].upper() + event[1:]} ({context[0].lower() + context[1:]})."
    obligation = re.fullmatch(
        r"Under the terms of (.+?), (.+? must comply with .+?), which cover (.+)\.",
        company,
    )
    if obligation:
        agreement, requirement, terms = obligation.groups()
        requirement = requirement[0].upper() + requirement[1:]
        examples = "a variety of expectations across multiple areas, including "
        if terms.startswith(examples):
            terms = terms.removeprefix(examples)
            return f"{requirement} under {agreement}. The standards include {terms}."
        return f"{requirement} under {agreement}. The standards cover {terms}."
    historical = re.fullmatch(
        r"The (.+?) has in the past experienced (.+?), which adversely affected (.+?)\.",
        company,
    )
    if historical:
        sector, conditions, affected = historical.groups()
        return f"Past periods of {conditions} in the {sector} impaired {affected}."
    # Split a second reported event without converting an exposure into an incident.
    company = re.sub(
        rf", and {re.escape(issuer)} has experienced", f". {issuer} has experienced", company
    )
    if company != clean or clean.startswith(issuer):
        return company
    compact_name = issuer.replace(" ", "")
    if compact_name != issuer and compact_name in company:
        return company.replace(compact_name, issuer)
    # Keep the reporting source explicit even when the issuer is not the actor.
    if (
        clean[:1].isupper()
        and clean.endswith(".")
        and not re.search(r"\b(?:we|us|ours)\b", clean, re.I)
    ):
        return (
            f"{issuer} reported that {clean[0].lower() + clean[1:]}"
            if clean.startswith(("The ", "Changes "))
            else clean
        )
    return render_disclosure(source, issuer)
