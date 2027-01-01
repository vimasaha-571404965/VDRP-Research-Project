"""Stage 2 evidence checking: quote verification and conflict detection (no LLM)."""

from __future__ import annotations

import re

from vdrp.models import Field as SpecField
from vdrp.models import PaperSpec
from vdrp.pdf_parser import ParsedPaper

_DASH_TRANSLATION = str.maketrans({
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
})


def normalize_text(text: str) -> str:
    """Normalize hyphenated line breaks, smart quotes/dashes, case, and whitespace."""
    cleaned = text.translate(_DASH_TRANSLATION)
    # Re-join words split across a line break with a hyphen (e.g. "classi-\nfication")
    cleaned = re.sub(r"([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])", r"\1\2", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip().lower()


def quote_exists_on_page(quote: str, page_text: str) -> bool:
    """Check whether a normalized quote appears in the normalized page text."""
    norm_quote = normalize_text(quote)
    if not norm_quote:
        return False
    return norm_quote in normalize_text(page_text)


def _distinct_candidate_count(candidates: list[object]) -> int:
    seen: set[str] = set()
    for item in candidates:
        if item is None:
            continue
        seen.add(normalize_text(str(item)))
    return len(seen)


def verify_field_evidence(
    field: SpecField,
    pages_by_num: dict[int, str],
    *,
    field_name: str,
) -> tuple[SpecField, list[str]]:
    """Verify one Field against page texts and flag conflicts/unsupported quotes."""
    warnings: list[str] = []
    updated = field.model_copy(deep=True)

    # Human overrides always stand.
    if updated.status == "HUMAN_PROVIDED":
        return updated, warnings

    # Conflict rule: two or more distinct candidates -> CONFLICTING.
    if _distinct_candidate_count(updated.candidates) >= 2:
        if updated.status != "CONFLICTING":
            updated.status = "CONFLICTING"
            warnings.append(
                f"Field '{field_name}' marked CONFLICTING due to multiple candidate values: "
                f"{updated.candidates}."
            )
        return updated, warnings

    # Quote verification only downgrades CONFIRMED -> UNCERTAIN.
    if updated.status == "CONFIRMED":
        matched = False
        for ev in updated.evidence:
            if ev.page is None or not ev.quote:
                continue
            page_text = pages_by_num.get(ev.page)
            if page_text is not None and quote_exists_on_page(ev.quote, page_text):
                matched = True
                break
        if not matched:
            updated.status = "UNCERTAIN"
            warnings.append(
                f"Field '{field_name}' downgraded from CONFIRMED to UNCERTAIN: "
                "quote was not found on the stated page."
            )

    return updated, warnings


def verify_spec_evidence(
    spec: PaperSpec,
    paper: ParsedPaper,
) -> tuple[PaperSpec, list[str]]:
    """Verify every extracted field and claim in a PaperSpec against the parsed PDF."""
    pages_by_num = paper.page_map()
    all_warnings: list[str] = []
    updated = spec.model_copy(deep=True)

    for attr in (
        "dataset_name",
        "dataset_link",
        "n_samples",
        "target",
        "model_family",
        "split",
        "seed",
    ):
        checked, warns = verify_field_evidence(
            getattr(updated, attr), pages_by_num, field_name=attr
        )
        setattr(updated, attr, checked)
        all_warnings.extend(warns)

    for hp_name, hp_field in list(updated.hyperparameters.items()):
        checked, warns = verify_field_evidence(
            hp_field, pages_by_num, field_name=f"hyperparameters.{hp_name}"
        )
        updated.hyperparameters[hp_name] = checked
        all_warnings.extend(warns)

    for idx, pre_field in enumerate(updated.preprocessing):
        checked, warns = verify_field_evidence(
            pre_field, pages_by_num, field_name=f"preprocessing[{idx}]"
        )
        updated.preprocessing[idx] = checked
        all_warnings.extend(warns)

    for idx, claim in enumerate(updated.claims):
        checked_val, warns_val = verify_field_evidence(
            claim.value, pages_by_num, field_name=f"claims[{idx}].{claim.metric}.value"
        )
        claim.value = checked_val
        all_warnings.extend(warns_val)

        checked_avg, warns_avg = verify_field_evidence(
            claim.averaging, pages_by_num, field_name=f"claims[{idx}].{claim.metric}.averaging"
        )
        claim.averaging = checked_avg
        all_warnings.extend(warns_avg)

    return updated, all_warnings
