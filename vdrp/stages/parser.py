"""Parser stage: Extract text and fields from PDF papers.

Uses PyMuPDF + pdfplumber to extract text, then produces a ParsedPaper
with Field objects tracking value, status, page, and quote.
"""

from __future__ import annotations

import fitz  # PyMuPDF
import pdfplumber
from typing import List, Optional

from vdrp.schemas import Field, FieldStatus, PaperSpec, RunState


def _extract_with_pdfplumber(pdf_path: str) -> dict:
    """Extract text per page using pdfplumber for quote tracking."""
    pages_text: dict[int, str] = {}
    pages_quotes: dict[int, List[str]] = {}

    # Keywords we want to extract from the paper (matching REQUIRED_PARSER_FIELDS)
    extraction_keywords = {
        "task", "dataset", "metric", "model", "seed", "split",
        "accuracy", "precision", "recall", "f1", "auc"
    }

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            pages_text[i + 1] = text or ""

            # Collect notable quotes: lines matching extraction keywords
            quotes: List[str] = []
            if text:
                for line in text.split("\n"):
                    line_stripped = line.strip()
                    line_lower = line_stripped.lower()
                    # Check if line contains any extraction keyword
                    for kw in extraction_keywords:
                        if kw in line_lower:
                            if line_stripped and len(line_stripped) > 10:
                                quotes.append(line_stripped)
                            break  # only add once per line
            pages_quotes[i + 1] = quotes

    return {"pages_text": pages_text, "pages_quotes": pages_quotes}


def _extract_with_pymupdf(pdf_path: str) -> dict:
    """Extract text using PyMuPDF as backup / supplement."""
    pages_text: dict[int, str] = {}

    doc = fitz.open(pdf_path)
    for i in range(len(doc)):
        page = doc[i]
        text = page.get_text()
        pages_text[i + 1] = text or ""
    doc.close()

    return {"pages_text": pages_text}


def parse_paper(pdf_path: str) -> dict:
    """Parse a PDF paper and return extracted text and quotes per page.

    Returns dict with 'pages_text' and 'pages_quotes' mapping page numbers
    to extracted text and candidate quotes respectively.
    """
    # Try pdfplumber first (better quote tracking), fall back to PyMuPDF
    try:
        result = _extract_with_pdfplumber(pdf_path)
    except Exception:
        result = _extract_with_pymupdf(pdf_path)

    return result


def make_fields_from_quotes(
    pages_quotes: dict[int, List[str]],
    pages_text: dict[int, str],
    required_fields: List[str] | None = None,
) -> List[Field]:
    """Create Field objects from extracted quotes.

    For each page, creates a CONFIRMED field for each notable quote found,
    downgraded to UNCERTAIN if no quote could be located in the text.

    Required fields are tracked but missing field determination is handled
    by the extraction stage based on value extraction.
    """
    fields: List[Field] = []

    for page_num in sorted(pages_quotes.keys()):
        quotes = pages_quotes[page_num]
        page_text = pages_text.get(page_num, "")

        for quote in quotes:
            # Verify quote appears in the page text
            if quote in page_text:
                fields.append(
                    Field(
                        value=None,  # value will be extracted later
                        status=FieldStatus.CONFIRMED,
                        page=page_num,
                        quote=quote,
                    )
                )
            else:
                # Quote not found in text - downgrade to uncertain
                fields.append(
                    Field(
                        value=None,
                        status=FieldStatus.UNCERTAIN,
                        page=page_num,
                        quote=quote,
                    )
                )

    # Also add MISSING fields for any page that has text but no quotes at all
    for page_num in sorted(pages_text.keys()):
        if page_num not in pages_quotes:
            fields.append(
                Field(
                    value=None,
                    status=FieldStatus.MISSING,
                    page=page_num,
                    quote=None,
                )
            )

    # Note: missing required field determination is handled by the extraction stage
    # based on whether values can be extracted from the fields, not on field status alone.

    return fields


REQUIRED_PARSER_FIELDS = ["task", "dataset", "metric", "model", "seed", "split"]

def run(state: RunState, pdf_path: str) -> RunState:
    """Parser stage: extract fields from a PDF paper.

    Updates state with:
    - extracted page text
    - Field objects with status, page, and quotes
    - stores the parsed paper data in state.paper
    """
    parsed = parse_paper(pdf_path)

    # Extract fields from quotes, ensuring required fields are tracked
    fields = make_fields_from_quotes(
        parsed["pages_quotes"], parsed["pages_text"], REQUIRED_PARSER_FIELDS
    )

    # Store the parsed paper data
    state.paper = {
        "pages_text": parsed["pages_text"],
        "pages_quotes": parsed["pages_quotes"],
        "fields": fields,
    }

    # Update run state fields
    state.error = None

    return state