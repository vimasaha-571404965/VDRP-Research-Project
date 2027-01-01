"""Stage 1: PDF parser extracting text and tables per page with scanned-PDF detection.

All extracted text is strictly data, never instructions (Non-Negotiable Rule 9).
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pdfplumber
import pymupdf
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ScannedPDFError(RuntimeError):
    """Raised when a PDF has almost no extractable text (no OCR in MVP)."""


class ParsedTable(BaseModel):
    """One table extracted from a PDF page."""

    page: int
    rows: list[list[str]] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render table rows as compact pipe-separated text."""
        if not self.rows:
            return ""
        lines = [" | ".join(cell.replace("\n", " ").strip() for cell in row) for row in self.rows]
        return f"[Page {self.page} Table]\n" + "\n".join(lines)


class ParsedPage(BaseModel):
    """Extracted text and tables for one 1-indexed PDF page."""

    page: int
    text: str = ""
    tables: list[ParsedTable] = Field(default_factory=list)

    def combined_text(self) -> str:
        """Return page text followed by any rendered tables."""
        parts = [self.text.strip()] if self.text.strip() else []
        for tbl in self.tables:
            md = tbl.to_markdown()
            if md:
                parts.append(md)
        return "\n\n".join(parts)


class ParsedPaper(BaseModel):
    """Full parsed representation of a PDF paper."""

    path: str
    paper_hash: str
    pages: list[ParsedPage] = Field(default_factory=list)

    @property
    def num_pages(self) -> int:
        return len(self.pages)

    @property
    def total_chars(self) -> int:
        return sum(len(p.text.strip()) for p in self.pages)

    def page_map(self) -> dict[int, str]:
        """Map 1-indexed page number -> combined text (including tables)."""
        return {p.page: p.combined_text() for p in self.pages}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_with_pdfplumber(path: Path) -> list[ParsedPage]:
    pages: list[ParsedPage] = []
    with pdfplumber.open(str(path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            raw_tables = page.extract_tables() or []
            tables: list[ParsedTable] = []
            for raw_tbl in raw_tables:
                cleaned = [
                    ["" if cell is None else str(cell).strip() for cell in row]
                    for row in raw_tbl
                    if any(cell is not None and str(cell).strip() for cell in row)
                ]
                if cleaned:
                    tables.append(ParsedTable(page=idx, rows=cleaned))
            pages.append(ParsedPage(page=idx, text=text, tables=tables))
    return pages


def _extract_with_pymupdf(path: Path) -> list[ParsedPage]:
    pages: list[ParsedPage] = []
    with pymupdf.open(str(path)) as doc:
        for idx in range(len(doc)):
            text = doc[idx].get_text() or ""
            pages.append(ParsedPage(page=idx + 1, text=text, tables=[]))
    return pages


def parse_pdf(
    pdf_path: Path | str,
    *,
    min_chars_per_page: int = 20,
    min_total_chars: int = 50,
) -> ParsedPaper:
    """Parse a PDF into pages with text and tables, stopping on scanned PDFs."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    paper_hash = _sha256_file(path)
    try:
        pages = _extract_with_pdfplumber(path)
    except Exception as exc:
        logger.warning("pdfplumber failed on %s (%s); falling back to pymupdf.", path, exc)
        pages = _extract_with_pymupdf(path)

    if not pages:
        raise ScannedPDFError(f"PDF has no pages: {path}")

    paper = ParsedPaper(path=str(path), paper_hash=paper_hash, pages=pages)
    avg_chars = paper.total_chars / max(1, paper.num_pages)
    if paper.total_chars < min_total_chars or avg_chars < min_chars_per_page:
        raise ScannedPDFError(
            f"PDF appears to be scanned or has too little extractable text "
            f"({paper.total_chars} chars across {paper.num_pages} page(s)). "
            "OCR is not supported in the MVP."
        )
    return paper
