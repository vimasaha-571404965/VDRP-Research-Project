"""Stage 2 helper: select relevant paper sections within the token budget."""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel, Field

from vdrp.pdf_parser import ParsedPaper

logger = logging.getLogger(__name__)

# Matches common numbered or unnumbered academic section headings on a single line.
_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+|[IVX]+\.\s+)?"
    r"(abstract|introduction|related\s+work|literature\s+review|background|"
    r"dataset[s]?|data|corpus|method(?:ology|s)?|approach|model(?:s|ling)?|"
    r"experimental\s+setup|experiments?|evaluation|implementation|setup|"
    r"results?|findings|discussion|conclusion[s]?|acknowledg(?:e)?ments?|"
    r"references?|bibliography|appendix)\s*:?\s*$",
    re.IGNORECASE,
)

_DROP_KEYWORDS = (
    "related work",
    "literature review",
    "references",
    "reference",
    "bibliography",
    "acknowledgement",
    "acknowledgements",
    "acknowledgment",
    "acknowledgments",
)


class SelectedText(BaseModel):
    """Result of section selection and token-budget capping."""

    text: str
    estimated_tokens: int
    kept_sections: list[str] = Field(default_factory=list)
    dropped_sections: list[str] = Field(default_factory=list)
    truncated: bool = False


def estimate_tokens(text: str) -> int:
    """Estimate token count using chars // 4 (spec section 6, Stage 2)."""
    return len(text) // 4


def _should_drop(heading: str) -> bool:
    norm = re.sub(r"\s+", " ", heading.strip().lower()).rstrip(":")
    norm = re.sub(r"^(?:\d+(?:\.\d+)*\.?\s+|[ivx]+\.\s+)", "", norm)
    return any(norm == kw or norm.startswith(kw + " ") for kw in _DROP_KEYWORDS)


def _split_into_sections(paper: ParsedPaper) -> list[tuple[str, int, str]]:
    """Return list of (heading, page_num, body_text) segments."""
    segments: list[tuple[str, int, list[str]]] = []
    current_heading = "Header/Title"
    current_page = paper.pages[0].page if paper.pages else 1
    current_lines: list[str] = []

    for page in paper.pages:
        current_lines.append(f"[Page {page.page}]")
        for line in page.text.splitlines():
            if _HEADING_RE.match(line):
                if current_lines:
                    segments.append((current_heading, current_page, current_lines))
                current_heading = line.strip()
                current_page = page.page
                current_lines = [f"[Page {page.page}] {line.strip()}"]
            else:
                current_lines.append(line)

    if current_lines:
        segments.append((current_heading, current_page, current_lines))

    return [(h, p, "\n".join(lines).strip()) for h, p, lines in segments if "\n".join(lines).strip()]


def _collect_tables(paper: ParsedPaper) -> str:
    blocks: list[str] = []
    for page in paper.pages:
        for tbl in page.tables:
            md = tbl.to_markdown()
            if md:
                blocks.append(md)
    return "\n\n".join(blocks)


def select_sections(
    paper: ParsedPaper,
    *,
    token_cap: int = 12_000,
    section_selection: bool = True,
) -> SelectedText:
    """Keep relevant sections and tables within token_cap; drop references/related work."""
    kept_sections: list[str] = []
    dropped_sections: list[str] = []
    kept_blocks: list[str] = []

    if section_selection:
        for heading, page_num, body in _split_into_sections(paper):
            label = f"{heading} (p.{page_num})"
            if _should_drop(heading):
                dropped_sections.append(label)
                continue
            kept_sections.append(label)
            kept_blocks.append(body)
        tables_text = _collect_tables(paper)
        if tables_text:
            kept_sections.append("Tables")
            kept_blocks.append(tables_text)
    else:
        for page in paper.pages:
            kept_sections.append(f"Full page {page.page}")
            body = page.combined_text()
            if body:
                kept_blocks.append(f"[Page {page.page}]\n{body}")

    combined = "\n\n".join(kept_blocks)
    char_cap = max(0, token_cap * 4)
    truncated = False
    if len(combined) > char_cap:
        combined = combined[:char_cap]
        truncated = True
        logger.warning(
            "Selected paper text exceeded %d-token cap; truncated to %d chars.",
            token_cap,
            char_cap,
        )

    if dropped_sections:
        logger.info("Dropped sections during extraction prep: %s", ", ".join(dropped_sections))

    return SelectedText(
        text=combined,
        estimated_tokens=estimate_tokens(combined),
        kept_sections=kept_sections,
        dropped_sections=dropped_sections,
        truncated=truncated,
    )
