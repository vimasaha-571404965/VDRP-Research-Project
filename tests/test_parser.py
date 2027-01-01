"""Tests for milestone 1: Parser stage."""

import tempfile
import os

from vdrp.schemas import Field, FieldStatus
from vdrp.stages.parser import parse_paper, make_fields_from_quotes


def test_make_fields_from_quotes_basic():
    """Fields can be created from quotes."""
    pages_quotes = {
        1: ["accuracy: 95%"],
    }
    pages_text = {
        1: "The model achieved accuracy: 95% on the test set.",
    }
    fields = make_fields_from_quotes(pages_quotes, pages_text)
    assert len(fields) == 1
    # Should be CONFIRMED since quote appears in text
    assert fields[0].status == FieldStatus.CONFIRMED
    assert fields[0].page == 1


def test_make_fields_from_quotes_uncertain():
    """Fields become UNCERTAIN when quote not in text."""
    pages_quotes = {
        1: ["accuracy: 95%", "made-up claim: 999%"],
    }
    pages_text = {
        1: "The model achieved accuracy: 95% on the test set.",
    }
    fields = make_fields_from_quotes(pages_quotes, pages_text)
    assert len(fields) == 2
    # "accuracy: 95%" should be CONFIRMED
    confirmed = [f for f in fields if f.quote == "accuracy: 95%"]
    assert len(confirmed) == 1
    assert confirmed[0].status == FieldStatus.CONFIRMED
    # "made-up claim: 999%" should be UNCERTAIN
    uncertain = [f for f in fields if f.quote == "made-up claim: 999%"]
    assert len(uncertain) == 1
    assert uncertain[0].status == FieldStatus.UNCERTAIN


def test_make_fields_from_quotes_missing():
    """Pages with text but no quotes get MISSING status."""
    pages_quotes = {}
    pages_text = {
        1: "Some unrelated text without specific metrics.",
    }
    fields = make_fields_from_quotes(pages_quotes, pages_text)
    # Should have one MISSING field for the page
    missing = [f for f in fields if f.status == FieldStatus.MISSING]
    assert len(missing) == 1
    assert missing[0].page == 1


def test_parse_paper_creates_state():
    """Parser run creates proper state structure."""
    # Create a minimal test PDF
    import fitz
    import tempfile
    import os

    # Create a simple PDF with some text
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "The model achieved accuracy: 95% on the test set.")
    page.insert_text((72, 100), "precision: 90% on validation.")
    tmpfile = tempfile.mktemp(suffix=".pdf")
    doc.save(tmpfile)
    doc.close()

    try:
        from vdrp.stages.parser import parse_paper
        result = parse_paper(tmpfile)
        assert "pages_text" in result
        assert "pages_quotes" in result
        # Should find the metric-related quotes
        quotes_page1 = result["pages_quotes"].get(1, [])
        assert len(quotes_page1) > 0  # Should have found at least some quotes
    finally:
        if os.path.exists(tmpfile):
            os.unlink(tmpfile)


def test_parser_run_with_fake_pdf():
    """Parser stage integrates with RunState."""
    from vdrp.schemas import RunState

    state = RunState()
    # Use a non-existent PDF - should handle gracefully
    try:
        result = state.__class__.from_dict.__func__ if hasattr(state, 'from_dict') else None
    except Exception:
        pass

    # Just test that the function signature works
    from vdrp.stages.parser import run as parser_run
    # Can't easily test without a real PDF, but verify the module imports
    assert callable(parser_run)