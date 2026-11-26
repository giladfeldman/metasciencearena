"""Refuse an empty or failed text extraction instead of scoring it (d-6b83c5).

A tool that returns no text (docpluck 2.4.160's T0 step emptied whole documents while the
service still answered 200) or docpluck's in-band failure string ("ERROR: ...", see
docpluck.extract_pdf's docstring) is a FAILED extraction. Passing it on makes a checker see
a paper with no statistics, no sections or no text, and the scorer then grades that
silence as the tool's answer - a false result that looks like a real one.

Covered adapters call require_text() on the text they hand on, so the run records an error
for that task instead: docpluck_library, docpluck_sections and stats_pipeline (its four Python
extractors; the R statcheck_pdf and metacheck modes carry the same check in stats_pipeline.R).
The other text adapters (mineru, docling, grobid, liteparse, docpluck_tables, pdftotext_subprocess,
marker_pdf, llm_pdf) are not covered yet: debt d-0072a2.
"""
from __future__ import annotations


class EmptyExtraction(RuntimeError):
    """The extractor returned no usable text for a non-empty document."""


def require_text(text: str | None, *, tool: str) -> str:
    """Return ``text`` unchanged, or raise EmptyExtraction if it is empty or an in-band error."""
    if text is None or not str(text).strip():
        raise EmptyExtraction(
            f"{tool} returned empty text: an empty extraction is a failure, "
            "not a document without content (d-6b83c5)")
    if str(text).lstrip().startswith("ERROR:"):
        raise EmptyExtraction(f"{tool} reported a failed extraction: {str(text).strip()[:200]}")
    return text
