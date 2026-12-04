"""One fill for text prompt templates: {{INPUT_TEXT}}, {{INPUT_TEXT_PAGED}}, {{N_PAGES}} (d-2f5c9e).

MECHANISM FIXED. Each adapter filled its template with its own ``.replace("{{INPUT_TEXT}}", ...)``.
A *_text template that asks for page markers ({{INPUT_TEXT_PAGED}}) or a page count ({{N_PAGES}})
was then sent with those placeholders left literal: the model received a prompt with NO paper
text and no error was raised. Only the OpenAI-compatible adapter filled all three. Every text
path now fills through ``fill_template``, and ``fill_template`` refuses to return a prompt that
still names one of these placeholders.
"""
from __future__ import annotations

import re

_PLACEHOLDER_RE = re.compile(r"\{\{(INPUT_TEXT|INPUT_TEXT_PAGED|N_PAGES)\}\}")


class UnfilledPlaceholder(RuntimeError):
    """A prompt would be sent with a text placeholder still in it."""


def paged_text(text: str) -> tuple[str, int]:
    """pdftotext text with an explicit marker before each page; returns (text, pages).

    pdftotext ends every page with a form feed (U+000C). A model cannot be asked
    for a page number it has no way to count, so a prompt that wants pages uses
    {{INPUT_TEXT_PAGED}}, which puts "=== Page N ===" in front of page N. Plain
    {{INPUT_TEXT}} is left exactly as before (the existing -via-pdftotext boards).
    """
    pages = text.split("\f")
    if len(pages) > 1 and not pages[-1].strip():
        pages = pages[:-1]
    return "\n".join(f"=== Page {i} ===\n{pg}" for i, pg in enumerate(pages, 1)), len(pages)


def fill_template(template: str, input_str: str) -> str:
    """Fill {{INPUT_TEXT}}, {{INPUT_TEXT_PAGED}} and {{N_PAGES}} in ONE pass over the
    template, so a placeholder-shaped string inside the paper is never substituted.
    A template may carry the document once: both text slots would send it twice."""
    names = set(_PLACEHOLDER_RE.findall(template))
    if {"INPUT_TEXT", "INPUT_TEXT_PAGED"} <= names:
        raise RuntimeError("prompt template has both {{INPUT_TEXT}} and {{INPUT_TEXT_PAGED}}; "
                           "the document would be sent twice")
    if names and not names & {"INPUT_TEXT", "INPUT_TEXT_PAGED"}:
        raise UnfilledPlaceholder("prompt template names {{N_PAGES}} but has no text slot "
                                  "({{INPUT_TEXT}} or {{INPUT_TEXT_PAGED}}): the document would not be sent")
    paged = n_pages = None
    if names & {"INPUT_TEXT_PAGED", "N_PAGES"}:
        paged, n_pages = paged_text(input_str)

    def sub(m: "re.Match[str]") -> str:
        name = m.group(1)
        if name == "INPUT_TEXT":
            return input_str
        if name == "INPUT_TEXT_PAGED":
            return paged
        return str(n_pages)

    return _PLACEHOLDER_RE.sub(sub, template)
