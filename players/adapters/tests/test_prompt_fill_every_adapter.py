"""Every text-prompt path fills {{INPUT_TEXT_PAGED}} and {{N_PAGES}}, not only {{INPUT_TEXT}} (d-2f5c9e).

MECHANISM. Each adapter filled its template with its own ``.replace("{{INPUT_TEXT}}", ...)``, so a
*_text template asking for page markers was sent with NO paper text and no error. One test per
member of that class: Anthropic (pdftotext path and plain-text path), the generic CLI adapter,
Codex, Gemini native, the CLI PDF adapter's text path, and the Claude image adapter.
"""
from __future__ import annotations

import pytest

from framework import prompt_fill
from framework.player_adapter import SubprocessCliAdapter
from players.adapters import anthropic_api, codex_cli, gemini_native, llm_image, llm_pdf
from players.adapters import openai_compatible as oc

FF = "\f"
PAPER = f"alpha page{FF}beta page{FF}"
PAGED_TPL = "Pages: {{N_PAGES}}\n{{INPUT_TEXT_PAGED}}\nEnd."


def _assert_paged(prompt: str):
    assert "{{" not in prompt, prompt
    assert "Pages: 2" in prompt
    assert "=== Page 2 ===\nbeta page" in prompt


def _bare(cls, **attrs):
    obj = cls.__new__(cls)
    obj.player_id = "p"
    obj.prompt_format = "replace"
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def test_anthropic_pdftotext_path(monkeypatch):
    monkeypatch.setattr(oc, "_pdf_to_text", lambda b64, t: PAPER)
    msgs = anthropic_api.build_messages(PAGED_TPL, {"input": {"document_bytes_b64": "eA=="}},
                                        document_to_text="pdftotext")
    _assert_paged(msgs[0]["content"])


def test_anthropic_text_path():
    msgs = anthropic_api.build_messages(PAGED_TPL, {"input": {"text": PAPER}})
    _assert_paged(msgs[0]["content"])


def test_generic_cli_adapter():
    a = _bare(SubprocessCliAdapter, _template=PAGED_TPL)
    _assert_paged(a._fill_text_prompt({"input": {"text": PAPER}}))


def test_codex_cli():
    a = _bare(codex_cli.CodexCliAdapter, _template=PAGED_TPL)
    _assert_paged(a.render_prompt({"input": {"text": PAPER}}))


def test_gemini_native():
    a = _bare(gemini_native.GeminiGenerateContentAdapter, _template=PAGED_TPL)
    _assert_paged(a._render({"input": {"text": PAPER}}))


def test_cli_pdf_text_path():
    a = _bare(llm_pdf.LlmCliPdfAdapter, _template=PAGED_TPL)
    _assert_paged(a._text_prompt(PAPER))


def test_claude_image_adapter():
    a = _bare(llm_image.ClaudeCliImageAdapter, _template=PAGED_TPL)
    _assert_paged(a.render_prompt({"input": {"text": PAPER}}, "img.png"))


def test_openai_compatible_uses_the_shared_fill():
    assert oc._fill_template is prompt_fill.fill_template


def test_a_page_count_without_a_text_slot_is_refused():
    with pytest.raises(prompt_fill.UnfilledPlaceholder):
        prompt_fill.fill_template("Pages: {{N_PAGES}}", PAPER)


def test_plain_input_text_unchanged():
    assert prompt_fill.fill_template("A {{INPUT_TEXT}} B", "x{{N_PAGES}}y") == "A x{{N_PAGES}}y B"
