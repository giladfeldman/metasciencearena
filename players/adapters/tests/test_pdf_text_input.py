"""The text-input and container paths added for the two PDF citation arenas (S1).

Review finding 2026-09-30: these branches shipped with no test. Each test pins one
promise a published score depends on: the model receives the paper's TEXT (not a
megabyte of base64), an extraction failure raises instead of scoring as "found
nothing", AnyStyle runs its document pipeline (`find`, not `parse`), and GROBID is
asked for the printed reference strings.
"""
from __future__ import annotations

import base64
import io
import shutil
import types

import pytest

from players.adapters import openai_compatible as oc

PDF_B64 = base64.b64encode(b"%PDF-1.4 fake bytes that are not a real document").decode()
ENVELOPE = {"task_id": "t", "input": {"document_bytes_b64": PDF_B64, "n_pages": 1,
                                      "filename": "t.pdf", "media_type": "application/pdf"}}
BASE = dict(player_id="p", player_version="v", player_type="ai-model",
            confidence_strategy="native", deterministic=False)


@pytest.fixture
def text_prompt(tmp_path):
    p = tmp_path / "prompt.txt"
    p.write_text("Read this:\n{{INPUT_TEXT}}\nEnd.", encoding="utf-8")
    return p


def test_api_player_receives_the_extracted_text_not_base64(text_prompt, monkeypatch):
    monkeypatch.setenv("T_BASE", "https://api.invalid/v1")
    monkeypatch.setenv("T_KEY", "k")
    monkeypatch.setattr(oc, "_pdf_to_text", lambda b64, t: "PAPER TEXT FROM PDFTOTEXT")
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": '{"references": []}'}}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        sent["prompt"] = json["messages"][0]["content"]
        return Resp()

    monkeypatch.setattr(oc.requests, "post", fake_post)
    ad = oc.OpenAIChatCompletionsAdapter(**BASE, openai_model="m", prompt_template_path=str(text_prompt),
                                         openai_base_url_env="T_BASE", openai_api_key_env="T_KEY",
                                         document_to_text="pdftotext")
    ad.play_task(ENVELOPE, timeout_s=10)
    assert "PAPER TEXT FROM PDFTOTEXT" in sent["prompt"]
    assert PDF_B64 not in sent["prompt"]


def test_an_unknown_document_front_end_is_refused(text_prompt):
    with pytest.raises(ValueError):
        oc.OpenAIChatCompletionsAdapter(**BASE, openai_model="m", prompt_template_path=str(text_prompt),
                                        openai_base_url_env="T_BASE", openai_api_key_env="T_KEY",
                                        document_to_text="ocr")


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="poppler pdftotext not installed")
def test_pdftotext_failure_raises_instead_of_an_empty_answer():
    with pytest.raises(RuntimeError):
        oc._pdf_to_text(PDF_B64, 30)


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="poppler pdftotext not installed")
def test_pdftotext_reads_a_real_pdf():
    pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 720, "Smith J (2020). Anchoring revisited. Cognition 5, 1-9.")
    c.save()
    text = oc._pdf_to_text(base64.b64encode(buf.getvalue()).decode(), 30)
    assert "Anchoring revisited" in text


def test_cli_player_gets_the_same_text_and_no_tools(text_prompt, monkeypatch):
    from players.adapters import llm_pdf
    from players.adapters.llm_pdf_references import LlmPdfReferencesAdapter
    monkeypatch.setattr(oc, "_pdf_to_text", lambda b64, t: "PAPER TEXT FROM PDFTOTEXT")
    seen = {}

    def fake_spawn(argv, *, allow_tools=(), cwd=None, via_recorder=False):
        seen["allow_tools"] = tuple(allow_tools)
        return list(argv), {"cwd": cwd}

    def fake_run(argv, input=None, **kw):
        if list(argv)[1:] == ["--version"]:  # the recorder's CLI-version probe, not the task call
            return types.SimpleNamespace(returncode=0, stdout="0.0.0-test", stderr="")
        seen["prompt"] = input
        return types.SimpleNamespace(returncode=0, stdout='{"references": []}', stderr="")

    monkeypatch.setattr(llm_pdf.hermetic, "spawn_kwargs", fake_spawn)
    monkeypatch.setattr(llm_pdf.subprocess, "run", fake_run)
    ad = LlmPdfReferencesAdapter(**BASE, cli_command=["claude", "--print", "--model", "claude-x"], cli_effort="low",
                                 prompt_template_path=str(text_prompt), document_to_text="pdftotext")
    ad._resolved, ad._template = ["claude", "--print", "--model", "claude-x"], text_prompt.read_text(encoding="utf-8")
    out = ad.play_task(ENVELOPE, timeout_s=10)
    assert "PAPER TEXT FROM PDFTOTEXT" in seen["prompt"] and PDF_B64 not in seen["prompt"]
    assert seen["allow_tools"] == ()
    assert "pdftotext input" in out["player_strategy_notes"]


def test_anystyle_in_a_container_runs_find_not_parse(monkeypatch):
    from players.adapters import anystyle_references as ar
    calls = []

    def fake_run(argv, **kw):
        calls.append(list(argv))
        if argv[0] == "pdftotext":
            open(argv[-1], "w", encoding="utf-8").write("References\nSmith J. A study. 2020.\n")
        return types.SimpleNamespace(returncode=0, stdout="[]", stderr="")

    monkeypatch.setattr(ar.subprocess, "run", fake_run)
    ad = ar.AnystyleReferencesAdapter(**{**BASE, "player_type": "tool", "deterministic": True},
                                      docker_container="sa-anystyle")
    ad.play_task(ENVELOPE, timeout_s=10)
    execs = [c for c in calls if c[:2] == ["docker", "exec"] and "anystyle" in c]
    assert execs and "find" in execs[0] and "parse" not in execs[0]


def test_anystyle_silence_is_an_error_unless_it_says_no_references(monkeypatch):
    from players.adapters import anystyle_references as ar

    def run_with(stderr):
        def fake_run(argv, **kw):
            if argv[0] == "pdftotext":
                open(argv[-1], "w", encoding="utf-8").write("text")
            return types.SimpleNamespace(returncode=0, stdout="", stderr=stderr)
        return fake_run

    ad = ar.AnystyleReferencesAdapter(**{**BASE, "player_type": "tool", "deterministic": True},
                                      docker_container="sa-anystyle")
    monkeypatch.setattr(ar.subprocess, "run", run_with("Analyzing t.txt ...\nno references found."))
    assert ad.play_task(ENVELOPE, timeout_s=10)["references"] == []
    monkeypatch.setattr(ar.subprocess, "run", run_with(""))
    with pytest.raises(RuntimeError):
        ad.play_task(ENVELOPE, timeout_s=10)


def test_grobid_asks_for_the_printed_reference_strings(monkeypatch):
    from players.adapters import grobid_references as gr
    sent = {}

    def fake_post(url, files=None, data=None, timeout=None):
        sent["data"] = data
        return types.SimpleNamespace(raise_for_status=lambda: None,
                                     text='<TEI xmlns="http://www.tei-c.org/ns/1.0"/>')

    monkeypatch.setattr(gr.requests, "post", fake_post)
    ad = gr.GrobidReferencesAdapter(**{**BASE, "player_type": "tool", "deterministic": True})
    ad.play_task(ENVELOPE, timeout_s=10)
    assert sent["data"].get("includeRawCitations") == "1"


# --- 2026-11-18: output converter + page-marked text (Cohere PDF universe) ----------

def _fake_reply(monkeypatch, content, sent):
    monkeypatch.setenv("T_BASE", "https://api.invalid/v1")
    monkeypatch.setenv("T_KEY", "k")

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": content}}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        sent["prompt"] = json["messages"][0]["content"]
        return Resp()

    monkeypatch.setattr(oc.requests, "post", fake_post)


def test_output_coercer_receives_the_reply_text_and_its_result_is_the_answer(text_prompt, monkeypatch):
    mod = types.ModuleType("sa_test_coercer_mod")
    mod.coerce = lambda raw: {"coerced_from": raw}
    monkeypatch.setitem(__import__("sys").modules, "sa_test_coercer_mod", mod)
    sent = {}
    _fake_reply(monkeypatch, 'Here you go: {"references": [{"authors": "x"}]}', sent)
    monkeypatch.setattr(oc, "_pdf_to_text", lambda b64, t: "TEXT")
    ad = oc.OpenAIChatCompletionsAdapter(**BASE, openai_model="m", prompt_template_path=str(text_prompt),
                                         openai_base_url_env="T_BASE", openai_api_key_env="T_KEY",
                                         document_to_text="pdftotext",
                                         openai_output_coercer="sa_test_coercer_mod:coerce")
    out = ad.play_task(ENVELOPE, timeout_s=10)
    assert out == {"coerced_from": 'Here you go: {"references": [{"authors": "x"}]}'}


def test_without_a_coercer_the_strict_json_parse_is_unchanged(text_prompt, monkeypatch):
    sent = {}
    _fake_reply(monkeypatch, '{"references": []}', sent)
    monkeypatch.setattr(oc, "_pdf_to_text", lambda b64, t: "TEXT")
    ad = oc.OpenAIChatCompletionsAdapter(**BASE, openai_model="m", prompt_template_path=str(text_prompt),
                                         openai_base_url_env="T_BASE", openai_api_key_env="T_KEY",
                                         document_to_text="pdftotext")
    assert ad.play_task(ENVELOPE, timeout_s=10) == {"references": []}


@pytest.mark.parametrize("bad", ["no_colon_here", "players.adapters.llm_pdf_sections:no_such_fn",
                                 "no_such_module_xyz:f"])
def test_a_bad_coercer_path_fails_at_construction(text_prompt, bad):
    with pytest.raises((ValueError, AttributeError, ImportError)):
        oc.OpenAIChatCompletionsAdapter(**BASE, openai_model="m", prompt_template_path=str(text_prompt),
                                        openai_base_url_env="T_BASE", openai_api_key_env="T_KEY",
                                        openai_output_coercer=bad)


def test_paged_text_marks_every_page_and_counts_them():
    ff = chr(12)
    text, n = oc._paged_text(f"first{ff}second{ff}")
    assert n == 2
    assert text == "=== Page 1 ===\nfirst\n=== Page 2 ===\nsecond"
    assert oc._paged_text("only")[1] == 1


def test_paged_placeholder_fills_text_and_page_count_and_plain_input_is_untouched(tmp_path, monkeypatch):
    ff = chr(12)
    monkeypatch.setattr(oc, "_pdf_to_text", lambda b64, t: f"p one{ff}p two{ff}p three{ff}")
    paged = tmp_path / "paged.txt"
    paged.write_text("Pages: {{N_PAGES}}\n{{INPUT_TEXT_PAGED}}\nEnd.", encoding="utf-8")
    plain = tmp_path / "plain.txt"
    plain.write_text("{{INPUT_TEXT}}", encoding="utf-8")
    for tpl, check in ((paged, lambda s: "Pages: 3" in s and "=== Page 3 ===\np three" in s
                        and "{{" not in s),
                       (plain, lambda s: "=== Page" not in s and ff in s)):
        sent = {}
        _fake_reply(monkeypatch, "{}", sent)
        ad = oc.OpenAIChatCompletionsAdapter(**BASE, openai_model="m", prompt_template_path=str(tpl),
                                             openai_base_url_env="T_BASE", openai_api_key_env="T_KEY",
                                             document_to_text="pdftotext")
        ad.play_task(ENVELOPE, timeout_s=10)
        assert check(sent["prompt"]), sent["prompt"]


def test_every_text_front_end_player_actually_sends_the_text():
    """Class guard: a document_to_text player whose prompt has no text placeholder sends
    the model the instructions WITHOUT the paper, and every answer is then a guess."""
    from pathlib import Path
    from framework.registry import load_registry
    root = Path(__file__).resolve().parents[3]
    bad, skipped, checked = [], [], 0
    for e in load_registry(root / "players" / "registry.yaml"):
        if not (e.get("document_to_text") or e.get("anthropic_document_to_text")):
            continue
        path = root / e["prompt_template_path"]
        if not path.is_file():
            # The public mirror leaves out unpublished arenas (stats-from-pdf-v1), prompts
            # included. Skip only where the whole arena folder is absent; a checkout that has
            # the arena but lost its prompt is a failure.
            arena = path.parents[1]
            if arena.parent.name == "arenas" and not arena.is_dir():
                skipped.append(path.relative_to(root).as_posix())
                continue
            bad.append(e["player_id"] + f" (prompt {path.relative_to(root).as_posix()} is missing)")
            continue
        tpl = path.read_text(encoding="utf-8")
        if "{{INPUT_TEXT}}" not in tpl and "{{INPUT_TEXT_PAGED}}" not in tpl:
            bad.append(e["player_id"])
        if "{{PDF_PATH}}" in tpl:
            bad.append(e["player_id"] + " (asks for a PDF path it never gets)")
        checked += 1
    assert not bad, bad
    if not checked:
        pytest.skip("no text front-end player's prompt is in this checkout; absent: "
                    + ", ".join(sorted(set(skipped))))


def test_every_cohere_pdf_player_uses_the_same_converter_as_the_claude_players():
    """Parity: the Claude players on the PDF arenas parse replies through a permissive
    converter; a Cohere player without one loses tasks to extra fields (Sept 2026: 4 of 11
    and 7 of 11 reference-parsing tasks). Every Cohere -via-pdftotext entry must resolve one."""
    import importlib
    from pathlib import Path
    from framework.registry import load_registry
    root = Path(__file__).resolve().parents[3]
    seen = 0
    for e in load_registry(root / "players" / "registry.yaml"):
        if not (e["player_id"].startswith("cohere-") and e.get("document_to_text")):
            continue
        seen += 1
        mod, _, fn = (e.get("openai_output_coercer") or ":").partition(":")
        assert mod and fn, e["player_id"]
        assert callable(getattr(importlib.import_module(mod), fn)), e["player_id"]
    assert seen >= 27


# --- 2026-11-18, consult round 16 (Sonnet) findings 1-4 ---------------------------------

def test_placeholder_text_inside_the_paper_is_not_substituted():
    paper = "We write {{N_PAGES}} and {{INPUT_TEXT_PAGED}} literally."
    out = oc._fill_template("Pages {{N_PAGES}}\n{{INPUT_TEXT_PAGED}}", paper)
    assert out.startswith("Pages 1\n=== Page 1 ===\n")
    assert paper in out


def test_a_template_with_both_text_slots_is_refused():
    with pytest.raises(RuntimeError):
        oc._fill_template("{{INPUT_TEXT}} and {{INPUT_TEXT_PAGED}}", "x")


def _coercer_adapter(text_prompt, monkeypatch, body):
    monkeypatch.setenv("T_BASE", "https://api.invalid/v1")
    monkeypatch.setenv("T_KEY", "k")
    monkeypatch.setattr(oc, "_pdf_to_text", lambda b64, t: "TEXT")

    class Resp:
        status_code = 200
        headers = {}
        text = ""

        def raise_for_status(self):
            pass

        def json(self):
            return body

    monkeypatch.setattr(oc.requests, "post", lambda *a, **k: Resp())
    return oc.OpenAIChatCompletionsAdapter(
        **BASE, openai_model="m", prompt_template_path=str(text_prompt),
        openai_base_url_env="T_BASE", openai_api_key_env="T_KEY", document_to_text="pdftotext",
        openai_output_coercer="players.adapters.llm_pdf_sections:_coerce_sections")


def test_a_reply_cut_off_at_the_ceiling_is_not_scored_through_a_converter(text_prompt, monkeypatch):
    body = {"choices": [{"finish_reason": "length",
                         "message": {"content": '{"sections": [{"label": "abstract", "heading_text": "A"}]}'}}]}
    ad = _coercer_adapter(text_prompt, monkeypatch, body)
    with pytest.raises(RuntimeError, match="output ceiling"):
        ad.play_task(ENVELOPE, timeout_s=10)


def test_a_reply_without_text_is_a_clear_error(text_prompt, monkeypatch):
    body = {"choices": [{"finish_reason": "stop", "message": {"content": None}}]}
    ad = _coercer_adapter(text_prompt, monkeypatch, body)
    with pytest.raises(RuntimeError, match="no text content"):
        ad.play_task(ENVELOPE, timeout_s=10)


@pytest.mark.parametrize("path,key", [("players.adapters.llm_pdf_sections:_coerce_sections", "sections"),
                                      ("players.adapters.llm_pdf_tables:_coerce_tables", "tables"),
                                      ("players.adapters.llm_stats_pdf:coerce_stats_pdf", "results"),
                                      ("players.adapters.llm_pdf_references:_coerce_references", "references"),
                                      ("players.adapters.llm_pdf_citations:_coerce_citations", None)])
@pytest.mark.parametrize("raw", ["", "Sorry, I cannot help.", '{"other": 1}', '{"x": [1, 2', "[1, 2]"])
def test_every_pdf_converter_raises_on_an_unreadable_reply(path, key, raw):
    """Class: a converter that returns an empty answer for garbage publishes 'found nothing'."""
    import importlib
    from players.adapters.llm_pdf_references import UnparseableModelReply
    mod, _, fn = path.partition(":")
    with pytest.raises(UnparseableModelReply):
        getattr(importlib.import_module(mod), fn)(raw)
