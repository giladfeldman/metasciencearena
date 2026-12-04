"""Owner ruling 1 (2026-12-03; d-33d80d, d-a7a8c5, d-66c2d7): when a model's reply holds more
than one complete JSON answer, the LAST complete answer is scored, in every reader, through
one shared reader (framework.answer_parse.extract_json_value / extract_json_object).

Mechanism: a reader picked SOME complete block of a reply that holds several -- the first
(the shared reader, contributions, build_tasks), or the span from the first `{` to the last
`}` (the llm_pdf_* readers, the stats-from-pdf reader, the regcheck shim, the R harvester),
which for two answers is not JSON at all, so the answer was lost as unparseable.

Members, one parametrized case each, every one watched failing on the code before the ruling
(57f52083) except where marked:
  shared       framework.answer_parse.extract_json_value (every SubprocessCli/API/Gemini/
               Codex/Antigravity/ModelProxy/image adapter, the Kaggle bundle, kaggle_replay,
               the arena analysis tools and rescore_i4r_board_r go through it)
  agentic      players.adapters.agentic_container._last_json_object (already last-wins:
               the 'differ' case passed before; it now goes through the shared reader)
  pdf_text     players.adapters.llm_pdf._coerce_output
  references   players.adapters.llm_pdf_references._coerce_references
  citations    players.adapters.llm_pdf_citations._coerce_citations
  sections     players.adapters.llm_pdf_sections._coerce_sections
  tables       players.adapters.llm_pdf_tables._coerce_tables
  stats_pdf    players.adapters.llm_stats_pdf.coerce_stats_pdf
  contrib      framework.contributions._json_object (contribution / intake reviews)
  regcheck     players.regcheck_shim.openai_shim._coerce_json_object
  build_tasks  arenas/citation-claim-fidelity-v1/tools/build_tasks._json_block (gold labeler)
  r_harvest    arenas/code-translation-r-v1/r_runner._extract_json (R stdout, same mechanism)

For each member: two DIFFERENT complete answers -> the last; the same answer twice -> that
answer; prose after the last answer -> still the last answer.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(rel: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # a module defining dataclasses must be importable by name
    spec.loader.exec_module(mod)
    return mod


def _shared(t):
    from framework.answer_parse import extract_json_value
    return extract_json_value(t)


def _agentic(t):
    from players.adapters.agentic_container import _last_json_object
    return _last_json_object(t)


def _pdf_text(t):
    from players.adapters.llm_pdf import _coerce_output
    return _coerce_output(t)


def _references(t):
    from players.adapters.llm_pdf_references import _coerce_references
    return _coerce_references(t)


def _citations(t):
    from players.adapters.llm_pdf_citations import _coerce_citations
    return _coerce_citations(t)


def _sections(t):
    from players.adapters.llm_pdf_sections import _coerce_sections
    return _coerce_sections(t)


def _tables(t):
    from players.adapters.llm_pdf_tables import _coerce_tables
    return _coerce_tables(t)


def _stats_pdf(t):
    from players.adapters.llm_stats_pdf import coerce_stats_pdf
    return coerce_stats_pdf(t)


def _contrib(t):
    from framework import contributions
    reader = getattr(contributions, "_json_object", None) or getattr(contributions, "_first_json_object")
    return reader(t)


def _regcheck(t):
    from players.regcheck_shim.openai_shim import _coerce_json_object
    return json.loads(_coerce_json_object(t))


def _build_tasks(t):
    return _load("arenas/citation-claim-fidelity-v1/tools/build_tasks.py", "_r1_build_tasks")._json_block(t)


def _r_harvest(t):
    return _load("arenas/code-translation-r-v1/r_runner.py", "_r1_r_runner")._extract_json(t)


def _obj(key, v):
    return json.dumps({key: v})


#: member -> (reader, first answer, second answer)
MEMBERS = {
    "shared": (_shared, '{"v": 1}', '{"v": 2}'),
    "agentic": (_agentic, '{"v": 1}', '{"v": 2}'),
    "pdf_text": (_pdf_text, _obj("full_text", "draft page"), _obj("full_text", "final page")),
    "references": (_references, _obj("references", [{"raw_text": "A. Draft (2001)."}]),
                   _obj("references", [{"raw_text": "B. Final (2002)."}])),
    "citations": (_citations, _obj("markers", [{"marker_text": "[1]", "reference_ids": ["1"]}]),
                  _obj("markers", [{"marker_text": "[2]", "reference_ids": ["2"]}])),
    "sections": (_sections, _obj("sections", [{"label": "methods", "heading_text": "Draft"}]),
                 _obj("sections", [{"label": "results", "heading_text": "Final"}])),
    "tables": (_tables, _obj("tables", [{"label": "Table 1", "n_rows": 1, "n_cols": 1, "cells": []}]),
               _obj("tables", [{"label": "Table 2", "n_rows": 2, "n_cols": 2, "cells": []}])),
    "stats_pdf": (_stats_pdf, _obj("results", [{"test_type": "t", "statistic": 1.0}]),
                  _obj("results", [{"test_type": "F", "statistic": 2.0}])),
    "contrib": (_contrib, '{"verdict": "reject"}', '{"verdict": "accept"}'),
    "regcheck": (_regcheck, '{"answer": "draft"}', '{"answer": "final"}'),
    "build_tasks": (_build_tasks, '[{"id": 1, "label": "consistent"}]', '[{"id": 1, "label": "contradicts"}]'),
    "r_harvest": (_r_harvest, '{"mean_age": 1.0}', '{"mean_age": 2.0}'),
}


@pytest.mark.parametrize("member", sorted(MEMBERS))
def test_two_different_answers_the_last_is_read(member):
    read, first, second = MEMBERS[member]
    got = read(first + "\n\nCorrected output:\n" + second)
    assert got == read(second)
    assert got != read(first)


@pytest.mark.parametrize("member", sorted(MEMBERS))
def test_the_same_answer_twice_is_that_answer(member):
    read, first, _ = MEMBERS[member]
    assert read(first + "\n\n" + first) == read(first)


@pytest.mark.parametrize("member", sorted(MEMBERS))
def test_prose_after_the_last_answer_is_ignored(member):
    read, first, second = MEMBERS[member]
    got = read("Here is a draft:\n" + first + "\nCorrected:\n" + second + "\nThat is my final answer.")
    assert got == read(second)


def test_fenced_draft_then_fenced_correction_the_last_fence_wins():
    assert _shared('```json\n{"v": 1}\n```\nCorrected:\n```json\n{"v": 2}\n```') == {"v": 2}


def test_inner_record_of_the_last_answer_is_never_taken_for_the_answer():
    assert _shared('{"a": 1}\nFinal: {"rows": [{"x": 1}, {"x": 2}]}') == {"rows": [{"x": 1}, {"x": 2}]}


def test_an_array_of_records_in_prose_is_the_array_not_its_last_record():
    assert _shared('Here: [{"x": 1}, {"x": 2}] done') == [{"x": 1}, {"x": 2}]


def test_an_object_answer_beats_a_later_prose_bracket():
    assert _shared('{"v": 1}\nSee reference [1].') == {"v": 1}


def test_pdf_text_reader_keeps_citation_markers_as_page_text():
    out = _pdf_text("Introduction. Prior work [1] and [2, 3] found this.")
    assert out["full_text"].startswith("Introduction")


def test_refusals_are_kept_a_cut_off_last_answer_is_not_replaced_by_the_complete_draft():
    with pytest.raises(ValueError, match="unfinished"):
        _shared('{"v": 1}\nCorrected output:\n{"v": [2, ')
