"""d-e38d15: the section key counts top-level sections from the next task-set version on.

v3 gold (published) opens a section at any heading with an IMRaD meaning, so in a
multi-study paper "Method"/"Results" (level 2, inside "Study 1") become sections the
prompt does not ask for, and it carries no title block although the prompt asks for
one. v3 must not change; versions after it get the top-level key and formula v3.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

from framework.pdfforge import bridge
from framework.pdfforge.gold import sections_gold
from framework.pdfforge.model import Block, Paper, Run
import pytest

from framework.publish import IN_PUBLIC_MIRROR

REPO = Path(__file__).resolve().parents[3]


def _paper():
    blocks = []

    def h(text, level=1):
        blocks.append(Block(block_id=f"b{len(blocks)}", kind="heading", runs=[Run(text)], level=level,
                            layout={"canonical": text}))

    def p(text):
        blocks.append(Block(block_id=f"b{len(blocks)}", kind="para", runs=[Run(text)]))

    h("Introduction"); p("intro text")
    h("Study 1"); p("study one lead")
    h("Method", 2); p("method one")
    h("Results", 2); p("results one")
    h("Study 2"); h("Method", 2); p("method two")
    h("Results", 2); p("results two")
    h("General Discussion"); p("discussion")
    return Paper(paper_id="x", seed=1, split="revealed", topic="t", title="T", authors=[],
                 affiliations=[], journal={}, abstract=[Run("abstract text")], keywords=[],
                 blocks=blocks, references=[], cite_style="apa", ref_style="apa")


def _labels(g):
    return [(s["label"], s["heading_text"]) for s in g["gold_sections"]]


def test_published_key_is_unchanged_and_counts_level_two_imrad():
    labels = _labels(sections_gold(_paper()))
    assert ("methods", "Method") in labels and ("results", "Results") in labels
    assert len(labels) == 8


def test_top_level_key_keeps_study_method_inside_the_study():
    g = sections_gold(_paper(), top_level_only=True)
    assert _labels(g) == [("abstract", "Abstract"), ("introduction", "Introduction"),
                          ("other", "Study 1"), ("other", "Study 2"), ("discussion", "General Discussion")]
    study1 = g["gold_full_text"][g["gold_sections"][2]["char_start"]:g["gold_sections"][2]["char_end"]]
    assert "method one" in study1 and "results one" in study1


def _bt():
    paper = _paper()
    return SimpleNamespace(paper=paper, gold={"sections": sections_gold(paper)})


def test_bridge_serves_v3_unchanged_and_the_next_version_corrected():
    spec = SimpleNamespace(task_key="pu1-x", kind="twin", house="h")
    v3 = bridge._arena_gold("pdf-section-structure-v1", spec, _bt(), "v3")
    nxt = bridge._arena_gold("pdf-section-structure-v1", spec, _bt(), "v4")
    assert v3["scoring"] == "v2" and v3["section_count"] == 8
    assert nxt["scoring"] == "v3" and nxt["section_count"] == 5


def _scorer():
    spec = importlib.util.spec_from_file_location(
        "_sections_scorer_nt", REPO / "arenas" / "pdf-section-structure-v1" / "scorer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_sections_scorer_nt"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (REPO / "arenas" / "pdf-section-structure-v1" / "scorer.py").is_file(),
                    reason="pdf-section-structure-v1 (private arena) is not in the public mirror -- NOT verified here")
def test_formula_v3_does_not_charge_the_title_block_the_prompt_asks_for():
    s = _scorer()
    gold = {"gold_sections": [{"label": "abstract", "heading_text": "Abstract"},
                              {"label": "introduction", "heading_text": "Introduction"}]}
    out = {"sections": [{"label": "title", "heading_text": "A Paper", "section_index": 0},
                        {"label": "abstract", "heading_text": "Abstract", "section_index": 1},
                        {"label": "introduction", "heading_text": "Introduction", "section_index": 2}]}
    assert s.score(out, {**gold, "scoring": "v2"})["primary"] < 1.0       # the defect
    assert s.score(out, {**gold, "scoring": "v3"})["primary"] == 1.0
    assert s.formula_id_for({"scoring": "v3"}) == s.FORMULA_ID_V3
    assert len(set(s.FORMULA_IDS)) == 3
