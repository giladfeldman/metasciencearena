"""d-2d6a62 / K2: from the next task-set version, the reference key states only what the
entry prints.

v3 gold takes venue, issue and the author list from the reference record, so in styles
that print an abbreviated venue (vancouver, ieee, nature), no issue (aom, nature) or
"et al." after k authors, a faithful extractor that leaves unprinted fields null (as the
prompt tells it to) is charged. `printed_only=True` (bridge, versions after v3) fixes it;
v3 is unchanged.
"""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from framework.pdfforge import bridge
from framework.pdfforge.gold import references_gold
from framework.pdfforge.refstyle import _ABBREV, make_reference, render_reference

STYLES = ("apa", "harvard", "aom", "vancouver", "ieee", "nature")


def _paper(style, n_auth=8):
    rng = random.Random(7)
    refs = []
    for k in range(6):
        r = make_reference(rng, k, ["anchoring", "framing"])
        r.authors = (r.authors * 8)[:n_auth] if len(r.authors) < n_auth else r.authors[:n_auth]
        r.authors = [(f"{s}{chr(97 + i)}x", g) for i, (s, g) in enumerate(r.authors)]  # distinct surnames
        r.venue = next(iter(_ABBREV))           # a venue that has an abbreviation
        r.raw_text = render_reference(r, style, k + 1)
        refs.append(r)
    return SimpleNamespace(references=refs, defects=[])


@pytest.mark.parametrize("style", STYLES)
def test_every_stated_field_is_printed(style):
    for g in references_gold(_paper(style), printed_only=True)["gold_references"]:
        raw = g["raw_text"]
        for f in ("venue", "issue", "volume", "fpage", "lpage"):
            if g[f] is not None:
                assert g[f] in raw, (style, f, g[f], raw)
        for a in g["authors"]:
            assert a["surname"] in raw, (style, a, raw)


@pytest.mark.parametrize("style", STYLES)
def test_published_v3_key_still_states_the_record(style):
    full = references_gold(_paper(style))["gold_references"]
    assert all(len(g["authors"]) == 8 and g["issue"] for g in full)


def test_the_published_key_does_demand_unprinted_fields():
    """The defect, measured on the v3 key: some stated field is not printed."""
    unprinted = 0
    for style in STYLES:
        for g in references_gold(_paper(style))["gold_references"]:
            raw = g["raw_text"]
            unprinted += sum(1 for f in ("venue", "issue") if g[f] and g[f] not in raw)
            unprinted += sum(1 for a in g["authors"] if a["surname"] not in raw)
    assert unprinted > 0


def test_bridge_gates_the_printed_key_to_versions_after_v3():
    paper = _paper("nature")
    bt = SimpleNamespace(paper=paper, gold={"references": references_gold(paper)})
    spec = SimpleNamespace(task_key="pu1-x", kind="twin", house="h")
    v3 = bridge._arena_gold("pdf-reference-parsing-v1", spec, bt, "v3")["gold_references"]
    nxt = bridge._arena_gold("pdf-reference-parsing-v1", spec, bt, "v4")["gold_references"]
    assert len(v3[0]["authors"]) == 8 and v3[0]["issue"]
    assert len(nxt[0]["authors"]) == 5 and nxt[0]["issue"] is None
