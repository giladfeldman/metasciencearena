"""d-20eba2: the committed v3 answer keys must carry the formula selector the bridge serves.

`bridge._arena_gold` stamps `scoring: "v2"` on four arenas' gold, but the committed
`task_sets/v3/_ground_truth.json` of pdf-table-extraction-v1 and pdf-section-structure-v1
was dumped (2026-10-20) before that key existed. Anything scoring from the committed file
(contribution intake, framework/contributions.py, contrib_intake.py, and the api-pdfv3
batch) silently applied formula v1 while the runner applied v2: on 2026-11-16 the two
Anthropic API rows of both boards carried formula ...-v1 beside eight players on ...-v2.

The check needs no PDF build: `_arena_gold` is called on a stub, so the expected key
comes from the bridge code itself, not from a list kept here.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from framework.pdfforge import bridge

REPO = Path(__file__).resolve().parents[3]


def _served_scoring(arena: str):
    deep = lambda: defaultdict(deep)  # noqa: E731
    spec = SimpleNamespace(task_key="pu1-x", kind="twin", house="h")
    bt = SimpleNamespace(gold=deep(), paper=SimpleNamespace(defects=[]))
    return bridge._arena_gold(arena, spec, bt).get("scoring")


@pytest.mark.parametrize("arena", bridge.ARENAS)
def test_committed_v3_gold_carries_the_served_formula_selector(arena):
    path = REPO / "arenas" / arena / "task_sets" / "v3" / "_ground_truth.json"
    if not path.exists():
        pytest.skip(f"{arena} has no committed v3 gold")
    served = _served_scoring(arena)
    d = json.loads(path.read_text(encoding="utf-8"))
    assert d, f"{path} is empty (a zero would be a false green)"
    wrong = [tid for tid, v in d.items()
             if tid.startswith("pu1-") and v["ground_truth"].get("scoring") != served]
    assert not wrong, (f"{arena}: {len(wrong)} of {len(d)} committed v3 gold entries lack "
                       f"scoring={served!r} that bridge serves, e.g. {wrong[:3]}")


def test_the_check_is_not_vacuous():
    """At least the four arenas known to select formula v2 are seen as doing so."""
    served = {a: _served_scoring(a) for a in bridge.ARENAS}
    assert sum(1 for v in served.values() if v == "v2") >= 4, served
