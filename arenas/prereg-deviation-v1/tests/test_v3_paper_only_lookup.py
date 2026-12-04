"""d-5acf50 on task set v3: the paper alone must not reveal which dimensions deviate.

The task is a COMPARISON of two documents. If the paper's own sentences (digits masked, so templates, not values)
tell deviation from consistency without the preregistration, the arena measures template recognition. Measured
2026-12-02 (debt-100 round 2, stream S2) with a lookup trained on public seeds 1-12 and tested on 13-25:
92.8% right against a 54.3% "consistent" base rate; 13 of 16 dimensions at 0.97 or above (data_source 0.95). The same lookup keyed on
both documents reaches 0.97, so the lookup itself works (two-sided control). This test runs a smaller split to stay
fast (train seeds 1-6, test 7-12): 0.923 against a 0.543 base, measured 2026-12-02 with --runxfail.

Not measured: a preregistration-only lookup. The preregistration's wording also branches on the label (e.g.
generator_v3.py "we will report {alt}" vs "we will consider a suitable non-parametric ..."), consult 2026-12-03.

The lookup is given each dimension's own sentences (``explain``); a real paper-only player must find them, so this
is an upper bound on the cue, not a player's score. Held as strict xfail until a task set with counterfactual pairs
(the same paper beside a matching and a non-matching preregistration) ships; the fix is an owner decision because
prereg-deviation is the human-evaluation arena.
"""
from __future__ import annotations

import collections
import importlib.util
import re
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pdv3_gen_paper_only", ARENA / "generator_v3.py")
G3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G3)
STUDIES = G3.load_studies()

#: The paper-only lookup must stay this close to the base rate to count as "the paper alone does not tell".
MARGIN = 0.10


def _norm(t: str) -> str:
    return re.sub(r"\d+(\.\d+)?", "#", t)


def _rows(seeds):
    for seed in seeds:
        for i in range(40):
            ex: dict = {}
            G3.build_task(i, seed, STUDIES, explain=ex)
            for d, v in ex.items():
                yield (d, v["mode"] != "consistent", frozenset(_norm(x) for x in v["paper"]),
                       frozenset(_norm(x) for x in v["preregistration"]))


def _lookup_accuracy(train_seeds, test_seeds, *, both: bool) -> tuple[float, float]:
    table = collections.defaultdict(collections.Counter)
    for d, dev, paper, pre in _rows(train_seeds):
        if both:
            table[(d, paper, pre)][dev] += 1
        else:
            for s in paper:
                table[(d, s)][dev] += 1
    n = right = consistent = 0
    for d, dev, paper, pre in _rows(test_seeds):
        if both:
            c = table.get((d, paper, pre))
            pred = next(iter(c)) if c and len(c) == 1 else False
        else:
            votes = collections.Counter()
            for s in paper:
                c = table.get((d, s))
                if c and len(c) == 1:
                    votes[next(iter(c))] += 1
            pred = votes[True] > votes[False] if votes else False
        n += 1
        right += pred == dev
        consistent += not dev
    return right / n, consistent / n


TRAIN, TEST = range(1, 7), range(7, 13)


def test_control_the_lookup_reads_both_documents_well():
    acc, base = _lookup_accuracy(TRAIN, TEST, both=True)
    assert acc > base + MARGIN, f"the two-document lookup is at {acc:.3f} vs base {base:.3f}: the lookup is broken"


@pytest.mark.xfail(strict=True, reason="d-5acf50: on v3 the paper's sentence templates alone reveal the label "
                                       "(0.923 vs base 0.543 on this split, 2026-12-02); needs counterfactual pairs")
def test_the_paper_alone_does_not_reveal_which_dimensions_deviate():
    acc, base = _lookup_accuracy(TRAIN, TEST, both=False)
    assert acc <= base + MARGIN, f"paper-only lookup {acc:.3f} vs base rate {base:.3f}"
