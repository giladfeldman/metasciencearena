"""The quote guard credits any verbatim abstract text, relevant or not (d-3df722, 2026-11-16).

`quote_in_abstract` asks only whether the quote occurs in the abstract (citeclaim's
locateQuote, pinned by tests/quote_parity.json in both repositories). So one sentence of the
abstract, pasted as evidence for every claim, passes the guard for every verdict. Measured on
the 5 revealed v4 tasks: a constant "contradicts" quoting the abstract's first sentence scores
0.60, all-silent 0.333, constant "consistent" with the same quote 0.333.

Held as a strict xfail: the fix (a quote must bear on the claim it is cited for) changes the
shared spec, so it lands in citeclaim and here together, under a new FORMULA_ID. Every record
on this board is held-out, so by the owner's 2026-11-16 decision the published scores stand
with a dated known-defect note (arena.yaml, above benchmark_splits).
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ARENA / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


scorer = _load("_ccf_scorer_irrelevant", "scorer.py")
generator = _load("_ccf_generator_irrelevant", "generator.py")


def _mean(verdict_of):
    scores = []
    for env in generator.generate("v4", 0):
        gt = generator.ground_truth(env["task_id"])
        n = len(gt["items"])
        first = re.split(r"(?<=[.!?])\s", gt["abstract"])[0]
        out = {"items": [dict(id=k, **verdict_of(first)) for k in range(1, n + 1)]}
        scores.append(scorer.score(out, gt)["primary"])
    assert len(scores) == 5, "the revealed v4 set changed size: re-measure"
    return sum(scores) / len(scores)


def test_measured_baselines():
    silent = _mean(lambda q: {"verdict": "silent"})
    assert abs(silent - 1 / 3) < 1e-9
    assert abs(_mean(lambda q: {"verdict": "contradicts", "evidence_quote": q}) - 0.6) < 1e-9


@pytest.mark.xfail(strict=True, reason="d-3df722: an irrelevant verbatim quote passes the guard")
def test_a_constant_verdict_with_an_irrelevant_quote_beats_no_honest_baseline():
    silent = _mean(lambda q: {"verdict": "silent"})
    dump = _mean(lambda q: {"verdict": "contradicts", "evidence_quote": q})
    assert dump <= silent
