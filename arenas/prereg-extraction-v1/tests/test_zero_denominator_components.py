"""Report columns that measured nothing read 1.0 (d-c011d5, 2026-11-16).

`link_acc` was 1.0 whenever the gold or the answer had no preregistration, so the
always-"none" strategy read link_acc 1.0 on 29 of 40 tasks while its primary was 0;
`platform_acc` was 1.0 on every task without a preregistration. Neither compared
anything. Both are None (not measured) there now, and drop out of the product, so
primary is unchanged. `field_f1` = 1.0 for no fields on a task without a
preregistration stays: an empty answer there is a correct true negative.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ARENA = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ARENA / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


scorer = _load("_pe_scorer_zd", "scorer.py")
generator = _load("_pe_generator_zd", "generator.py")

NONE = {"prereg_found": False, "platform": None, "link": None,
        "fields": {"hypotheses": None, "design": None, "sample_size": None, "analysis_plan": None},
        "confidence": 0.5}


def _golds():
    return [generator.ground_truth(t["task_id"]) for t in generator.generate("v1", seed=0)]


def test_link_acc_is_not_measured_when_no_link_is_compared():
    golds = _golds()
    with_prereg = [g for g in golds if g["prereg_found"]]
    assert with_prereg
    for g in with_prereg:
        s = scorer.score(NONE, g)
        assert s["primary"] == 0.0
        assert s["breakdown"]["link_acc"] is None, g.get("task_id")


def test_platform_and_link_are_not_measured_without_a_gold_preregistration():
    golds = [g for g in _golds() if not g["prereg_found"]]
    assert golds
    for g in golds:
        b = scorer.score(NONE, g)["breakdown"]
        assert b["platform_acc"] is None and b["link_acc"] is None
        assert b["field_f1"] == 1.0  # true negative, adjudicated


def test_primary_unchanged_and_formula_moved():
    assert scorer.FORMULA_ID and scorer.FORMULA_ID not in {  # no exact pin (K15, d-b9062d)
        "prereg-extraction-DETxPLATxLINKxFIELD-v2", "prereg-extraction-DETxPLATxFIELDxCAL-v1"}
    for g in _golds():
        oracle = {"prereg_found": g["prereg_found"], "platform": g["platform"], "link": g["link"],
                  "fields": dict(g["fields"]), "confidence": 1.0}
        assert scorer.score(oracle, g)["primary"] == 1.0
        assert scorer.score(NONE, g)["primary"] == (0.0 if g["prereg_found"] else 1.0)
