"""Zero-denominator components are NOT EVALUATED, never 1.0 (d-c011d5; class of d-660f28).

Same mechanism as grim-consistency (committed da6c9cf7): flagging nothing read precision 1.0
and kind_accuracy 1.0 beside a primary of 0. Members: precision (no flags), recall (no gold
deviation), kind_accuracy (no true positive). Primary unchanged; an all-consistent answer on a
task with no deviation still scores 1.0 (a correct true negative).
"""
import importlib.util
import sys
from pathlib import Path

ARENA_DIR = Path(__file__).resolve().parents[1]


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ARENA_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


scorer = _load("_pd_scorer_k1", "scorer.py")
generator = _load("_pd_generator_k1", "generator.py")


def _gold():
    env = next(iter(generator.generate("v3", seed=0)))
    return generator.ground_truth(env["task_id"])


def _answer(gold, flag):
    return {"deviations": [{"dimension": d["dimension"], "deviation": bool(flag(d)),
                            "deviation_kind": d["deviation_kind"] if flag(d) else None,
                            "confidence": 0.5} for d in gold["dimensions"]]}


def test_flag_nothing_reports_precision_and_kind_not_evaluated():
    g = _gold()
    assert any(d["deviation"] for d in g["dimensions"])
    b = scorer.score(_answer(g, lambda d: False), g)
    assert b["primary"] == 0.0
    assert b["breakdown"]["precision"] is None
    assert b["breakdown"]["kind_accuracy"] is None
    assert b["breakdown"]["recall"] == 0.0


def test_no_gold_deviation_reports_recall_not_evaluated():
    g = {"dimensions": [{"dimension": "a", "deviation": False, "deviation_kind": None},
                        {"dimension": "b", "deviation": False, "deviation_kind": None}]}
    flagged = scorer.score(_answer(g, lambda d: True), g)
    assert flagged["breakdown"]["recall"] is None and flagged["breakdown"]["precision"] == 0.0
    assert flagged["primary"] == 0.0
    clean = scorer.score(_answer(g, lambda d: False), g)
    assert clean["primary"] == 1.0  # true negative, kept


def test_oracle_unchanged_and_formula_moved():
    g = _gold()
    s = scorer.score(_answer(g, lambda d: d["deviation"]), g)
    assert s["primary"] == 1.0 and s["breakdown"]["kind_accuracy"] == 1.0
    assert scorer.FORMULA_ID and scorer.FORMULA_ID not in {  # no exact pin (K15, d-b9062d)
        "prereg-deviation-F1xKIND-v2", "prereg-deviation-F1xKINDxCAL-v1"}
