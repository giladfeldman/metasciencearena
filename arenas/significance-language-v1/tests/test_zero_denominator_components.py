"""Zero-denominator components are NOT EVALUATED, never 1.0 (d-c011d5; class of d-660f28).

MECHANISM: a ratio with an empty denominator was reported as 1.0, so a player that flagged
nothing read precision 1.0 beside a primary of 0. Primary is unchanged; a clean task answered
with no flag still scores 1.0 (a correct true negative, adjudicated d-e13da3).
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


scorer = _load("_significance_language_v1_scorer_k1", "scorer.py")
generator = _load("_significance_language_v1_generator_k1", "generator.py")


def _gt_with_flags():
    for e in generator.generate("v1", seed=0):
        gt = generator.ground_truth(e["task_id"])
        if gt.get("flags"):
            return gt, e
    raise AssertionError("no task with a gold flag: the probe is vacuous")


def test_no_flag_reports_precision_not_evaluated():
    gt, env = _gt_with_flags()
    s = scorer.score({"flags": []}, gt, envelope=env)
    assert s["primary"] == 0.0
    assert s["breakdown"]["precision"] is None
    assert s["breakdown"]["recall"] == 0.0
    assert s['breakdown']['category_accuracy'] is None


def test_flag_on_a_clean_task_reports_recall_not_evaluated():
    _, env = _gt_with_flags()
    s = scorer.score({"flags": [{"category": "x", "quote": "no such text", "confidence": 0.5}]},
                     {"flags": []}, envelope=env)
    assert s["breakdown"]["recall"] is None
    assert s["breakdown"]["precision"] == 0.0
    assert s["primary"] == 0.0


def test_clean_task_left_unflagged_is_a_true_negative():
    _, env = _gt_with_flags()
    s = scorer.score({"flags": []}, {"flags": []}, envelope=env)
    assert s["primary"] == 1.0


def test_formula_id_bumped():
    # Moved past every id that scored under the old zero-denominator rule; no exact pin (K15, d-b9062d).
    assert scorer.FORMULA_ID and scorer.FORMULA_ID not in {
        "significance-language-F1xCAT-LOC-v3", "significance-language-F1xCAT-TXT-v2"}
