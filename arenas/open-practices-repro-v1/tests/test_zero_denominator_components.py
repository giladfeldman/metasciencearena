"""Zero-denominator components are NOT EVALUATED, never 1.0 (d-c011d5; class of d-660f28).

MECHANISM: a ratio with an empty denominator was reported as 1.0, so a player that flagged
nothing read precision 1.0 and kind_accuracy 1.0 beside a primary of 0. One test per member:
precision (no flags), recall (no gold positives), kind_accuracy (no true positive). The
primary is unchanged, and a clean task left unflagged still scores 1.0: that is a correct
true negative, not a free credit (adjudicated d-e13da3).
"""
import importlib.util
import sys
from pathlib import Path

ARENA_DIR = Path(__file__).resolve().parents[1]
GOLD_LIST, ID_KEY = "records", "target"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ARENA_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


scorer = _load("_open_practices_repro_v1_scorer_k1", "scorer.py")
generator = _load("_open_practices_repro_v1_generator_k1", "generator.py")


def _truth(g):
    return g.get("issue_kind") is not None


def _tasks():
    for env in generator.generate("v1", seed=0):
        yield env, generator.ground_truth(env["task_id"])


def _answer(gt, flag):
    return {"records": [{ID_KEY: g[ID_KEY], "flagged": bool(flag(g)),
                         "issue_kind": g.get("issue_kind") if flag(g) else None, "confidence": 0.5}
                        for g in gt[GOLD_LIST]]}


def _with_positives():
    for _, gt in _tasks():
        if any(_truth(g) for g in gt[GOLD_LIST]):
            return gt
    raise AssertionError("no task with a gold positive: the probe is vacuous")


def _clean():
    for _, gt in _tasks():
        if not any(_truth(g) for g in gt[GOLD_LIST]):
            return gt
    return None


def test_flag_nothing_reports_precision_and_kind_not_evaluated():
    gt = _with_positives()
    s = scorer.score(_answer(gt, lambda g: False), gt)
    assert s["primary"] == 0.0
    assert s["breakdown"]["precision"] is None
    assert s["breakdown"]["kind_accuracy"] is None
    assert s["breakdown"]["recall"] == 0.0


def test_flag_everything_on_a_clean_task_reports_recall_not_evaluated():
    gt = _clean()
    if gt is None:
        import pytest
        pytest.skip("this task set has no clean task")
    s = scorer.score(_answer(gt, lambda g: True), gt)
    assert s["breakdown"]["recall"] is None
    assert s["breakdown"]["precision"] == 0.0
    assert s["primary"] == 0.0


def test_a_clean_task_left_unflagged_is_a_true_negative():
    gt = _clean()
    if gt is None:
        import pytest
        pytest.skip("this task set has no clean task")
    s = scorer.score(_answer(gt, lambda g: False), gt)
    assert s["primary"] == 1.0


def test_oracle_unchanged_on_a_positive_task():
    gt = _with_positives()
    s = scorer.score(_answer(gt, _truth), gt)
    assert s["primary"] == 1.0
    assert s["breakdown"]["precision"] == 1.0 and s["breakdown"]["kind_accuracy"] == 1.0


def test_formula_id_bumped():
    # moved past the old ids (debt-100 r3): a pin on the spelling would fail on the next bump
    assert scorer.FORMULA_ID not in {"open-practices-repro-F1xKINDxCAL-v1", "open-practices-repro-F1xKIND-v2"}
