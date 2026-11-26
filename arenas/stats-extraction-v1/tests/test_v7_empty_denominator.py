"""Task set v7: a ratio with nothing in its denominator is NOT EVALUATED, never perfect (d-660f28).

MECHANISM: a component ratio whose denominator is empty was reported as 1.0, so a player
that measured nothing looked perfect on it. Reproduced 2026-11-12: one extraction per task
quoting a single character, verdict "unverifiable", matches no gold item, so `v_total` is 0
and `verification_score` read 1.0 on all 36 revealed v7 tasks (primary 0.0) - which cleared
the proposed `beats_constant_verdict` bar (the constant scores 0.8114).

Members in this scorer, one test each: conditional verification (`v_hits / v_total`),
calibration (`1 - ECE` over no predictions), and the new coverage measure (gold-checkable
items in the denominator, so declining or skipping the hard items cannot look like
verification). The composite is unchanged: when the head is not evaluated it drops out
of the product, as it always did, but the record now says so.
"""
from __future__ import annotations

import copy
import importlib.util
import statistics
import sys
from pathlib import Path

ARENA_DIR = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = _load("_stats_extraction_v1_generator_v7ed", ARENA_DIR / "generator.py")
sc = _load("_stats_extraction_v1_scorer_v7ed", ARENA_DIR / "scorer.py")
_CACHE: list = []


def _tasks():
    if not _CACHE:
        gen._GROUND_TRUTH_CACHE.clear()
        envs = list(gen.generate("v7", 0, "revealed"))
        _CACHE.extend((e, copy.deepcopy(gen.ground_truth(e["task_id"]))) for e in envs)
    return _CACHE


def _oracle(env, gt, verdict=None):
    text = env["input"]["text"]
    out = []
    for it in gt["items"]:
        s = it["span"]
        out.append({"span": {"text": text[s["char_start"]:s["char_end"]], "char_start": s["char_start"],
                             "char_end": s["char_end"]},
                    "kind": it["kind"], "fields": {k: v for k, v in it["fields"].items() if v is not None},
                    "confidence": 1.0, "verdict": verdict or it["expected_verdict"]})
    return {"extractions": out, "player_strategy_notes": ""}


def _one_char_unverifiable(env):
    text = env["input"]["text"].lstrip()
    return {"extractions": [{"span": {"text": text[0], "char_start": 0, "char_end": 1}, "kind": "nhst_stat",
                             "fields": {}, "confidence": 1.0, "verdict": "unverifiable"}],
            "player_strategy_notes": ""}


def _score(env, gt, out):
    return sc.score(copy.deepcopy(out), copy.deepcopy(gt), envelope=env)


def test_there_are_36_revealed_v7_tasks():
    assert len(_tasks()) == 36


def test_one_character_unverifiable_answer_is_not_evaluated_on_verification():
    rows = [_score(e, g, _one_char_unverifiable(e))["breakdown"] for e, g in _tasks()]
    perfect = [b for b in rows if b["verification_score"] == 1.0]
    assert not perfect, f"{len(perfect)}/36 tasks report verification 1.0 for an answer that verified nothing"
    assert all(b["verification_score"] is None for b in rows)
    assert all(b["verification_evaluated"] is False for b in rows)
    assert all(b["verification_coverage"] == 0.0 for b in rows)


def test_one_character_answer_still_scores_primary_zero():
    assert all(_score(e, g, _one_char_unverifiable(e))["primary"] == 0.0 for e, g in _tasks())


def test_empty_answer_has_no_calibration_value():
    rows = [_score(e, g, {"extractions": [], "player_strategy_notes": ""})["breakdown"] for e, g in _tasks()]
    assert all(b["calibration"] is None for b in rows), "calibration over no predictions must be None, not 1.0"
    assert all(b["verification_score"] is None and b["verification_coverage"] == 0.0 for b in rows)


def test_coverage_counts_gold_checkable_items_the_player_skipped():
    """Selective verification: answer only the first checkable item per task, correctly.
    Conditional verification is then 1.0; coverage must say how little was verified."""
    cond, cov = [], []
    for env, gt in _tasks():
        full = _oracle(env, gt)
        keep = [x for x, it in zip(full["extractions"], gt["items"]) if sc._gold_verdict(it)[0]][:1]
        if not keep:
            continue
        b = _score(env, gt, {"extractions": keep, "player_strategy_notes": ""})["breakdown"]
        cond.append(b["verification_score"])
        cov.append(b["verification_coverage"])
    assert cond and all(c == 1.0 for c in cond)
    assert statistics.mean(cov) < 0.5, f"selective verification covers {statistics.mean(cov):.3f} of the checkable gold"


def test_control_the_perfect_reader_covers_every_checkable_item():
    for env, gt in _tasks():
        b = _score(env, gt, _oracle(env, gt))["breakdown"]
        if b["n_checkable_gold"]:
            assert b["verification_coverage"] == 1.0 and b["verification_score"] == 1.0, env["task_id"]
        else:
            assert b["verification_coverage"] is None, env["task_id"]


def test_the_composite_is_unchanged_by_the_relabel():
    """The head drops out of the product when it is not evaluated, exactly as before;
    only the label changes. Constant-verdict baselines stay at the recorded values."""
    got = {v: round(statistics.mean(_score(e, g, _oracle(e, g, verdict=v))["primary"] for e, g in _tasks()), 4)
           for v in ("ok", "inconsistent", "unverifiable")}
    assert got == {"ok": 0.8114, "inconsistent": 0.1621, "unverifiable": 0.0266}
