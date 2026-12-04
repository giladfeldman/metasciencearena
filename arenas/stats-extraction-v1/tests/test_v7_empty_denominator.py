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
    # d-da6752: on a task whose key has checkable items, verifying none of them is 0.0
    # (evaluated); every revealed v7 task has checkable gold.
    assert all(b["verification_score"] == 0.0 for b in rows)
    assert all(b["verification_evaluated"] is True for b in rows)
    assert all(b["verification_coverage"] == 0.0 for b in rows)


def test_one_character_answer_still_scores_primary_zero():
    assert all(_score(e, g, _one_char_unverifiable(e))["primary"] == 0.0 for e, g in _tasks())


def test_empty_answer_has_no_calibration_value():
    rows = [_score(e, g, {"extractions": [], "player_strategy_notes": ""})["breakdown"] for e, g in _tasks()]
    assert all(b["calibration"] is None for b in rows), "calibration over no predictions must be None, not 1.0"
    assert all(b["verification_score"] == 0.0 and b["verification_coverage"] == 0.0 for b in rows)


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


def test_d_da6752_matching_only_uncheckable_items_does_not_keep_the_verification_head_out():
    """d-da6752 (2026-12-02): `verification_score is None` dropped the head out of the product
    whenever the ANSWER verified nothing, so an answer matching only items the key cannot check
    kept precision x recall untouched while a player that judged the checkable items was
    charged for its verdicts on the same task. Neutral is a property of the TASK (no checkable
    gold), never of the answer."""
    hit = 0
    for env, gt in _tasks():
        full = _oracle(env, gt)
        keep = [x for x, it in zip(full["extractions"], gt["items"]) if not sc._gold_verdict(it)[0]]
        if not keep or not any(sc._gold_verdict(it)[0] for it in gt["items"]):
            continue
        hit += 1
        out = _score(env, gt, {"extractions": keep, "player_strategy_notes": ""})
        b = out["breakdown"]
        assert b["verification_score"] == 0.0, env["task_id"]
        assert out["primary"] == 0.0, env["task_id"]
    assert hit, "no revealed v7 task has both checkable and uncheckable gold: the probe tested nothing"


def test_d_da6752_control_a_key_with_nothing_checkable_stays_not_evaluated():
    """The neutral case is kept where it belongs: a key with no checkable item (built here by
    keeping only a task's uncheckable gold, since every revealed v7 task has checkable gold)."""
    seen = 0
    for env, gt in _tasks():
        g = copy.deepcopy(gt)
        g["items"] = [it for it in g["items"] if not sc._gold_verdict(it)[0]]
        if not g["items"]:
            continue
        seen += 1
        b = _score(env, g, _oracle(env, g))["breakdown"]
        assert b["verification_score"] is None and b["verification_evaluated"] is False, env["task_id"]
    assert seen, "no task has uncheckable gold: the control tested nothing"


def test_d_da6752_an_answer_whose_only_checkable_matches_were_forgiven_accusations_is_not_zeroed():
    """Consult 2026-12-02 (Sonnet, C3-b): the `abstain` cell (an accusation against an incoherent
    item) is a CORRECT finer reading that leaves the denominator; zeroing the head for it would
    charge the player for being right."""
    env, gt = next((e, g) for e, g in _tasks() if any(sc._gold_verdict(it)[0] for it in g["items"]))
    g = copy.deepcopy(gt)
    item = next(it for it in g["items"] if sc._gold_verdict(it)[0])
    item.update({"checkable": True, "expected_verdict": "ok", "coherent": False})
    g["items"] = [item]
    out = _oracle(env, g, verdict="inconsistent")
    res = _score(env, g, out)
    assert res["breakdown"]["verification_abstentions"] == 1
    assert res["breakdown"]["verification_score"] is None
    assert res["primary"] > 0.0
