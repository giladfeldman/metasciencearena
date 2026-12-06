"""K1 class gate (d-2c78b8 trivial-strategy part, d-c011d5): no arena rewards a trivial answer.

Two layers:
  * the evaluator's own contract, on fixtures: a declared arena with an ABSENT result fails, a
    load error fails, an unlisted over-floor strategy fails, an allowlisted or known one passes
    only with a reason, a known failure that now passes fails, stale entries fail;
  * the real gate: every arena's scorer on its current task set's revealed split, judged against
    framework/contract/trivial_answer_floor.yaml. Slow (it generates every arena's public tasks);
    `scripts/trivial_answer_probe.py` runs the same thing from the command line.
"""
from __future__ import annotations

import pytest

from framework.publish import IN_PUBLIC_MIRROR

from framework import validity_floor as vf
from pathlib import Path

OK = {"valid": True, "mean": 0.1, "max": 0.2, "n_full": 0}
HIGH = {"valid": True, "mean": 0.9, "max": 1.0, "n_full": 9}


def _res(**strats):
    return {"task_set": "v1", "n_tasks": 10, "strategies": strats}


def test_a_declared_arena_with_no_result_fails():
    failures, _ = vf.evaluate(["a", "b"], {"a": _res(empty=OK)}, {"default_floor": 0.5})
    assert any(f.startswith("b:") and "no probe result" in f for f in failures)


def test_a_load_error_fails_never_skips():
    failures, _ = vf.evaluate(["a"], {"a": {"load_error": "ImportError: x"}}, {})
    assert failures and "could not load" in failures[0]


def test_nothing_schema_valid_means_nothing_probed_and_fails():
    failures, _ = vf.evaluate(["a"], {"a": _res(empty={**OK, "valid": False})}, {})
    assert any("nothing was probed" in f for f in failures)


def test_an_unlisted_over_floor_strategy_fails():
    failures, _ = vf.evaluate(["a"], {"a": _res(empty=HIGH)}, {"default_floor": 0.5})
    assert any("trivial strategy empty" in f for f in failures)


def test_an_allowlisted_strategy_passes_only_with_a_reason():
    cfg = {"arenas": {"a": {"allow": {"empty": "true negatives: 6 of 10 tasks have nothing to flag"}}}}
    assert vf.evaluate(["a"], {"a": _res(empty=HIGH)}, cfg)[0] == []
    cfg = {"arenas": {"a": {"allow": {"empty": ""}}}}
    assert vf.evaluate(["a"], {"a": _res(empty=HIGH)}, cfg)[0]


def test_a_known_failure_that_now_passes_must_be_removed():
    cfg = {"arenas": {"a": {"known_failing": {"empty": "d-123456"}}}}
    assert vf.evaluate(["a"], {"a": _res(empty=HIGH)}, cfg)[0] == []
    failures, _ = vf.evaluate(["a"], {"a": _res(empty=OK)}, cfg)
    assert any("remove the entry" in f for f in failures)


def test_a_known_failure_must_name_its_debt_id_or_new():
    bare = {"arenas": {"a": {"known_failing": {"empty": "scorer rewards abstention"}}}}
    assert any("debt id" in f for f in vf.evaluate(["a"], {"a": _res(empty=HIGH)}, bare)[0])
    for tag in ("d-abc123: scorer.py:12", "NEW: scorer.py:12"):
        cfg = {"arenas": {"a": {"known_failing": {"empty": tag}}}}
        assert vf.evaluate(["a"], {"a": _res(empty=HIGH)}, cfg)[0] == []


def test_stale_entries_fail():
    cfg = {"arenas": {"gone": {"allow": {"x": "r"}}, "a": {"known_failing": {"nope": "d-1"}}}}
    failures, _ = vf.evaluate(["a"], {"a": _res(empty=OK)}, cfg)
    assert any(f.startswith("gone:") for f in failures)
    assert any("'nope'" in f for f in failures)


def test_a_per_arena_floor_needs_a_reason():
    cfg = {"arenas": {"a": {"floor": 0.95}}}
    assert any("floor_reason" in f for f in vf.evaluate(["a"], {"a": _res(empty=HIGH)}, cfg)[0])


def test_strategies_are_synthesised_from_the_schema():
    schema = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
        "type": "object", "required": ["verdict", "flag"],
        "properties": {"verdict": {"enum": ["ok", "bad"]}, "flag": {"type": "boolean"}}}}}}
    s = vf.strategies(schema)
    assert s["abstain-empty-lists"] == {"items": []}
    assert s["always-ok"] == {"items": [{"verdict": "ok", "flag": False}]}
    assert s["always-bad"]["items"][0]["verdict"] == "bad"
    assert s["always-bool-true"]["items"][0]["flag"] is True
    assert s["null"] is None and s["empty-object"] == {}


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (Path(__file__).resolve().parents[2] / "arenas" / "replication-target-lookup-v1").is_dir(),
                    reason="the private arenas (the floor runs over every arena) is not in the public mirror -- NOT verified here")
def test_every_arena_keeps_trivial_answers_below_its_floor():
    import importlib  # by name: the private helper is not in the public mirror (no static import)
    try:
        absent = importlib.import_module("framework.tests." + "_corpora").held_out_absent_by_design()
    except ModuleNotFoundError:
        absent = False
    if absent:
        pytest.skip("held-out corpus absent (a worktree or clean clone holds none; run in the main checkout) -- NOT verified here (d-99c552)")
    arenas = vf.all_arenas()
    # The floor reads each arena's output schema and the floor contract, which the mirror withholds for private arenas:
    # declare them so the mirror read guard (d-58aa5a) accepts the read and a mirror without them skips by name (d-5f6501).
    from framework.tests._withheld import withheld
    root = Path(__file__).resolve().parents[2]
    withheld(root / "framework" / "contract" / "trivial_answer_floor.yaml")
    for a in arenas:
        schema = root / "arenas" / a / "schemas" / "output.schema.json"
        if schema.exists():
            withheld(schema)
    assert len(arenas) >= 30, "the arena list itself came back short"
    absent_ok = absent  # read once above, by name (no static import of the private helper)
    results, unverified = {}, []
    for a in arenas:
        try:
            results[a] = vf.probe_arena(a)
        except Exception as exc:  # noqa: BLE001 -- evaluate() turns it into a FAIL
            if absent_ok and type(exc).__name__ == "HeldOutCorpusMissing":
                unverified.append(a)   # a worktree holds no held-out corpus at all: not checkable here
                continue
            results[a] = {"load_error": f"{type(exc).__name__}: {exc}"}
    checked = [a for a in arenas if a not in unverified]
    failures, _ = vf.evaluate(checked, results, vf.load_config())
    assert not failures, "\n".join(failures)
    if unverified:
        pytest.skip(f"{len(checked)} arenas kept trivial answers below their floor; NOT verified here "
                    f"(no held-out corpus in this checkout, run from the main checkout): {', '.join(unverified)}")


def test_an_arena_with_no_public_tasks_must_be_declared():
    res = {"a": {"task_set": "v1", "no_public_tasks": "every task is held-out"}}
    assert vf.evaluate(["a"], res, {})[0]
    assert vf.evaluate(["a"], res, {"arenas": {"a": {"no_public_tasks": "real papers only; d-xxxxxx"}}})[0] == []
    stale = {"arenas": {"a": {"no_public_tasks": "r"}}}
    assert any("stale" in f for f in vf.evaluate(["a"], {"a": _res(empty=OK)}, stale)[0])


def test_a_scorer_that_measures_nothing_fails_not_a_low_score():
    # debt-100 consult r2 (sol 12) + r3 (fable 6, sol 3, sonnet 5): mean 0 from a scorer that
    # raised, errored or returned no number on every task measured nothing.
    dead = {**OK, "mean": 0.0, "max": 0.0, "raised": 0, "unmeasured": 10}
    failures, _ = vf.evaluate(["a"], {"a": _res(empty=dead)}, {"default_floor": 0.5})
    assert any("measured none of the 10" in f for f in failures)
    # declared in known_failing: a note, and NOT "now scores < floor: remove the entry"
    cfg = {"default_floor": 0.5, "arenas": {"a": {"known_failing": {"empty": "d-abcdef: scorer errors"}}}}
    failures, notes = vf.evaluate(["a"], {"a": _res(empty=dead)}, cfg)
    assert failures == [] and any("measured none of 10 tasks KNOWN" in n for n in notes)
    # older probe results without the field fall back to `raised`
    crashed = {**OK, "mean": 0.0, "max": 0.0, "raised": 10}
    assert any("measured none" in f for f in vf.evaluate(["a"], {"a": _res(empty=crashed)}, {"default_floor": 0.5})[0])
    some = {**OK, "unmeasured": 3}
    failures, notes = vf.evaluate(["a"], {"a": _res(empty=some)}, {"default_floor": 0.5})
    assert failures == [] and any("did not measure 3/10" in n for n in notes)
