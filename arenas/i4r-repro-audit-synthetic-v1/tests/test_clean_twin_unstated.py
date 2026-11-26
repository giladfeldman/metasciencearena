"""Board S clean twin: an all-null player is not measured, never passed (d-ffcea7).

MECHANISM: the clean twin scored 1.0 unless a finding had changes_conclusion true, and counted
null as false, so a player whose findings never state the flag (the pipeline adapters,
metacheck: 13 findings, 13 unstated, scored 1.0 on the published board) could never fail it.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ARENA = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("i4rs_scorer_unstated", ARENA / "scorer.py")
scorer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scorer
spec.loader.exec_module(scorer)

CLEAN = {"twin": "clean", "planted": []}


def _f(cc):
    return {"where": "Table 1", "claim": "x", "evidence": "y", "changes_conclusion": cc}


def test_all_unstated_findings_are_not_measured():
    r = scorer.score({"findings": [_f(None)] * 13}, CLEAN)
    assert r["primary"] is None
    assert r["breakdown"]["not_measured"]


def test_unstated_beside_stated_false_is_not_measured():
    assert scorer.score({"findings": [_f(False), _f(None)]}, CLEAN)["primary"] is None


def test_a_stated_true_still_fails_and_stated_false_still_passes():
    assert scorer.score({"findings": [_f(True), _f(None)]}, CLEAN)["primary"] == 0.0
    assert scorer.score({"findings": [_f(False), _f(False)]}, CLEAN)["primary"] == 1.0


def test_no_finding_is_a_true_negative():
    assert scorer.score({"findings": []}, CLEAN)["primary"] == 1.0


def test_formula_id_names_the_rule():
    # Moved past the id that scored unstated clean findings as 1; no exact pin (K15, d-b9062d).
    assert scorer.FORMULA_ID and scorer.FORMULA_ID != "i4rs-board-s-v3-max-matching"
