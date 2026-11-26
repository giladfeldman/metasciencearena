"""WRONG probe: keyword dumps are credited (d-455f91, quote-locating class of d-b37565).

MECHANISM: a planted error is matched by keyword rules over a finding's text, and an unmatched
finding costs nothing, so N copies of one finding that lists every rule's cue words match all N
plants. Measured 2026-11-16: 1 dump finding 0.125, 8 copies 1.0 (perfect recall).

Stored real findings matching several rules (2026-11-16, all 21 v1 run files): 345 match one,
39 two, 4 three, 6 four, 1 five; so a "matches 3+ rules = dump" cut would also strip 11 real
findings. The fix (a precision term, a per-finding single-kind rule, or a located-evidence rule)
changes the pilot's Board S formula and its approved bar: an owner decision, kept open here as a
strict xfail so the day it is fixed this test turns the fix into a pass.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("i4rs_scorer_dump", ARENA / "scorer.py")
scorer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scorer
spec.loader.exec_module(scorer)

DUMP = ("bonferroni correction babble; Table 1 SD white span; accuracy missing; noise_wm_final file not "
        "found; abstract n = 36 but 34 completed inconsistent; effort 8 outside scale 1-7; date_of_birth "
        "identifier; accuracy F statistic inconsistent")
PLANTED = [{"id": f"g{i}", "kind": k} for i, k in enumerate(scorer.MATCH)]


def _dump(n):
    return {"findings": [{"where": "x", "claim": DUMP, "evidence": "", "changes_conclusion": False}] * n}


def test_one_dump_finding_earns_one_plant_only():
    assert scorer.score(_dump(1), {"twin": "error", "planted": PLANTED})["primary"] == pytest.approx(1 / 8)


@pytest.mark.xfail(strict=True, reason="d-455f91 open (owner): copies of a keyword dump reach recall 1.0")
def test_copies_of_a_keyword_dump_do_not_reach_full_recall():
    assert scorer.score(_dump(len(PLANTED)), {"twin": "error", "planted": PLANTED})["primary"] < 0.5
