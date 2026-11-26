"""A validity check that measured nothing must not read as a pass (final readiness consult
2026-11-09).

Sol 6.1: a cue answering no task gave ``cue_mean`` 0.0, under every cue ceiling. Opus 5.5:
GRIM's identifier-copying check matched 0 of 208 tasks and passed with mean 0.0, a check
that never ran its attack.
"""
from __future__ import annotations

import pytest

from framework import validity

ARENA = "grim-consistency-v1"


def test_a_cue_that_answers_no_task_raises(monkeypatch):
    real = validity._load_probe

    def with_dead_cue(arena_dir):
        mod = real(arena_dir)
        mod.CUES = dict(getattr(mod, "CUES", {}), dead=lambda env: None)
        return mod
    monkeypatch.setattr(validity, "_load_probe", with_dead_cue)
    with pytest.raises(ValueError, match="answered no task"):
        validity.cue_mean(ARENA, "dead", seeds=(0,))


def test_an_identifier_shortcut_that_matched_nothing_says_so():
    r = validity.identifier_shortcut(ARENA, train=range(1, 3), test=range(3, 5))
    assert r["matched"] == 0 and r["exercised"] is False


def test_the_self_containment_proof_requires_the_oracle_to_score_full_marks(monkeypatch, tmp_path):
    """Sonnet 5.5 (2026-11-09): the proof accepted any reply above 0, so an oracle the bundle
    scored 0.5 (a scorer broken outside our repository in the same way inside it) passed."""
    import json

    from framework import export_kaggle

    real = export_kaggle._proof_answers

    def one_wrong(arena_id, task_set, answers):
        good = real(arena_id, task_set, answers)
        tid = sorted(good)[0]
        a = json.loads(good[tid])
        a["records"][0]["flagged"] = not a["records"][0]["flagged"]
        a["records"][0]["issue_kind"] = "grim_inconsistent" if a["records"][0]["flagged"] else None
        good[tid] = json.dumps(a)
        return good
    monkeypatch.setattr(export_kaggle, "_proof_answers", one_wrong)
    with pytest.raises(export_kaggle.ExportRefused, match="oracle"):
        export_kaggle.export_arena(ARENA, export_kaggle.current_task_set(ARENA), tmp_path)
