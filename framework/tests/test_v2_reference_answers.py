"""The reference answer scores 1.0 on every revealed v2 task (instrument bars, d-76daed).

The validity probes of reference-integrity-v1 and reporting-completeness-v1 run on each
arena's CURRENT task set (v1). Their v2 pass bars need the same check on v2, so these
tests load the probe's gold-derived answer against the v2 generator and scorer.
"""
from __future__ import annotations

import pytest

from framework import validity


@pytest.mark.parametrize("arena_id", ["reference-integrity-v1", "reporting-completeness-v1"])
def test_reference_answer_scores_one_on_every_v2_task(arena_id):
    fx = validity.load(arena_id, task_set="v2")
    assert fx.task_set == "v2" and fx.envs, "control: the v2 fixture loaded no tasks"
    scores = fx.run(fx.probe.oracle)
    low = {t: v for t, v in scores.items() if v < 1.0 - 1e-9}
    assert not low, f"{arena_id} v2: the reference answer scores below 1.0 on {low}"
