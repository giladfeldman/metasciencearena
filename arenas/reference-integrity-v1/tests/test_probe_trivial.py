"""The validity probe declares the no-effort strategies (d-b4d75d), and each stays far below a
real answer on every task set (v1 current, v2 and v3 drafts).
Measured 2026-11-28 on v3: all_clean 0.240, flag_all 0.026, coin 0.036."""
from __future__ import annotations

import pytest

from framework import validity

ARENA = "reference-integrity-v1"
WANTED = {"all_clean", "flag_all", "coin"}


def test_the_probe_declares_the_no_effort_strategies():
    probe = validity._load_probe(validity.arenas_root() / ARENA)
    assert WANTED <= set(getattr(probe, "TRIVIAL", {}) or {}), sorted(getattr(probe, "TRIVIAL", {}) or {})


@pytest.mark.parametrize("task_set", ["v1", "v2", "v3"])
def test_every_no_effort_strategy_stays_below_the_ceiling(task_set):
    fx = validity.load(ARENA, task_set)
    oracle = validity.mean(fx.run(lambda e, g: fx.probe.oracle(e, g)))
    assert oracle == pytest.approx(1.0)
    for name in sorted(WANTED):
        s = fx.run(lambda e, g, n=name: fx.probe.TRIVIAL[n](e))
        assert s and len(s) == len(fx.envs), (task_set, name)
        assert validity.mean(s) <= 0.35, (task_set, name, validity.mean(s))
