"""Arena bar metrics for the v2 pass bars count what the consult counted (d-76daed).

Each metric is checked on its denominator (the stratum sizes in the 2026-11-12 consult) and
on two strategies that must land at opposite ends, so a metric that reads everything as a
success (or nothing) fails here. Records are built the way the runner writes them:
`output` plus `score` from the arena's own scorer.
"""
from __future__ import annotations

import json

from framework import pass_bars as pb
from framework import validity


def _records(arena_id, fx, answer_of, error_on=()):
    out = []
    for e in fx.envs:
        g = fx.gold[e["task_id"]]
        if e["task_id"] in error_on:
            out.append({"task_id": e["task_id"], "output": {}, "score": {"primary": 0.0,
                        "breakdown": {"error": "output_schema_violation"}}})
            continue
        ans = answer_of(e, g)
        out.append({"task_id": e["task_id"], "output": ans, "score": fx.score(e, g, json.dumps(ans))})
    return out


def _metric(arena_id, fx, name, answer_of, **kw):
    recs = _records(arena_id, fx, answer_of, **kw)
    envs = {e["task_id"]: e for e in fx.envs}
    return pb.metric_value(arena_id, {"arena": name}, recs, envs, fx.gold)


def test_reference_integrity_control_and_uncited_counts():
    a = "reference-integrity-v1"
    fx = validity.load(a, task_set="v2")
    clean = lambda e, g: {"records": [{"reference_id": r["reference_id"], "flagged": False, "issue_kind": None,
                                        "confidence": 0.5} for r in e["input"]["references"]]}
    flag_all = lambda e, g: {"records": [{"reference_id": r["reference_id"], "flagged": True,
                                           "issue_kind": "miscitation", "confidence": 0.5}
                                          for r in e["input"]["references"]]}
    assert _metric(a, fx, "control_left_unflagged", clean)[:2] == (59, 59)
    assert _metric(a, fx, "control_left_unflagged", flag_all)[:2] == (0, 59)
    assert _metric(a, fx, "replication_uncited_detected", flag_all)[:2] == (3, 3)
    assert _metric(a, fx, "replication_uncited_typed", flag_all)[:2] == (0, 3), "flag-all with the wrong kind"
    assert _metric(a, fx, "replication_uncited_typed", fx.probe.oracle)[:2] == (3, 3)
    errs = {e["task_id"] for e in fx.envs}
    assert _metric(a, fx, "control_left_unflagged", clean, error_on=errs)[:2] == (0, 59), \
        "an errored attempt is not a correct 'clean' verdict"


def test_reporting_completeness_clean_task_count():
    a = "reporting-completeness-v1"
    fx = validity.load(a, task_set="v2")
    assert _metric(a, fx, "clean_task_silence", lambda e, g: {"flags": []})[:2] == (6, 6)
    errs = {e["task_id"] for e in fx.envs}
    assert _metric(a, fx, "clean_task_silence", lambda e, g: {"flags": []}, error_on=errs)[:2] == (0, 6)


def test_reference_integrity_issue_tasks_are_nineteen():
    a = "reference-integrity-v1"
    fx = validity.load(a, task_set="v2")
    k, n, v = _metric(a, fx, "issue_task_detection_f1", fx.probe.oracle)
    assert (n, v) == (19, 1.0)
    assert _metric(a, fx, "issue_task_detection_f1", lambda e, g: {"records": []})[2] == 0.0
