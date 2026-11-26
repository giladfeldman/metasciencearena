"""Player metrics for the v2 pass bars (framework/pass_bars.py, d-76daed, 2026-11-12).

(record, env, gold) -> (k, n) or None. An errored attempt earns no success and stays in
the denominator: an empty answer from a crash is not a correct "no defect" verdict.
"""
from __future__ import annotations


def _errored(record: dict) -> bool:
    score = record.get("score")
    return score is None or bool((score.get("breakdown") or {}).get("error"))


def clean_task_silence(record, env, gold):
    """A clean task (no gold defect, tiers 1-2): the player raised no flag."""
    if gold is None or gold.get("flags"):
        return None
    if _errored(record):
        return 0, 1
    return int(not (record.get("output") or {}).get("flags")), 1
