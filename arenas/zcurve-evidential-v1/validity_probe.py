"""Scoring-validity probe (framework/validity.py). Written 2026-11-08.

No `literal`: the prompt gives an intuition ("means around 3-5", "a spike near the
cutoff"), not a checkable rule, so there is nothing to apply mechanically.

`reference` is an independent method, not the prompt: p-curve's full right-skew test
(scipy) on the z-scores. The key must agree with it on every task, on the revealed seed
and on other public seeds (framework/tests/test_scoring_validity.py).
"""
import numpy as np
from scipy import stats


def reference(env):
    z = np.abs(np.array(env["input"]["z_scores"], dtype=float))
    p = 2 * stats.norm.sf(z)
    p = p[p < 0.05]
    right_skew_p = stats.norm.cdf(stats.norm.ppf(p / 0.05).sum() / np.sqrt(len(p)))
    return {"has_evidential_value": bool(right_skew_p < 0.05), "confidence": 1.0}


def oracle(env, gold):
    return {"has_evidential_value": bool(gold["has_evidential_value"]), "confidence": 1.0}


def _edr_null(a, e, g):
    a["expected_discovery_rate"] = None
    return a


def _hedged(a, e, g):
    a["confidence"] = 0.6
    return a


def _flip(a, e, g):
    a["has_evidential_value"] = not a["has_evidential_value"]
    return a


def _no_verdict(a, e, g):
    a.pop("has_evidential_value")
    return a


# Not EQUIVALENT: a missing confidence or a quoted boolean breaks the output schema the prompt
# states (confidence REQUIRED, JSON booleans), so the site scores it 0 before the scorer runs.
EQUIVALENT = {"edr_null": _edr_null, "hedged_confidence": _hedged}
CORRUPTIONS = {"flip_verdict": _flip}
WRONG = {"flip_verdict": _flip, "no_verdict": _no_verdict}
KNOWN_DEFECTS = {"identifier_shortcut": "d-3e9174", "cue:mean_z_above_2_8": "d-3e9174"}   # Phase 2 redesign


def units(output):
    v = output.get("has_evidential_value")
    return {"verdict": v} if isinstance(v, bool) else {}


def gold_units(gold):
    return {"verdict": bool(gold["has_evidential_value"])}


TRIVIAL = {"always_evidential": lambda e: {"has_evidential_value": True, "confidence": 0.5},
           "never_evidential": lambda e: {"has_evidential_value": False, "confidence": 0.5}}
UNGRADED = {"confidence": "confidence reported only as the Brier column (owner decision 2026-11-08)", "expected_discovery_rate": "d-cb5d9d"}


def _mean_z_cue(env):
    """Evidential iff the mean |z| exceeds 2.8 (no model fitted)."""
    z = np.abs(np.array(env["input"]["z_scores"], dtype=float))
    return {"has_evidential_value": bool(z.mean() > 2.8), "confidence": 0.9}


CUES = {"mean_z_above_2_8": _mean_z_cue}
