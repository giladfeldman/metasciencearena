"""Scoring-validity probe (framework/validity.py). Written 2026-11-08.

`literal` follows the prompt's own recipe with scipy (not the generator's code): exact
two-sided p per finding, keep p < .05, pp = p/.05, Stouffer Z over qnorm(pp),
right_skew_p = pnorm(Z), evidential when right_skew_p < .05.
"""
from scipy import stats


def oracle(env, gold):
    return {"evidential_value": bool(gold["evidential_value"]), "confidence": 1.0}


def _p(f):
    v, kind = float(f["value"]), f["type"]
    if kind == "t":
        df = f.get("df2") if f.get("df2") is not None else f["df1"]
        return 2 * stats.t.sf(abs(v), df)
    if kind == "F":
        return stats.f.sf(v, 1, f["df2"])
    if kind == "z":
        return 2 * stats.norm.sf(abs(v))
    if kind == "chi2":
        return stats.chi2.sf(v, 1)
    if kind == "r":
        n = float(f["n"])
        t = v * ((n - 2) / (1 - v * v)) ** 0.5
        return 2 * stats.t.sf(abs(t), n - 2)
    raise ValueError(kind)


def literal(env):
    ps = [p for p in (_p(f) for f in env["input"]["findings"]) if p < 0.05]
    z = [stats.norm.ppf(p / 0.05) for p in ps]
    right_skew_p = stats.norm.cdf(sum(z) / len(z) ** 0.5)
    return {"evidential_value": bool(right_skew_p < 0.05), "confidence": 1.0,
            "right_skew_p": float(right_skew_p)}


def _hedged(a, e, g):
    a["confidence"] = 0.6
    return a


def _with_gold_right_skew_p(a, e, g):
    a["right_skew_p"] = g["right_skew_p"]
    return a


def _flip(a, e, g):
    a["evidential_value"] = not a["evidential_value"]
    return a


def _no_verdict(a, e, g):
    a.pop("evidential_value")
    return a


# Not EQUIVALENT: a missing confidence or a quoted boolean breaks the output schema the prompt
# states (confidence REQUIRED, JSON booleans), so the site scores it 0 before the scorer runs.
EQUIVALENT = {"hedged_confidence": _hedged, "optional_right_skew_p": _with_gold_right_skew_p}
CORRUPTIONS = {"flip_verdict": _flip}
WRONG = {"flip_verdict": _flip, "no_verdict": _no_verdict}
KNOWN_DEFECTS: dict = {}
#: Task set v1 only: every v1 set sits far from the boundary on the side its shape suggests,
#: so each cue below matches the v1 key on 94-99% of public draws. Stated in README.md and the
#: Kaggle design document. Task set v2 (tiers 7-10) keeps each at or below CUE_CEILING
#: (tests/test_v2_harder_tier.py); switching to v2 removes these entries.
DISCLOSED_LIMITS = {f"cue:{name}": "d-d7d8a2" for name in (
    "mean_significant_p_below_025", "median_significant_p_below_025", "any_p_below_001",
    "most_p_below_025", "half_p_below_01", "more_p_near_01_than_near_04")}


def units(output):
    v = output.get("evidential_value")
    return {"verdict": v} if isinstance(v, bool) else {}


def gold_units(gold):
    return {"verdict": bool(gold["evidential_value"])}


TRIVIAL = {"always_evidential": lambda e: {"evidential_value": True, "confidence": 0.5},
           "never_evidential": lambda e: {"evidential_value": False, "confidence": 0.5}}
UNGRADED = {"confidence": "confidence reported only as the Brier column (owner decision 2026-11-08)",
            "right_skew_p": "optional working the prompt invites; the verdict is scored",
            "flatness_p": "optional working; the verdict is scored"}


def _sig_ps(env):
    return [p for p in (_p(f) for f in env["input"]["findings"]) if p < 0.05]


def _cue(rule):
    """A verdict read off the significant p-values by one rule, no test computed."""
    def answer(env):
        ps = sorted(_sig_ps(env))
        return {"evidential_value": bool(ps) and bool(rule(ps)), "confidence": 0.9}
    return answer


def _median(ps):
    k = len(ps)
    return ps[k // 2] if k % 2 else (ps[k // 2 - 1] + ps[k // 2]) / 2


_mean_p_cue = _cue(lambda ps: sum(ps) / len(ps) < 0.025)

CUES = {
    "mean_significant_p_below_025": _mean_p_cue,
    "median_significant_p_below_025": _cue(lambda ps: _median(ps) < 0.025),
    "any_p_below_001": _cue(lambda ps: ps[0] < 0.001),
    "most_p_below_025": _cue(lambda ps: sum(p < 0.025 for p in ps) / len(ps) > 0.5),
    "half_p_below_01": _cue(lambda ps: sum(p < 0.01 for p in ps) >= len(ps) / 2),
    # The prompt's own description of a right-skewed curve, read literally.
    "more_p_near_01_than_near_04": _cue(lambda ps: sum(p < 0.01 for p in ps) > sum(p > 0.04 for p in ps)),
}
