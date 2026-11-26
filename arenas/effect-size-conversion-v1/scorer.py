"""Scorer for effect-size-conversion-v1.

The player emits one converted value per task plus a `confidence`. The scorer compares
the converted value to the computed gold with a metric-scaled tolerance.

primary = 1.0 if abs(converted - gold) <= tol, else 0.0

Tolerance is scaled to the TARGET metric so a fixed absolute tol is fair across metrics
whose natural scales differ wildly (eta2 in [0,1] vs OR which can be many units): we use
the larger of a relative fraction (1%) of |gold| and an absolute floor (0.005, capped
at |gold|/3 since v3). An answer rounded to two decimals is inside it whenever
|gold| >= 0.015. A deterministic tool that reproduces the
canonical formula is always within tol => scores 1.0 (the cross-validation oracle).

v2 (2026-11-08 scoring-validity consult), two changes from v1
"effect-size-conversion-TOL85-CAL15-v1" (0.85 * agreement + 0.15 * calibration, where
agreement decayed linearly to 0 across ten tolerance widths beyond the band):
  * no partial credit outside the tolerance. The decay band gave half or double the
    right answer, or the unconverted input, 0.5-0.74 on small-magnitude targets, so a
    wrong conversion outscored the 0.1 ceiling a wrong answer may earn;
  * calibration is out of `primary`. `confidence` is reported apart as a Brier score,
    (confidence - correct)^2, lower is better; missing or non-numeric leaves it empty.
  * the absolute floor is 0.005, not 0.01: with gold below 0.02 (d -> f on tiny d) the
    0.01 floor let HALF the right answer score 1.0 (6 of 572 tasks over 26 public
    seeds; found by the multi-seed check). 0.005 still accepts any 2-decimal rounding,
    and no task in those seeds has a gold below 0.0107, so half or double never passes.
A numeric string ("0.37") counts as the number it spells.

v3 (tier-3 consult 2026-11-08, Sonnet 5.5 and Sol 6.1), two changes from v2:
  * d <-> r with group sizes also accepts Borenstein et al.'s (2009) factor
    a = (n1+n2)^2/(n1 n2) beside the key's (n1+n2-2)(1/n1+1/n2). Both are published
    conversions and the prompt names neither; answers using Borenstein's failed 25 of
    50 such tasks over public seeds 1-25 (d-f66e26). `breakdown.formula_matched` says
    which one the answer agrees with.
  * the absolute floor is capped at a third of |gold|: tol = max(0.01|gold|,
    min(0.005, |gold|/3)). Under v2 a gold of 0.01 accepted half the answer (Sol 6.1:
    public seed 792, esconv-t6-2; d-5bcec4). Half or double now always fails; a
    two-decimal rounding still passes wherever |gold| >= 0.015.

Findings categories (must match arena.yaml#error_categories):
  - conversion_error  (major)  the converted value is outside tolerance of the gold.
"""
from __future__ import annotations

import math


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: primary = 1 inside the metric-scaled tolerance max(0.01*|gold|, min(0.005, |gold|/3))
#: of the key, or (d <-> r with group sizes) of Borenstein's form, else 0.
FORMULA_ID = "effect-size-conversion-TOL-v3"

# Absolute tolerance floor and relative fraction. The effective tolerance is
# max(ABS_TOL, REL_TOL * |gold|): an absolute floor protects tiny-magnitude targets
# (e.g. eta2 ~ 0.01), while the relative band keeps large targets (e.g. OR ~ 10) fair.
ABS_TOL = 0.005
REL_TOL = 0.01


#: The absolute floor never exceeds this fraction of |gold|, so half or double fails.
FLOOR_FRACTION_CAP = 1.0 / 3.0


def _tolerance(gold: float) -> float:
    return max(REL_TOL * abs(gold), min(ABS_TOL, FLOOR_FRACTION_CAP * abs(gold)))


def _borenstein(ground_truth: dict):
    """Borenstein et al.'s d <-> r with group sizes, a = (n1+n2)^2/(n1 n2); None if n/a."""
    frm, to, ctx = ground_truth.get("from"), ground_truth.get("to"), ground_truth.get("context")
    if {frm, to} != {"d", "r"} or not isinstance(ctx, dict) or "n1" not in ctx or "n2" not in ctx:
        return None
    try:
        n1, n2, v = float(ctx["n1"]), float(ctx["n2"]), float(ground_truth.get("value"))
        a = (n1 + n2) ** 2 / (n1 * n2)
        if frm == "d":
            return v / math.sqrt(v * v + a)
        return math.sqrt(a) * v / math.sqrt(1.0 - v * v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _number(v):
    """A finite JSON number, or a string spelling one; anything else is None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, str):
        try:
            v = float(v.strip())
        except ValueError:
            return None
    if not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


def score(player_output: dict, ground_truth: dict) -> dict:
    gold = ground_truth.get("converted")
    try:
        gold = float(gold)
    except (TypeError, ValueError):
        gold = 0.0

    predicted = _number(player_output.get("converted"))
    has_pred = predicted is not None
    conf = _confidence(player_output.get("confidence"))

    tol = _tolerance(gold)
    abs_error = abs(predicted - gold) if has_pred else float("inf")
    within_tol = abs_error <= tol + 1e-9  # float noise: |0.28 - 0.275| = 0.0050000000000000044
    formula_matched = "key" if within_tol else None
    alt = _borenstein(ground_truth)
    if has_pred and not within_tol and alt is not None and math.isfinite(alt):
        if abs(predicted - alt) <= _tolerance(alt) + 1e-9:
            within_tol, formula_matched = True, "borenstein"
    primary = 1.0 if within_tol else 0.0
    brier = (conf - primary) ** 2 if conf is not None else None

    findings: list[dict] = []
    if not within_tol:
        findings.append({
            "category": "conversion_error",
            "anchor": {
                "from": ground_truth.get("from"),
                "to": ground_truth.get("to"),
                "value": ground_truth.get("value"),
            },
            "correct_value": round(gold, 6),
            "evidence": (round(predicted, 6) if has_pred else "missing"),
        })

    breakdown = {
        "within_tol": within_tol,
        "formula_matched": formula_matched,
        "abs_error": (round(abs_error, 8) if has_pred else None),
        "tolerance": round(tol, 8),
        "gold": round(gold, 6),
        "predicted": (round(predicted, 6) if has_pred else None),
        "from": ground_truth.get("from"),
        "to": ground_truth.get("to"),
        "brier": brier,
        "confidence": conf,
        "primary": primary,
    }

    return {
        "primary": primary,
        "breakdown": breakdown,
        "findings": findings,
    }
