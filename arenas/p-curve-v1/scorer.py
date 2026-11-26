"""Scorer for p-curve-v1.

Single verdict per task: the player emits one `evidential_value` boolean plus a
`confidence` (and optionally `right_skew_p` / `flatness_p`).

primary = correct   (1.0 if evidential_value matches the computed gold, else 0.0)

Calibration is NOT part of `primary` (owner decision 2026-11-08, after the 2026-11-08
scoring-validity consult: both seats found that folding stated confidence into the
headline let confidence, not correctness, order players who were all right). The
player's `confidence` is reported apart as a Brier score, (confidence - correct)^2,
lower is better, read as the probability that the player's own verdict is correct.
A missing or non-numeric confidence leaves the Brier score empty; it never changes
`primary`.

A verdict that is not a boolean (missing, null, a number) earns no credit: before v2 a
missing `evidential_value` was read as false and scored 1.0 on every null set. The
strings "true" / "false" are accepted as the booleans they spell.

Findings categories (must match arena.yaml#error_categories):
  - evidential_missed      (major)  gold evidential, player said no-evidential (false negative)
  - evidential_false_alarm (major)  gold no-evidential, player claimed evidential (false positive)
"""
from __future__ import annotations


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "p-curve-ACC85-CAL15-v1": 0.85 * correct + 0.15 * (1 - |confidence - correct|).
#: v2: primary = correct alone; Brier reported apart; a non-boolean verdict scores 0.
FORMULA_ID = "p-curve-ACC-v2"

# Tolerance for the optional right_skew_p agreement diagnostic.
RIGHT_SKEW_P_TOL = 0.05


def _as_bool(v):
    """A JSON boolean, or the string spelling of one; anything else is None."""
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


def score(player_output: dict, ground_truth: dict) -> dict:
    gold = bool(ground_truth.get("evidential_value"))
    predicted = _as_bool(player_output.get("evidential_value"))
    conf = _confidence(player_output.get("confidence"))

    correct = 1.0 if predicted is not None and predicted == gold else 0.0
    primary = correct
    brier = (conf - correct) ** 2 if conf is not None else None

    findings: list[dict] = []
    if predicted is None:
        findings.append({
            "category": "evidential_missed" if gold else "evidential_false_alarm",
            "anchor": {"task": "verdict"},
            "correct_value": f"evidential_value={'true' if gold else 'false'}",
            "evidence": "no boolean verdict",
        })
    elif gold and not predicted:
        findings.append({
            "category": "evidential_missed",
            "anchor": {"task": "verdict"},
            "correct_value": "evidential_value=true",
            "evidence": "predicted evidential_value=false",
        })
    elif predicted and not gold:
        findings.append({
            "category": "evidential_false_alarm",
            "anchor": {"task": "verdict"},
            "correct_value": "evidential_value=false",
            "evidence": "predicted evidential_value=true",
        })

    breakdown = {
        "correct": correct,
        "brier": brier,
        "predicted": predicted,
        "gold": gold,
        "confidence": conf,
        "primary": primary,
    }

    # If the player reported its own right-skew p-value, record the absolute agreement
    # with the gold (computed) right_skew_p and whether it lands within tolerance
    # (diagnostic only -- does not affect primary; the prompt marks it optional).
    gold_p = ground_truth.get("right_skew_p")
    pred_p = player_output.get("right_skew_p")
    if isinstance(gold_p, (int, float)) and isinstance(pred_p, (int, float)) and not isinstance(pred_p, bool):
        abs_err = abs(float(pred_p) - float(gold_p))
        breakdown["right_skew_p_abs_err"] = abs_err
        breakdown["right_skew_p_agree"] = abs_err <= RIGHT_SKEW_P_TOL

    return {
        "primary": primary,
        "breakdown": breakdown,
        "findings": findings,
    }
