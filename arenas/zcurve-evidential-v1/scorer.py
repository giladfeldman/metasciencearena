"""Scorer for zcurve-evidential-v1 (single-verdict arena).

Compares a player's evidential-value verdict to gold:
  - primary = 1.0 if has_evidential_value matches gold, else 0.0
  - brier   = (confidence - correct)^2, reported apart, lower is better, reading
              `confidence` as the probability that the player's own verdict is
              correct. A missing or non-numeric confidence leaves it empty.

v2 (2026-11-08 scoring-validity consult): a verdict that is not a boolean (missing,
null, a number) earns no credit -- v1 read a missing verdict as false and so scored it
1.0 on every non-evidential set. The strings "true" / "false" count as the booleans
they spell. The v1 `calibration` column (1 - |confidence - correct|, not a proper
scoring rule) is replaced by the Brier score; it never entered `primary`.

A wrong verdict emits exactly one finding whose category matches
arena.yaml#error_categories:
  - misclassified_evidential     (major)  said NON-evidential but gold is evidential
                                          (a real-effect set dismissed as p-hacked)
  - misclassified_non_evidential (major)  said evidential but gold is NON-evidential
                                          (a selection-over-nulls set credited with
                                          evidential value)
"""
from __future__ import annotations


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: primary = ACCURACY ALONE -- 1.0 or 0.0 on the has_evidential_value boolean.
#: v1 "zcurve-evidential-ACC-v1" read a missing verdict as false; v2 gives a
#: non-boolean verdict no credit.
FORMULA_ID = "zcurve-evidential-ACC-v2"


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
    gold_value = bool(ground_truth.get("has_evidential_value", False))
    pred_value = _as_bool(player_output.get("has_evidential_value"))
    conf = _confidence(player_output.get("confidence"))

    correct = pred_value is not None and pred_value == gold_value
    primary = 1.0 if correct else 0.0
    brier = (conf - primary) ** 2 if conf is not None else None

    findings: list[dict] = []
    if not correct:
        if gold_value:
            # Gold is evidential; the player said non-evidential (or gave no verdict).
            category = "misclassified_evidential"
        else:
            # Gold is non-evidential; the player said evidential (or gave no verdict).
            category = "misclassified_non_evidential"
        findings.append({
            "category": category,
            "anchor": {"field": "has_evidential_value"},
            "evidence": str(pred_value) if pred_value is not None else "no boolean verdict",
            "correct_value": gold_value,
        })

    return {
        "primary": primary,
        "breakdown": {
            "correct": 1 if correct else 0,
            "predicted": pred_value,
            "gold": gold_value,
            "confidence": conf,
            "brier": brier,
        },
        "findings": findings,
    }
