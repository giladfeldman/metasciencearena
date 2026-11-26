"""Scorer for prereg-deviation-v1.

Matches player per-dimension deviation judgements to gold by dimension id and
computes:
  - detection precision/recall/F1 on deviation vs no-deviation
  - kind_accuracy  = of correctly-flagged deviations, fraction with the right kind
  - composite      = detection_f1 * kind_accuracy
  - brier          = mean (confidence - correct)^2 over the answered dimensions,
                     reported apart (lower is better), reading `confidence` as the
                     probability that the record's own verdict is correct

v2 (2026-11-11, d-76d165 / d-ef523b): calibration (1 - ECE over ~5 records, not a
proper scoring rule) left `primary`, because among players who were all right it let
stated confidence set the order; a missing confidence no longer counts as 0.

The T2 paraphrase tier is the key trap: rewording is NOT a deviation, so flagging
it shows up as deviation_false_alarm and tanks precision.
"""
from __future__ import annotations


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "prereg-deviation-F1xKINDxCAL-v1": detection_f1 * kind_accuracy * (1 - ECE_5).
#: v2: primary = detection_f1 * kind_accuracy. A PRODUCT, not a weighted sum: either
#: term at zero zeroes the score.
#: v3 (2026-11-16, d-c011d5): primary unchanged; precision (no flags), recall (no gold
#: deviation) and kind_accuracy (no true positive) are reported as None (not evaluated),
#: never 1.0. An all-consistent answer on a task without deviations keeps its 1.0 primary
#: (a correct true negative, adjudicated as in grim-consistency, d-e13da3).
FORMULA_ID = "prereg-deviation-F1xKIND-v3"


def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


def score(player_output: dict, ground_truth: dict) -> dict:
    gold = ground_truth.get("dimensions", [])
    gold_by_dim = {g["dimension"]: g for g in gold}
    preds = player_output.get("deviations", [])

    findings: list[dict] = []
    pred_by_dim: dict[str, dict] = {}
    for p in preds:
        dim = p.get("dimension")
        if dim in gold_by_dim:
            pred_by_dim[dim] = p  # last write wins on duplicates
        else:
            findings.append({"category": "unknown_dimension",
                             "anchor": {"dimension": dim}, "evidence": str(dim)})

    tp = fp = fn = 0
    kind_correct = 0
    kind_total = 0
    brier_terms: list[float] = []

    for dim, g in gold_by_dim.items():
        truth = bool(g["deviation"])
        p = pred_by_dim.get(dim)
        if p is None:
            findings.append({"category": "dimension_missed", "anchor": {"dimension": dim}})
            if truth:
                fn += 1
                findings.append({"category": "deviation_missed",
                                 "anchor": {"dimension": dim},
                                 "correct_value": g["deviation_kind"]})
            continue

        pred_dev = bool(p.get("deviation"))
        conf = _confidence(p.get("confidence"))
        if conf is not None:
            brier_terms.append((conf - (1.0 if pred_dev == truth else 0.0)) ** 2)

        if truth and pred_dev:
            tp += 1
            kind_total += 1
            if p.get("deviation_kind") == g["deviation_kind"]:
                kind_correct += 1
            else:
                findings.append({"category": "kind_mislabel",
                                 "anchor": {"dimension": dim},
                                 "evidence": str(p.get("deviation_kind")),
                                 "correct_value": g["deviation_kind"]})
        elif truth and not pred_dev:
            fn += 1
            findings.append({"category": "deviation_missed",
                             "anchor": {"dimension": dim},
                             "correct_value": g["deviation_kind"]})
        elif (not truth) and pred_dev:
            fp += 1
            findings.append({"category": "deviation_false_alarm",
                             "anchor": {"dimension": dim},
                             "evidence": str(p.get("deviation_kind"))})
        # else: true negative — correctly left unflagged.

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    detection_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    kind_accuracy = kind_correct / kind_total if kind_total > 0 else 1.0
    brier = sum(brier_terms) / len(brier_terms) if brier_terms else None
    composite = detection_f1 * kind_accuracy

    return {
        "primary": composite,
        "breakdown": {
            "detection_f1": detection_f1,
            "precision": precision if (tp + fp) > 0 else None,
            "recall": recall if (tp + fn) > 0 else None,
            "kind_accuracy": kind_accuracy if kind_total > 0 else None,
            "brier": brier,
            "n_confidence": len(brier_terms),
            "composite": composite,
            "n_gold_dimensions": len(gold_by_dim),
            "n_deviating": sum(1 for g in gold_by_dim.values() if g["deviation"]),
            "tp": tp, "fp": fp, "fn": fn,
        },
        "findings": findings,
    }
