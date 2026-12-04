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

import functools
from pathlib import Path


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

#: Task set v4 (2026-11-28, d-01a271): primary = max(0, hit rate - false-alarm rate),
#: one task at a time (Youden's J, clipped at 0). Hit rate = flagged deviations / gold
#: deviations; false-alarm rate = flagged consistent rows / gold consistent rows. A gold row
#: the answer leaves out counts as wrong in its own direction (a miss on a deviating row, a
#: false alarm on a consistent row), so leaving rows out never beats answering them.
#: Flagging everything, or nothing, scores 0 on every task; under v3's F1 x kind formula
#: flagging everything scored .621 because the deviation share is 30-70% and the kind is fixed
#: by the dimension. deviation_kind is not scored in v4 (it is fixed by the dimension, so it
#: measured nothing). Selected by the gold's `instrument` marker, never by the task-set name.
FORMULA_ID_V4 = "prereg-deviation-HminusFA-v4"
INSTRUMENT_V4 = "prereg-deviation-v4"

#: Task set v3b (owner ruling 7, 2026-12-03; d-611c85): v3's formula, but kind credit goes to a
#: label that names the same fact on that dimension as the catalog label (kind_equivalence_v3.yaml:
#: dimension-scoped classes, keyed by the gold kind), not only to the exact catalog string. The v3
#: prompt only gives example labels, and 212 of 4,244 correctly flagged deviations lost kind credit
#: for wording. Selected by the gold's formula selector `scoring: v3b` (task set v3 only); gold
#: without it (v1) keeps FORMULA_ID.
FORMULA_ID_V3B = "prereg-deviation-F1xKIND-v3b"
SCORING_V3B = "v3b"
FORMULA_IDS = (FORMULA_ID, FORMULA_ID_V3B, FORMULA_ID_V4)

_EQUIVALENCE_PATH = Path(__file__).resolve().parent / "kind_equivalence_v3.yaml"


@functools.lru_cache(maxsize=1)
def _kind_classes() -> dict:
    """{gold kind: frozenset of credited labels, the gold kind included}."""
    import yaml
    doc = yaml.safe_load(_EQUIVALENCE_PATH.read_text(encoding="utf-8"))
    if doc.get("formula_id") != FORMULA_ID_V3B:
        raise ValueError(f"{_EQUIVALENCE_PATH.name} is for {doc.get('formula_id')!r}, not {FORMULA_ID_V3B!r}")
    return {gold: frozenset([gold, *(c.get("also_credited") or [])]) for gold, c in doc["classes"].items()}



def formula_id_for(ground_truth: dict) -> str:
    """The formula `score()` applies to THIS gold (read by the runner)."""
    if isinstance(ground_truth, dict) and ground_truth.get("instrument") == INSTRUMENT_V4:
        return FORMULA_ID_V4
    if isinstance(ground_truth, dict) and ground_truth.get("scoring") == SCORING_V3B:
        return FORMULA_ID_V3B
    return FORMULA_ID


def _kind_credited(player_kind, gold_kind, classes: dict | None) -> bool:
    if player_kind == gold_kind:
        return True
    # consult 2026-12-04 finding 7: a list or dict label raised TypeError in the frozenset lookup
    return classes is not None and isinstance(player_kind, str) and player_kind in classes.get(gold_kind, ())


def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


def score(player_output: dict, ground_truth: dict) -> dict:
    formula = formula_id_for(ground_truth)
    if formula == FORMULA_ID_V4:
        return _score_v4(player_output, ground_truth)
    # read only when v3 gold asks for it (consult 2026-12-04 finding 7: it was read at import)
    classes = _kind_classes() if formula == FORMULA_ID_V3B else None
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
            if _kind_credited(p.get("deviation_kind"), g["deviation_kind"], classes):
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


def _score_v4(player_output: dict, ground_truth: dict) -> dict:
    """Hit rate minus false-alarm rate on one task (see FORMULA_ID_V4)."""
    gold_by_dim = {g["dimension"]: g for g in ground_truth.get("dimensions", [])}
    preds = player_output.get("deviations", []) if isinstance(player_output, dict) else []
    if not isinstance(preds, list):
        preds = []
    findings: list[dict] = []
    pred_by_dim: dict[str, dict] = {}
    conflicting: set[str] = set()
    for p in preds:
        if not isinstance(p, dict):
            continue
        dim = p.get("dimension")
        if dim in gold_by_dim:
            # Rows that contradict each other on one dimension answer nothing: that dimension is
            # wrong in its own direction. (The v4 draft kept the last row, so "yes" then "no" on
            # every dimension was graded by whichever came last; consult 2026-11-28.)
            if dim in pred_by_dim and (pred_by_dim[dim].get("deviation") is True) != (p.get("deviation") is True):
                conflicting.add(dim)
            pred_by_dim.setdefault(dim, p)
        else:
            findings.append({"category": "unknown_dimension", "anchor": {"dimension": dim}, "evidence": str(dim)})
    tp = fp = fn = tn = 0
    n_missing = 0
    brier_terms: list[float] = []
    for dim, g in gold_by_dim.items():
        truth = bool(g["deviation"])
        p = pred_by_dim.get(dim)
        if dim in conflicting:
            if truth:
                fn += 1
                findings.append({"category": "deviation_missed", "anchor": {"dimension": dim},
                                 "correct_value": g.get("severity"), "evidence": "contradictory rows"})
            else:
                fp += 1
                findings.append({"category": "deviation_false_alarm", "anchor": {"dimension": dim},
                                 "evidence": "contradictory rows"})
            continue
        if p is None:
            n_missing += 1
            findings.append({"category": "dimension_missed", "anchor": {"dimension": dim}})
            if truth:
                fn += 1
                findings.append({"category": "deviation_missed", "anchor": {"dimension": dim},
                                 "correct_value": g.get("severity")})
            else:
                fp += 1
                findings.append({"category": "deviation_false_alarm", "anchor": {"dimension": dim},
                                 "evidence": "row left out"})
            continue
        pred_dev = p.get("deviation") is True
        conf = _confidence(p.get("confidence"))
        if conf is not None:
            brier_terms.append((conf - (1.0 if pred_dev == truth else 0.0)) ** 2)
        if truth and pred_dev:
            tp += 1
        elif truth:
            fn += 1
            findings.append({"category": "deviation_missed", "anchor": {"dimension": dim},
                             "correct_value": g.get("severity")})
        elif pred_dev:
            fp += 1
            findings.append({"category": "deviation_false_alarm", "anchor": {"dimension": dim},
                             "evidence": str(p.get("deviation_kind"))})
        else:
            tn += 1
    n_dev, n_cons = tp + fn, fp + tn
    hit = tp / n_dev if n_dev else None
    fa = fp / n_cons if n_cons else None
    if hit is not None and fa is not None:
        j = hit - fa
    elif hit is not None:
        j = hit
    elif fa is not None:
        j = 1.0 - fa
    else:
        j = 0.0
    primary = max(0.0, j)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = hit
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if n_dev else None)
    return {
        "primary": primary,
        "breakdown": {
            "hit_rate": hit,
            "false_alarm_rate": fa,
            "hit_minus_false_alarm": j,
            "detection_f1": f1,
            "precision": precision,
            "recall": recall,
            "brier": sum(brier_terms) / len(brier_terms) if brier_terms else None,
            "n_confidence": len(brier_terms),
            "n_gold_dimensions": len(gold_by_dim),
            "n_deviating": n_dev,
            "n_rows_left_out": n_missing,
            "n_conflicting_rows": len(conflicting),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        },
        "findings": findings,
    }
