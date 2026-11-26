"""Scorer for open-practices-repro-v1.

Matches the player's per-target reproducibility judgements to gold by `target`
(a file name, or the repo_url for a broken_link) and computes:
  - detection precision/recall/F1 over has-issue vs no-issue across all targets
  - kind_accuracy  = of correctly-flagged issues, the fraction with the right issue_kind
  - composite      = detection_f1 * kind_accuracy
  - brier          = mean (confidence - correct)^2 over the answered targets,
                     reported apart (lower is better), reading `confidence` as the
                     probability that the record's own verdict is correct

v2 (2026-11-11, d-76d165 / d-073165): calibration (1 - ECE over a handful of records,
not a proper scoring rule) left `primary`, because among players who were all right it
let stated confidence set the order; a missing confidence no longer counts as 0. A
FLAGGED record for a target that is not a candidate now counts as a false positive
(v1 noted it as a finding but scored it 1.0).

The T2 false-alarm trap is the key challenge: files that MENTION absolute paths /
renames in comments but actually use relative paths to present files are CLEAN —
flagging them shows up as repro_issue_false_alarm and tanks precision.

error_categories (must match arena.yaml):
  repro_issue_missed       (major)  — a true defect was not flagged (false negative)
  repro_issue_false_alarm  (major)  — a clean target was flagged (false positive)
  kind_mislabel            (minor)  — a correctly-flagged defect got the wrong issue_kind
"""
from __future__ import annotations


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "open-practices-repro-F1xKINDxCAL-v1": detection_f1 * kind_accuracy * (1 - ECE_5).
#: v2: primary = detection_f1 * kind_accuracy. A PRODUCT, not a weighted sum: either
#: term at zero zeroes the score. Phantom flagged targets are false positives.
#: v3 (2026-11-16, d-c011d5): primary unchanged; a component whose denominator is empty is
#: reported as None (not evaluated), never 1.0. precision is None with no flags, recall None
#: with no gold positives, kind_accuracy None with no true positive. The 1.0 primary for a
#: clean task left unflagged is KEPT: it is a correct true negative (adjudicated d-e13da3).
FORMULA_ID = "open-practices-repro-F1xKIND-v3"


def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


def _is_flagged(rec: dict) -> bool:
    """A player record asserts a defect when flagged is truthy.

    Tolerant: if `flagged` is absent, fall back to a non-null issue_kind.
    """
    if "flagged" in rec:
        return bool(rec.get("flagged"))
    return rec.get("issue_kind") not in (None, "", False)


def score(player_output: dict, ground_truth: dict) -> dict:
    gold = ground_truth.get("records", [])
    gold_by_target = {g["target"]: g for g in gold}
    preds = player_output.get("records", [])

    findings: list[dict] = []
    pred_by_target: dict[str, dict] = {}
    phantom_flags = 0
    for p in preds:
        target = p.get("target")
        if target in gold_by_target:
            pred_by_target[target] = p  # last write wins on duplicates
        elif _is_flagged(p):
            # A flagged target that isn't a known candidate is a false alarm,
            # counted as a false positive.
            phantom_flags += 1
            findings.append({"category": "repro_issue_false_alarm",
                             "anchor": {"target": target},
                             "evidence": str(p.get("issue_kind"))})
        # an unflagged unknown target is harmless — ignored.

    tp = fp = fn = 0
    fp += phantom_flags
    kind_correct = 0
    kind_total = 0
    brier_terms: list[float] = []

    for target, g in gold_by_target.items():
        truth_kind = g.get("issue_kind")
        truth = truth_kind is not None
        p = pred_by_target.get(target)

        if p is None:
            # Player said nothing about this target == implicitly "no issue".
            if truth:
                fn += 1
                findings.append({"category": "repro_issue_missed",
                                 "anchor": {"target": target},
                                 "correct_value": truth_kind})
            continue

        pred_flag = _is_flagged(p)
        conf = _confidence(p.get("confidence"))
        if conf is not None:
            brier_terms.append((conf - (1.0 if pred_flag == truth else 0.0)) ** 2)

        if truth and pred_flag:
            tp += 1
            kind_total += 1
            if p.get("issue_kind") == truth_kind:
                kind_correct += 1
            else:
                findings.append({"category": "kind_mislabel",
                                 "anchor": {"target": target},
                                 "evidence": str(p.get("issue_kind")),
                                 "correct_value": truth_kind})
        elif truth and not pred_flag:
            fn += 1
            findings.append({"category": "repro_issue_missed",
                             "anchor": {"target": target},
                             "correct_value": truth_kind})
        elif (not truth) and pred_flag:
            fp += 1
            findings.append({"category": "repro_issue_false_alarm",
                             "anchor": {"target": target},
                             "evidence": str(p.get("issue_kind"))})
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
            "n_gold_targets": len(gold_by_target),
            "n_defective": sum(1 for g in gold_by_target.values() if g.get("issue_kind") is not None),
            "phantom_flags": phantom_flags,
            "tp": tp, "fp": fp, "fn": fn,
        },
        "findings": findings,
    }
