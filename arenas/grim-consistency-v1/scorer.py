"""Scorer for grim-consistency-v1.

Matches the player's per-statistic granularity-consistency judgements to gold by
stat_id and computes:
  - detection precision/recall/F1 on flagged vs not-flagged
  - kind_accuracy = of correctly-flagged statistics, fraction with the right issue_kind
  - composite     = detection_f1 * kind_accuracy
  - brier         = mean (confidence - correct)^2 over the answered statistics,
                    reported apart (lower is better), reading `confidence` as the
                    probability that the record's own verdict is correct

v2 (2026-11-08 scoring-validity consult): calibration (1 - ECE, not a proper scoring
rule) left `primary`, because among players who were all right it let stated
confidence set the order; a missing confidence no longer counts as 0. A FLAGGED record
for a stat_id the input does not contain now counts as a false positive (v1 noted it
as a finding but scored it 1.0). The strings "true" / "false" count as booleans.

The T2 controls tier is the key trap: values that look odd (small N, many decimals,
arbitrary-looking percentages) are nonetheless GRIM-consistent. Flagging them shows
up as grim_false_alarm and tanks precision.

Findings categories (must match arena.yaml#error_categories):
  - grim_missed       (major)  a GRIM-inconsistent mean or percentage was not flagged
  - grim_false_alarm  (major)  a consistent value was flagged
  - kind_mislabel     (minor)  a correctly-flagged statistic got the wrong issue_kind
                               — e.g. an impossible percentage labelled
                               grim_inconsistent instead of grim_percent_inconsistent
"""
from __future__ import annotations


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "grim-consistency-F1xKINDxCAL-v1": detection_f1 * kind_accuracy * (1 - ECE_5).
#: v2: primary = detection_f1 * kind_accuracy. A PRODUCT, not a weighted sum: either
#: term at zero zeroes the score. Phantom flagged records are false positives.
#: v3 (2026-11-16, d-c011d5): primary unchanged; a component whose denominator is empty is
#: reported as None (not evaluated), never 1.0. precision is None with no flags, recall None
#: with no gold positives, kind_accuracy None with no true positive. The 1.0 primary for a
#: clean task left unflagged is KEPT: it is a correct true negative (adjudicated d-e13da3).
FORMULA_ID = "grim-consistency-F1xKIND-v3"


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
    gold = ground_truth.get("records", [])
    gold_by_id = {g["stat_id"]: g for g in gold}
    preds = player_output.get("records", [])
    if not isinstance(preds, list):
        preds = []

    findings: list[dict] = []
    pred_by_id: dict[str, dict] = {}
    phantom_flags = 0
    for p in preds:
        if not isinstance(p, dict):
            continue
        sid = p.get("stat_id")
        if sid in gold_by_id:
            pred_by_id[sid] = p  # last write wins on duplicates
        elif _as_bool(p.get("flagged")):
            # A flagged record for a stat id the input does not contain: a false
            # alarm on a phantom statistic, counted as a false positive.
            phantom_flags += 1
            findings.append({
                "category": "grim_false_alarm",
                "anchor": {"stat_id": sid},
                "evidence": str(p.get("issue_kind")),
            })

    tp = fp = fn = 0
    fp += phantom_flags
    kind_correct = 0
    kind_total = 0
    brier_terms: list[float] = []

    for sid, g in gold_by_id.items():
        truth = bool(g["flagged"])
        p = pred_by_id.get(sid)
        if p is None:
            # No record at all for this statistic. If it was truly flagged that is a
            # miss; on a clean statistic a missing record reads as "not flagged" (TN).
            if truth:
                fn += 1
                findings.append({
                    "category": "grim_missed",
                    "anchor": {"stat_id": sid},
                    "correct_value": g.get("issue_kind"),
                })
            continue

        pred_flag = bool(_as_bool(p.get("flagged")))
        conf = _confidence(p.get("confidence"))
        if conf is not None:
            brier_terms.append((conf - (1.0 if pred_flag == truth else 0.0)) ** 2)

        if truth and pred_flag:
            tp += 1
            kind_total += 1
            if p.get("issue_kind") == g.get("issue_kind"):
                kind_correct += 1
            else:
                findings.append({
                    "category": "kind_mislabel",
                    "anchor": {"stat_id": sid},
                    "evidence": str(p.get("issue_kind")),
                    "correct_value": g.get("issue_kind"),
                })
        elif truth and not pred_flag:
            fn += 1
            findings.append({
                "category": "grim_missed",
                "anchor": {"stat_id": sid},
                "correct_value": g.get("issue_kind"),
            })
        elif (not truth) and pred_flag:
            fp += 1
            findings.append({
                "category": "grim_false_alarm",
                "anchor": {"stat_id": sid},
                "evidence": str(p.get("issue_kind")),
            })
        # else: true negative -- correctly left unflagged.

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    detection_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    kind_accuracy = kind_correct / kind_total if kind_total > 0 else 1.0
    composite = detection_f1 * kind_accuracy
    brier = sum(brier_terms) / len(brier_terms) if brier_terms else None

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
            "n_gold_statistics": len(gold_by_id),
            "n_inconsistent": sum(1 for g in gold_by_id.values() if g["flagged"]),
            "phantom_flags": phantom_flags,
            "tp": tp, "fp": fp, "fn": fn,
        },
        "findings": findings,
    }
