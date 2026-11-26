"""Scorer for reference-integrity-v1.

Matches the player's per-reference integrity judgements to gold by reference_id
and computes:
  - detection precision/recall/F1 on flagged vs not-flagged
  - kind_accuracy = of correctly-flagged references, fraction with the right issue_kind
  - composite     = detection_f1 * kind_accuracy
  - brier         = mean (confidence - correct)^2 over the answered references,
                    reported apart (lower is better), reading `confidence` as the
                    probability that the record's own verdict is correct

v2 (2026-11-11, d-76d165 / d-1d0a31): calibration (1 - ECE over ~5 records, not a
proper scoring rule) left `primary`, because among players who were all right it let
stated confidence set the order, and a perfect answer whose confidence was read as
P(flagged) scored 0.27. A FLAGGED record for a reference_id the input does not contain
now counts as a false positive (v1 noted it as a finding but scored it 1.0).

The T2 controls tier is the key trap: references that look suspicious (reordered
initials, DOI suffixes, a cited reference that resembles an uncited one) are CLEAN.
Flagging them shows up as integrity_false_alarm and tanks precision.

Findings categories (must match arena.yaml#error_categories):
  - integrity_missed       (major)  a truly-flawed reference was not flagged
  - integrity_false_alarm  (major)  a clean reference was flagged
  - kind_mislabel          (minor)  a correctly-flagged reference got the wrong issue_kind
"""
from __future__ import annotations


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "reference-integrity-F1xKINDxCAL-v1": detection_f1 * kind_accuracy * (1 - ECE_5).
#: v2: primary = detection_f1 * kind_accuracy. A PRODUCT, not a weighted sum: either
#: term at zero zeroes the score. Phantom flagged records are false positives.
#: v3 (2026-11-16, d-c011d5): primary unchanged; a component whose denominator is empty is
#: reported as None (not evaluated), never 1.0. precision is None with no flags, recall None
#: with no gold positives, kind_accuracy None with no true positive. The 1.0 primary for a
#: clean task left unflagged is KEPT: it is a correct true negative (adjudicated d-e13da3).
FORMULA_ID = "reference-integrity-F1xKIND-v3"


def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


def score(player_output: dict, ground_truth: dict) -> dict:
    gold = ground_truth.get("references", [])
    gold_by_ref = {g["reference_id"]: g for g in gold}
    preds = player_output.get("records", [])

    findings: list[dict] = []
    pred_by_ref: dict[str, dict] = {}
    phantom_flags = 0
    for p in preds:
        ref = p.get("reference_id")
        if ref in gold_by_ref:
            pred_by_ref[ref] = p  # last write wins on duplicates
        else:
            # A record for a reference id the gold doesn't know. If the player
            # flagged it, that's an integrity_false_alarm on a phantom reference.
            if bool(p.get("flagged")):
                phantom_flags += 1
                findings.append({
                    "category": "integrity_false_alarm",
                    "anchor": {"reference_id": ref},
                    "evidence": str(p.get("issue_kind")),
                })

    tp = fp = fn = 0
    fp += phantom_flags
    kind_correct = 0
    kind_total = 0
    brier_terms: list[float] = []

    for ref, g in gold_by_ref.items():
        truth = bool(g["flagged"])
        p = pred_by_ref.get(ref)
        if p is None:
            # No record at all for this reference. If it was truly flawed, that is
            # a miss; if clean, a missing record on a clean ref is harmless (TN).
            if truth:
                fn += 1
                findings.append({
                    "category": "integrity_missed",
                    "anchor": {"reference_id": ref},
                    "correct_value": g.get("issue_kind"),
                })
            continue

        pred_flag = bool(p.get("flagged"))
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
                    "anchor": {"reference_id": ref},
                    "evidence": str(p.get("issue_kind")),
                    "correct_value": g.get("issue_kind"),
                })
        elif truth and not pred_flag:
            fn += 1
            findings.append({
                "category": "integrity_missed",
                "anchor": {"reference_id": ref},
                "correct_value": g.get("issue_kind"),
            })
        elif (not truth) and pred_flag:
            fp += 1
            findings.append({
                "category": "integrity_false_alarm",
                "anchor": {"reference_id": ref},
                "evidence": str(p.get("issue_kind")),
            })
        # else: true negative — correctly left unflagged.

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
            "n_gold_references": len(gold_by_ref),
            "n_flawed": sum(1 for g in gold_by_ref.values() if g["flagged"]),
            "phantom_flags": phantom_flags,
            "tp": tp, "fp": fp, "fn": fn,
        },
        "findings": findings,
    }
