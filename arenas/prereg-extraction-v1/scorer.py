"""Scorer for prereg-extraction-v1 (field-map arena).

Given the player's structured output and the gold field-map, computes:
  - detection      : 1.0 if prereg_found matches gold, else 0.0
  - platform_acc   : platform-label accuracy (only when a prereg is truly present
                     AND the player agrees one is present; None (not measured, v3)
                     when gold has no prereg)
  - field_f1       : token-overlap F1 of the four extracted fields against gold
                     (1.0 by convention when gold has no fields to extract and the
                     player correctly extracted none)
  - link_acc       : (v2) 1.0 when the reported link is the canonical registration
                     URL in gold (only when a prereg is truly present AND the player
                     agrees one is present; None (not measured, v3) otherwise)
  - composite      : detection * platform_acc * link_acc * field_f1, a None factor
                     dropping out
                     (multiplicative — weakness anywhere pulls it down)
  - brier          : (confidence - detection correct)^2, reported apart (lower is
                     better); the prompt defines confidence as certainty in the
                     prereg_found call

v2 (2026-11-11, d-054083 / d-76d165). v1 multiplied by 1 - |confidence - correct| on
one call, which just scaled a correct answer by its stated confidence (always-1.0 was
optimal), and never graded the link although the prompt asks for "the CANONICAL
registration URL" and to drop an OSF view_only token. Link comparison: whitespace,
case, the scheme, a leading "www.", a trailing "/" or punctuation are ignored, and an
OSF registration DOI (DataCite prefix 10.17605, suffix OSF.IO/<ID>) equals osf.io/<id>; a query
string (e.g. ?view_only=...) is part of the link, so the view-only URL is wrong.

The T2 decoy tier is the false-alarm trap: the text discusses preregistration but
embeds none, so a clean-correct answer is prereg_found=False. Flagging it shows up
as prereg_false_alarm and zeroes detection.

Findings categories (must match arena.yaml#error_categories):
  prereg_missed (major), prereg_false_alarm (major),
  platform_mislabel (minor), field_wrong (minor).
"""
from __future__ import annotations


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "prereg-extraction-DETxPLATxFIELDxCAL-v1": detection * platform_acc * field_f1 * (1 - ECE_5).
#: v2: detection * platform_acc * link_acc * field_f1. Four-way PRODUCT.
#: v3 (2026-11-16, d-c011d5): primary unchanged. platform_acc is None (not measured) on a task
#: without a gold preregistration, and link_acc None unless both gold and answer name one;
#: both read 1.0 there before (always-"none" showed link_acc 1.0 on 29 of 40 tasks). A None
#: factor drops out of the product, exactly as the 1.0 did.
FORMULA_ID = "prereg-extraction-DETxPLATxLINKxFIELD-v3"

import re

FIELDS = ["hypotheses", "design", "sample_size", "analysis_plan"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


_OSF_DOI_RE = re.compile(r"^doi\.org/10\.17605/osf\.io/([a-z0-9]+)$")


def _norm_link(u) -> str:
    if not isinstance(u, str):
        return ""
    u = u.strip().casefold()
    u = re.sub(r"^[a-z][a-z0-9+.-]*://", "", u)
    if u.startswith("www."):
        u = u[4:]
    u = u.rstrip("/.,;:)]>'\"")
    m = _OSF_DOI_RE.match(u)
    return f"osf.io/{m.group(1)}" if m else u


def _tokens(text) -> set[str]:
    if not isinstance(text, str):
        return set()
    return set(_TOKEN_RE.findall(text.lower()))


def _field_token_f1(pred, gold) -> float:
    """Token-overlap F1 between one predicted and gold field value."""
    g = _tokens(gold)
    p = _tokens(pred)
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    overlap = len(g & p)
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def score(player_output: dict, ground_truth: dict) -> dict:
    gold_found = bool(ground_truth.get("prereg_found"))
    gold_platform = ground_truth.get("platform")
    gold_fields = ground_truth.get("fields") or {}

    pred_found = bool(player_output.get("prereg_found"))
    pred_platform = player_output.get("platform")
    pred_fields = player_output.get("fields") or {}

    conf = _confidence(player_output.get("confidence"))

    findings: list[dict] = []

    # --- detection ---
    detection = 1.0 if pred_found == gold_found else 0.0
    if gold_found and not pred_found:
        findings.append({
            "category": "prereg_missed",
            "anchor": {"link": ground_truth.get("link")},
            "correct_value": ground_truth.get("link"),
        })
    elif (not gold_found) and pred_found:
        findings.append({
            "category": "prereg_false_alarm",
            "anchor": {"platform": pred_platform},
            "evidence": str(pred_platform),
        })

    # --- platform accuracy ---
    if not gold_found:
        # No prereg to label: nothing compared, so not measured (d-c011d5).
        platform_acc = None
    elif not pred_found:
        # Player missed the prereg entirely; platform is unscorable -> 0.
        platform_acc = 0.0
    else:
        platform_acc = 1.0 if pred_platform == gold_platform else 0.0
        if pred_platform != gold_platform:
            findings.append({
                "category": "platform_mislabel",
                "anchor": {"link": ground_truth.get("link")},
                "evidence": str(pred_platform),
                "correct_value": gold_platform,
            })

    # --- canonical link ---
    if gold_found and pred_found:
        link_acc = 1.0 if _norm_link(player_output.get("link")) == _norm_link(ground_truth.get("link")) else 0.0
        if link_acc == 0.0:
            findings.append({
                "category": "link_wrong",
                "anchor": {"link": ground_truth.get("link")},
                "evidence": str(player_output.get("link")),
                "correct_value": ground_truth.get("link"),
            })
    else:
        link_acc = None  # no link compared: not measured (d-c011d5)

    # --- field-extraction F1 ---
    if not gold_found:
        # No fields to extract; player correct iff it extracted none of substance.
        any_pred = any(_tokens(pred_fields.get(f)) for f in FIELDS)
        field_f1 = 0.0 if any_pred else 1.0
    elif not pred_found:
        field_f1 = 0.0
    else:
        per_field = []
        for f in FIELDS:
            f1 = _field_token_f1(pred_fields.get(f), gold_fields.get(f))
            per_field.append(f1)
            if f1 < 0.5:
                findings.append({
                    "category": "field_wrong",
                    "anchor": {"field": f},
                    "evidence": str(pred_fields.get(f)),
                    "correct_value": gold_fields.get(f),
                })
        field_f1 = sum(per_field) / len(per_field) if per_field else 1.0

    # --- confidence in the detection call, reported apart ---
    brier = (conf - detection) ** 2 if conf is not None else None

    composite = detection * field_f1
    for factor in (platform_acc, link_acc):
        if factor is not None:  # a factor that measured nothing drops out
            composite *= factor

    return {
        "primary": composite,
        "breakdown": {
            "detection": detection,
            "platform_acc": platform_acc,
            "field_f1": field_f1,
            "link_acc": link_acc,
            "brier": brier,
            "composite": composite,
            "gold_found": gold_found,
            "pred_found": pred_found,
        },
        "findings": findings,
    }
