"""Scorer for transparency-statements-v1.

Compares the player's extracted transparency field map to gold and computes:
  - field_accuracy = fraction of the six transparency fields answered right: the
                     present/available/on_request flags, AND (v2) the copied
                     statement text for coi/funding and the quoted url for
                     data/code/materials/prereg.
  - field_f1       = F1 of statement-present vs absent across fields. The T2
                     paraphrase tier is the trap here: a reworded-but-real
                     statement is still PRESENT — flagging extra (or dropping real)
                     statements tanks precision / recall.
  - url_judgement  = fraction of URL availability claims judged correctly: a real
                     repository link must be marked available; an "available on
                     request" hedge or a placeholder/broken URL must NOT be.
  - composite      = field_accuracy * url_judgement.
  - brier          = mean over the six fields of (confidence - field correct)^2,
                     reported apart (lower is better); the prompt asks for one
                     overall confidence.

v2 (2026-11-11, d-3c3cbf / d-76d165). The prompt asks the player to "copy its
statement text (empty string if absent)" and to "Put any URL the text quotes in url
... else null", but v1 graded only the booleans: a fabricated statement or a wrong
URL scored 1.0, and calibration (1 - ECE on one stated number) let an omitted
confidence beat a stated one. Now:
  - statement: right when gold is present and the player's text shares a run of
    characters with the gold statement at least half their union (whitespace and
    case ignored), so a copy with a heading or a trailing word passes and a
    fragment or a whole-paragraph quote does not; when gold is absent the
    statement must be empty.
  - url: right when it equals the gold url after trimming whitespace and trailing
    "/" or punctuation, ignoring case, the scheme, a leading "www." and the legacy
    "dx." of dx.doi.org; a null gold url wants null or "".

Findings (categories MUST match arena.yaml#error_categories):
  - statement_missed         (major) — a present statement was reported absent.
  - statement_false_positive (major) — an absent statement was reported present.
  - url_misjudged            (minor) — a real link treated as unavailable, or an
                             on-request/placeholder claim treated as a real repo.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "transparency-statements-FIELDxURLxCAL-v1": field_accuracy * url_judgement * (1 - ECE_5),
#: booleans only. v2: field_accuracy (flags + statement + url) * url_judgement.
#: v3 (2026-11-16, d-c011d5): primary unchanged. A component with an empty denominator is
#: reported None (not evaluated), never 1.0: precision with no claimed field, recall with no
#: gold claim, url_judgement with no availability claim to judge (it then drops out of the
#: product, as before). field_f1 stays 1.0 when the manuscript claims nothing and the player
#: claims nothing: that is a correct true negative on all six fields (adjudicated d-e13da3).
FORMULA_ID = "transparency-statements-FIELDxURL-TXT-v3"

CLAIM_FIELDS = ["coi", "funding", "data", "code", "materials", "prereg"]
OPEN_FIELDS = ["data", "code", "materials", "prereg"]


MIN_TEXT_IOU = 0.5


def _confidence(v):
    """A stated probability in [0, 1], or None when absent or not a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if 0.0 <= v <= 1.0 else None


def _norm(text) -> str:
    return " ".join(text.split()).casefold() if isinstance(text, str) else ""


def _text_matches(a: str, b: str) -> bool:
    """True when one text is a copy of the other: the longest shared run of characters
    is at least half their union (the text form of IoU >= 0.5). A statement is a
    defined unit, so a fragment of it, or a quote far longer than it, is not a copy
    (consult 2026-11-11: bare containment let 4 characters count)."""
    if not a or not b:
        return False
    run = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size
    return run / (len(a) + len(b) - run) >= MIN_TEXT_IOU


def _norm_url(u) -> str:
    if not isinstance(u, str):
        return ""
    u = u.strip().casefold()
    u = re.sub(r"^[a-z][a-z0-9+.-]*://", "", u)
    if u.startswith("www."):
        u = u[4:]
    if u.startswith("dx.doi.org/"):  # the legacy DOI resolver names the same DOI
        u = u[3:]
    return u.rstrip("/.,;:)]>'\"")


def _statement_right(g: dict, p: dict) -> bool:
    gold, pred = _norm(g.get("statement")), _norm(p.get("statement"))
    if not bool(g.get("present")):
        return pred == ""
    return _text_matches(pred, gold)


def _url_right(g: dict, p: dict) -> bool:
    return _norm_url(g.get("url")) == _norm_url(p.get("url"))


def _gold_has_claim(field: str, g: dict) -> bool:
    """Did the manuscript make ANY transparency claim for this field (present)?"""
    if field in ("coi", "funding"):
        return bool(g.get("present"))
    if field == "prereg":
        return bool(g.get("available")) or g.get("url") is not None
    return bool(g.get("available")) or bool(g.get("on_request")) or g.get("url") is not None


def _pred_has_claim(field: str, p: dict) -> bool:
    if field in ("coi", "funding"):
        return bool(p.get("present"))
    if field == "prereg":
        return bool(p.get("available")) or p.get("url") is not None
    return bool(p.get("available")) or bool(p.get("on_request")) or p.get("url") is not None


def _field_flags_match(field: str, g: dict, p: dict) -> bool:
    """Exact match of the truth-bearing flags for a field."""
    if field in ("coi", "funding"):
        return bool(g.get("present")) == bool(p.get("present"))
    if field == "prereg":
        return bool(g.get("available")) == bool(p.get("available"))
    return (bool(g.get("available")) == bool(p.get("available"))
            and bool(g.get("on_request")) == bool(p.get("on_request")))


def _field_right(field: str, g: dict, p: dict) -> bool:
    """Flags right AND the text the prompt asks for (statement or url) right."""
    if not _field_flags_match(field, g, p):
        return False
    if field in ("coi", "funding"):
        return _statement_right(g, p)
    return _url_right(g, p)


def score(player_output: dict, ground_truth: dict) -> dict:
    findings: list[dict] = []

    # --- field accuracy (macro over flag-correctness) ---
    correct = 0
    field_ok: list[bool] = []
    for field in CLAIM_FIELDS:
        g = ground_truth.get(field, {})
        p = player_output.get(field, {}) or {}
        ok = _field_right(field, g, p)
        field_ok.append(ok)
        if ok:
            correct += 1
        elif _field_flags_match(field, g, p):
            if field in ("coi", "funding"):
                findings.append({"category": "statement_misquoted", "anchor": {"field": field},
                                 "evidence": str(p.get("statement")), "correct_value": str(g.get("statement"))})
            else:
                findings.append({"category": "url_misquoted", "anchor": {"field": field},
                                 "evidence": str(p.get("url")), "correct_value": str(g.get("url"))})
    field_accuracy = correct / len(CLAIM_FIELDS)

    # --- statement present/absent F1 (T2 false-alarm trap lives here) ---
    tp = fp = fn = 0
    for field in CLAIM_FIELDS:
        g = ground_truth.get(field, {})
        p = player_output.get(field, {}) or {}
        gold_claim = _gold_has_claim(field, g)
        pred_claim = _pred_has_claim(field, p)
        if gold_claim and pred_claim:
            tp += 1
        elif gold_claim and not pred_claim:
            fn += 1
            findings.append({"category": "statement_missed",
                             "anchor": {"field": field},
                             "correct_value": "present"})
        elif (not gold_claim) and pred_claim:
            fp += 1
            findings.append({"category": "statement_false_positive",
                             "anchor": {"field": field},
                             "evidence": str(p.get("statement") or p.get("url") or "claimed present")})
        # else: true negative.

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    field_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # --- URL judgement on the open-practices fields ---
    url_total = 0
    url_correct = 0
    for field in OPEN_FIELDS:
        g = ground_truth.get(field, {})
        p = player_output.get(field, {}) or {}
        # Only fields where the manuscript made an availability-style claim are
        # scored for url judgement (real link, on-request hedge, or placeholder).
        gold_made_url_claim = _gold_has_claim(field, g)
        if not gold_made_url_claim:
            continue
        url_total += 1
        gold_available = bool(g.get("available"))
        pred_available = bool(p.get("available"))
        if gold_available == pred_available:
            url_correct += 1
        else:
            findings.append({"category": "url_misjudged",
                             "anchor": {"field": field},
                             "evidence": str(p.get("url")),
                             "correct_value": "available" if gold_available else "not_a_real_repo"})
    url_judgement = url_correct / url_total if url_total > 0 else 1.0

    # --- confidence, reported apart: one stated number against the six fields ---
    conf = _confidence(player_output.get("confidence"))
    brier = (sum((conf - (1.0 if ok else 0.0)) ** 2 for ok in field_ok) / len(field_ok)
             if conf is not None else None)

    composite = field_accuracy * url_judgement

    return {
        "primary": composite,
        "breakdown": {
            "field_accuracy": field_accuracy,
            "field_f1": field_f1,
            "precision": precision if (tp + fp) > 0 else None,
            "recall": recall if (tp + fn) > 0 else None,
            "url_judgement": url_judgement if url_total > 0 else None,
            "brier": brier,
            "composite": composite,
            "n_fields": len(CLAIM_FIELDS),
            "n_fields_correct": correct,
            "tp": tp, "fp": fp, "fn": fn,
            "url_total": url_total, "url_correct": url_correct,
        },
        "findings": findings,
    }
