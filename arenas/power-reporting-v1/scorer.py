"""Scorer for power-reporting-v1 (FIELD-MAP arena).

Compares a player's power-analysis field-map to gold:
  - detection   = 1.0 if has_power_analysis matches gold, else 0.0 (a verdict that is
                  not a boolean earns 0; the strings "true"/"false" count)
  - kind        = kind-classification accuracy WHEN a power analysis is present
  - field_f1    = F1 of the extracted {test, sample, alpha, power, effect_size,
                  software} field-map against gold (precision over reported
                  fields, recall over gold fields)
  - composite   = mean(detection, kind, field_f1) when the excerpt HAS a power
                  analysis; when it has none, kind and fields are not applicable and
                  the composite is the detection call alone (v4). A false alarm then
                  scores 0, the mirror of a miss, which also scores 0; v3 gave a false
                  alarm 2/3 (kind and fields were 1.0 whatever the verdict). Fields a
                  player extracts from an excerpt it correctly calls PA-free are not
                  penalised (an excerpt may name its test and alpha), except a
                  power or an effect size, which only a power analysis has (v6).
  - brier       = (confidence - detection)^2, reported apart, lower is better; the
                  prompt defines confidence as certainty in the has_power_analysis call

FIELD MATCHING (v3). The prompt says "extract", never "verbatim", and the gold holds
the excerpt's own phrase ("a total of 64 participants", "the pwr package in R"). v1
compared case- and space-folded strings, so "64", or "0.80" for ".80", scored as wrong.
v3 compares what each field MEANS:
  - test        the phrase without a leading article, hyphens or parentheticals
                ("independent-samples t-test" = "an independent-samples t-test");
                a less specific test ("multiple regression" for "a multiple
                regression with three predictors") still does not match
  - sample      the first number (the total N), with no number the gold phrase lacks
                and per-group wording only where the gold has it (v5)
  - alpha/power the first number, a percentage read as a proportion (".80" = "0.80"
                = "80%")
  - effect_size the metric and its value: "d = 0.50" = "a medium effect (d = 0.50)";
                a bare value is accepted, a named metric must be the gold's metric
  - software    the package name must be present and every other word must occur in
                the gold ("G*Power" for "G*Power 3.1"; not "R" for "the pwr package
                in R")

Calibration left `primary` in v3 (owner decision 2026-11-08 after the scoring-validity
consult): v1 multiplied by (1 - ECE) on a single call, so a missing confidence (read as
0) zeroed a perfect answer and stated confidence, not correctness, ordered players.

The T2 false-alarm trap is the key discrimination -- a methods excerpt that mentions
sample size / alpha but reports NO power analysis must not be flagged as having
one (power_false_alarm), and a correctly-labelled post-hoc analysis must not be
relabelled a-priori (kind_mislabel, the inverse of the headline trap).

error_categories: power_missed (major), power_false_alarm (major),
kind_mislabel (major), field_wrong (minor).
"""
from __future__ import annotations

import re


#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block by framework/runner.py::_build_instrument. Two records with a
#: different formula_id are not comparable and must never be averaged into one
#: leaderboard row. Bump the suffix when the FORMULA changes; never when the code
#: merely moves.
#:
#: v1 "power-reporting-MEAN3xCAL-v1": ((detection + kind + field_f1) / 3) * (1 - ECE_5)
#: with case-folded exact field matching.
#: v3: primary = (detection + kind_score + field_f1) / 3, EQUAL weights, fields
#: matched by meaning (module docstring), fields not graded when gold has no power
#: analysis, confidence reported apart as a Brier score. (v2 is the name the
#: development task set below already uses.)
#: v4 (2026-11-08, trivial-strategy check): on an excerpt with no power analysis the
#: composite is the detection call alone; v3 paid a false alarm 2/3, so "always yes"
#: scored 0.667 on every PA-free excerpt.
#: v5 (2026-11-08, tier-3 consult): a sample matches only with the same total, no
#: number the gold phrase lacks and the same per-group wording (v4 compared the first
#: number, so "64 per group (128 total)" matched "a total of 64"); alpha/power read the
#: sign and exponent notation ("5e-02" = .05; "-0.05" never matches); a kind named for an
#: excerpt called PA-free costs the kind point. Measured on the 609 stored v1 answers:
#: no stored answer changes score.
#: v6 (2026-11-08, tier-3 consult, d-9496e8): on an excerpt with no power analysis, a
#: `power` or `effect_size` field is invented and costs the field point.
#: v7 (2026-11-09, Sol 6.1 consult): an effect size or odds ratio reads its exponent
#: (v6 read "r = 0.3e2" as r = .30 and "r = 3.0e-1" as r = 3).
FORMULA_ID = "power-reporting-MEAN3-CANON-v7"

#: Fields that exist only inside a power analysis; never stated by an excerpt without one.
PA_ONLY_FIELDS = ("power", "effect_size")

#: Task set v2 (DEVELOPMENT, not declared in arena.yaml) scores the public
#: PowerBench extraction contract: per-analysis fields with verbatim quotes whose
#: offsets must fall inside the target analysis' own span. primary =
#: correct / (expected fields + wrong or unassigned claims). Not comparable with v1.
FORMULA_ID_V2 = "power-reporting-EXTRACT-SPAN-v2"
FORMULA_IDS = (FORMULA_ID, FORMULA_ID_V2)
V2_MARKER = "power-review-v4-extraction"


def formula_id_for(ground_truth) -> str:
    """v2 records name the v2 formula; anything else is a v1-task-set record."""
    if isinstance(ground_truth, dict) and ground_truth.get("instrument") == V2_MARKER:
        return FORMULA_ID_V2
    return FORMULA_ID

FIELDS = ["test", "sample", "alpha", "power", "effect_size", "software"]

_PAREN = re.compile(r"\([^)]*\)")
_NUM = re.compile(r"(?<![\w.])(-\s*)?(\d+(?:\.\d+)?(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?)(\s*%)?")
_PER_GROUP = re.compile(r"\b(per|each|every)\s+(group|condition|cell|arm|sample)\b")
_PAIR = re.compile(r"\b(d|r|f|or)\s*=\s*(-?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)")
_ODDS = re.compile(r"odds ratio\D{0,8}?((?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)")
_STOP = {"the", "a", "an", "in", "package", "software", "program", "using", "via",
         "version", "with", "for", "of", "and"}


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


def _norm(v) -> str:
    """Case- and whitespace-folded text."""
    return " ".join(str(v).strip().lower().split())


def _test_key(v) -> str:
    t = _PAREN.sub(" ", _norm(v)).replace("-", " ")
    t = re.sub("(\\d)\\s*[x×]\\s*(\\d)", "\\1x\\2", t)
    t = " ".join(t.split()).strip(" .,;:")
    return re.sub("^(a|an|the)\\s+", "", t)


def _first_number(v, *, percent: bool):
    m = _NUM.search(_norm(v))
    if not m:
        return None
    x = float(m.group(2)) * (-1.0 if m.group(1) else 1.0)
    return x / 100.0 if (percent and m.group(3)) else x


def _numbers(v) -> set:
    return {float(m.group(2)) * (-1.0 if m.group(1) else 1.0) for m in _NUM.finditer(_norm(v))}


def _sample_match(pred, gold) -> bool:
    """v5: the same total, no number the gold phrase lacks, the same per-group wording."""
    a, b = _first_number(pred, percent=False), _first_number(gold, percent=False)
    if a is None or b is None or a != b:
        return False
    if not _numbers(pred) <= _numbers(gold):
        return False  # "64 per group (128 total)" for "a total of 64"
    return bool(_PER_GROUP.search(_norm(pred))) <= bool(_PER_GROUP.search(_norm(gold)))


def _effect_key(v):
    t = _norm(v).replace("cohen's ", "").replace("cohen’s ", "")
    m = _PAIR.search(t)
    if m:
        return (m.group(1), float(m.group(2)))
    m = _ODDS.search(t)
    if m:
        return ("or", float(m.group(1)))
    x = _first_number(t, percent=False)
    return (None, x) if x is not None else None


def _software_tokens(v) -> list[str]:
    t = _norm(v).replace("(", " ").replace(")", " ").replace("*", "").replace(",", " ")
    return [w for w in t.split() if w not in _STOP]


def _field_match(field: str, pred, gold) -> bool:
    """True when the reported value means the same as the gold phrase (docstring)."""
    if isinstance(pred, bool) or not isinstance(pred, (str, int, float)):
        return False
    if field == "test":
        return _test_key(pred) == _test_key(gold)
    if field == "sample":
        return _sample_match(pred, gold)
    if field in ("alpha", "power"):
        a, b = _first_number(pred, percent=True), _first_number(gold, percent=True)
        return a is not None and b is not None and a >= 0 and abs(a - b) < 1e-9
    if field == "effect_size":
        a, b = _effect_key(pred), _effect_key(gold)
        if a is None or b is None or abs(a[1] - b[1]) > 1e-9:
            return False
        return a[0] is None or a[0] == b[0]
    if field == "software":
        g, p = _software_tokens(gold), _software_tokens(pred)
        if not g or not p or g[0] not in p:
            return False
        return all(w in g for w in p)
    return _norm(pred) == _norm(gold)


def score(player_output: dict, ground_truth: dict) -> dict:
    if ground_truth.get("instrument") == V2_MARKER:
        from arenas.power_review_v4 import score as score_v2  # needs the powerbench engine
        return score_v2(player_output, ground_truth)
    gold_has = bool(ground_truth.get("has_power_analysis", False))
    gold_kind = ground_truth.get("kind")
    gold_fields = ground_truth.get("fields", {}) or {}

    pred_has_raw = _as_bool(player_output.get("has_power_analysis"))
    pred_has = bool(pred_has_raw)
    pred_kind = player_output.get("kind")
    pred_fields = player_output.get("fields", {}) or {}
    if not isinstance(pred_fields, dict):
        pred_fields = {}
    conf = _confidence(player_output.get("confidence"))

    findings: list[dict] = []

    # --- Detection ---------------------------------------------------------
    detection = 1.0 if (pred_has_raw is not None and pred_has == gold_has) else 0.0
    if gold_has and not pred_has:
        findings.append({
            "category": "power_missed",
            "anchor": {"field": "has_power_analysis"},
            "evidence": "false" if pred_has_raw is not None else "no boolean verdict",
            "correct_value": True,
        })
    elif (not gold_has) and (pred_has or pred_has_raw is None):
        findings.append({
            "category": "power_false_alarm",
            "anchor": {"field": "has_power_analysis"},
            "evidence": str(pred_kind) if pred_has_raw is not None else "no boolean verdict",
            "correct_value": False,
        })

    # --- Kind classification ----------------------------------------------
    # Only applicable when a power analysis truly exists. When gold has none,
    # kind is not scored (1.0) so a correct "no PA" call is not double-penalised.
    if gold_has:
        if pred_has:
            kind_score = 1.0 if pred_kind == gold_kind else 0.0
            if pred_kind != gold_kind:
                findings.append({
                    "category": "kind_mislabel",
                    "anchor": {"field": "kind"},
                    "evidence": str(pred_kind),
                    "correct_value": gold_kind,
                })
        else:
            # Missed the analysis entirely -- already a power_missed; kind is 0.
            kind_score = 0.0
    else:
        # Not applicable: follows the detection call (v4); a kind named for an excerpt
        # called PA-free breaks the prompt's "kind=null when has_power_analysis is
        # false" and costs the point (v5).
        kind_score = detection if pred_kind is None else 0.0

    # --- Field-map F1 ------------------------------------------------------
    # Precision over reported fields, recall over gold fields. A field counts as
    # correct only if it is present in gold AND its value means the same.
    correct = 0
    n_pred = sum(1 for f in FIELDS if f in pred_fields)
    n_gold = len(gold_fields)
    if gold_has:
        for f in FIELDS:
            in_gold = f in gold_fields
            in_pred = f in pred_fields
            if in_gold and in_pred:
                if _field_match(f, pred_fields[f], gold_fields[f]):
                    correct += 1
                else:
                    findings.append({
                        "category": "field_wrong",
                        "anchor": {"field": f},
                        "evidence": str(pred_fields[f]),
                        "correct_value": gold_fields[f],
                    })
            elif in_gold and not in_pred:
                findings.append({
                    "category": "field_wrong",
                    "anchor": {"field": f},
                    "evidence": "[missing]",
                    "correct_value": gold_fields[f],
                })
            elif in_pred and not in_gold:
                # Reported a field the excerpt's power analysis does not state.
                findings.append({
                    "category": "field_wrong",
                    "anchor": {"field": f},
                    "evidence": str(pred_fields[f]),
                    "correct_value": None,
                })
        if n_gold == 0 and n_pred == 0:
            field_f1 = 1.0  # no fields to extract, none invented -- perfect.
        else:
            precision = correct / n_pred if n_pred > 0 else (1.0 if n_gold == 0 else 0.0)
            recall = correct / n_gold if n_gold > 0 else (1.0 if n_pred == 0 else 0.0)
            field_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    else:
        # Not applicable: follows the detection call (v4). A power or an effect size given
        # for an excerpt with no power analysis can only be invented: those are quantities
        # of a power analysis, and the excerpt has none (v6, d-9496e8). What such an excerpt
        # can state (its test, alpha, sample, software) is not graded: the key does not
        # carry the excerpt's text to check it against.
        invented = [f for f in PA_ONLY_FIELDS if f in pred_fields]
        for f in invented:
            findings.append({
                "category": "field_wrong",
                "anchor": {"field": f},
                "evidence": str(pred_fields[f]),
                "correct_value": None,
            })
        field_f1 = 0.0 if invented else detection

    accuracy = (detection + kind_score + field_f1) / 3.0
    composite = accuracy
    brier = (conf - detection) ** 2 if conf is not None else None

    return {
        "primary": composite,
        "breakdown": {
            "detection": detection,
            "kind": kind_score,
            "field_f1": field_f1,
            "brier": brier,
            "accuracy": accuracy,
            "composite": composite,
            "n_gold_fields": n_gold,
            "n_pred_fields": n_pred,
            "n_fields_correct": correct,
        },
        "findings": findings,
    }
