"""Zero-denominator components are NOT EVALUATED, never 1.0 (d-c011d5; class of d-660f28).

MECHANISM: a ratio with an empty denominator was reported as 1.0. Members here: precision
(no field claimed), recall (no gold claim), url_judgement (no availability claim to judge).
Primary is unchanged; a manuscript with no claims answered with no claims still scores 1.0
on field_f1 (a correct true negative, adjudicated d-e13da3).
"""
import importlib.util
import sys
from pathlib import Path

ARENA_DIR = Path(__file__).resolve().parents[1]


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ARENA_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


scorer = _load("_ts_scorer_k1", "scorer.py")
generator = _load("_ts_generator_k1", "generator.py")
OPEN = ("data", "code", "materials", "prereg")


def _gts():
    return [generator.ground_truth(e["task_id"]) for e in generator.generate("v1", seed=0)]


def _silent():
    out = {"confidence": 0.5}
    for f in ("coi", "funding"):
        out[f] = {"present": False, "statement": None}
    for f in ("data", "code", "materials"):
        out[f] = {"available": False, "on_request": False, "url": None}
    out["prereg"] = {"available": False, "url": None}
    return out


def _claims(gt):
    return [f for f in scorer.CLAIM_FIELDS if scorer._gold_has_claim(f, gt[f])]


def test_claiming_nothing_reports_precision_not_evaluated():
    gt = next(g for g in _gts() if _claims(g))
    s = scorer.score(_silent(), gt)
    assert s["breakdown"]["precision"] is None
    assert s["breakdown"]["recall"] == 0.0


def _no_claim_gold(fields):
    """A v1 gold with the given fields' claims removed. v1 has no such task (every task makes
    an availability claim), so the member is reached by construction: the scorer, not the
    task set, is under test."""
    import copy
    gt = copy.deepcopy(_gts()[0])
    for f in fields:
        g = gt[f]
        for k in ("present", "available", "on_request"):
            if k in g:
                g[k] = False
        for k in ("url", "statement"):
            if k in g:
                g[k] = None
    return gt


def test_no_gold_claim_reports_recall_not_evaluated():
    gt = _no_claim_gold(scorer.CLAIM_FIELDS)
    assert not _claims(gt)
    s = scorer.score(_silent(), gt)
    assert s["breakdown"]["recall"] is None
    assert s["breakdown"]["field_f1"] == 1.0   # correct true negative


def test_no_url_claim_reports_url_judgement_not_evaluated_and_primary_unchanged():
    gt = _no_claim_gold(OPEN)
    s = scorer.score(_silent(), gt)
    assert s["breakdown"]["url_judgement"] is None
    assert s["primary"] == s["breakdown"]["field_accuracy"]


def test_formula_id_bumped():
    # moved past the old ids (debt-100 r3): a pin on the spelling would fail on the next bump
    assert scorer.FORMULA_ID not in {"transparency-statements-FIELDxURLxCAL-v1", "transparency-statements-FIELDxURL-TXT-v2"}
