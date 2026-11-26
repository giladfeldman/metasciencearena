"""Tests for the power-reporting scorer."""
import importlib.util

import pytest
import sys
from pathlib import Path

ARENA_DIR = Path(__file__).resolve().parents[1]


def _load(mod_name, filename):
    spec = importlib.util.spec_from_file_location(mod_name, ARENA_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


scorer = _load("_power_reporting_scorer", "scorer.py")
generator = _load("_power_reporting_generator_s", "generator.py")


def _oracle_output(gt, confidence=1.0):
    """A perfect player: matches detection, kind, and every reported field."""
    return {
        "has_power_analysis": gt["has_power_analysis"],
        "kind": gt["kind"],
        "fields": dict(gt["fields"]),
        "confidence": confidence,
    }


def _first(tier, *, mistake=None, clean=False):
    """Find the first task at `tier` with the given mistake (or a clean one)."""
    for t in generator.generate("v1", seed=0):
        if t["difficulty"]["tier"] != tier:
            continue
        gt = generator.ground_truth(t["task_id"])
        if clean and not gt["mistake_kinds"]:
            return t, gt
        if mistake is not None and mistake in gt["mistake_kinds"]:
            return t, gt
        if mistake is None and not clean:
            return t, gt
    raise AssertionError(f"no task at tier {tier} (mistake={mistake}, clean={clean})")


def test_perfect_player_scores_one_on_a_mistake_bearing_task():
    # T4 headline trap: a post-hoc analysis worded as a-priori. Oracle labels it
    # posthoc (the true kind) and extracts every field.
    _, gt = _first(4, mistake="posthoc_as_apriori")
    out = _oracle_output(gt)
    s = scorer.score(out, gt)
    assert s["primary"] == 1.0
    assert s["breakdown"]["detection"] == 1.0
    assert s["breakdown"]["kind"] == 1.0
    assert s["breakdown"]["field_f1"] == 1.0
    assert s["findings"] == []


def test_perfect_player_on_false_alarm_trap_scores_one():
    # T2 includes a no-power-analysis excerpt; a clean-correct player must score 1.
    _, gt = _first(2, mistake="no_power_analysis")
    out = _oracle_output(gt)  # has_power_analysis False, no fields
    s = scorer.score(out, gt)
    assert s["primary"] == 1.0
    assert not any(f["category"] == "power_false_alarm" for f in s["findings"])


def test_false_alarm_on_no_power_excerpt_is_penalised():
    _, gt = _first(2, mistake="no_power_analysis")
    # Player wrongly claims a power analysis is present.
    out = {"has_power_analysis": True, "kind": "apriori",
           "fields": {"alpha": ".05"}, "confidence": 0.95}
    s = scorer.score(out, gt)
    assert s["breakdown"]["detection"] == 0.0
    assert any(f["category"] == "power_false_alarm" for f in s["findings"])
    assert s["primary"] < 1.0


@pytest.mark.parametrize("out", [
    {"has_power_analysis": True, "kind": None, "fields": {}, "confidence": 0.5},
    {"has_power_analysis": True, "kind": "apriori", "fields": {"alpha": ".05"}, "confidence": 0.95},
])
def test_a_false_alarm_scores_zero_like_a_miss(out):
    """v4 (2026-11-08, trivial-strategy check): v3 paid a false alarm 2/3 because kind and
    fields were 1.0 on every PA-free excerpt, so "always yes" scored 0.667 there."""
    _, gt = _first(2, mistake="no_power_analysis")
    assert scorer.score(out, gt)["primary"] == 0.0


def test_a_miss_scores_zero():
    _, gt = _first(1, clean=True)
    out = {"has_power_analysis": False, "kind": None, "fields": {}, "confidence": 0.5}
    assert scorer.score(out, gt)["primary"] == 0.0


def test_missed_power_analysis_is_penalised():
    _, gt = _first(1, clean=True)  # a real, complete power analysis
    out = {"has_power_analysis": False, "kind": None, "fields": {}, "confidence": 0.9}
    s = scorer.score(out, gt)
    assert s["breakdown"]["detection"] == 0.0
    assert any(f["category"] == "power_missed" for f in s["findings"])


def test_kind_mislabel_is_penalised_on_the_trap():
    # The headline failure: calling the post-hoc-as-a-priori excerpt "apriori".
    _, gt = _first(4, mistake="posthoc_as_apriori")
    out = _oracle_output(gt)
    out["kind"] = "apriori"  # WRONG — true kind is posthoc
    s = scorer.score(out, gt)
    assert s["breakdown"]["detection"] == 1.0
    assert s["breakdown"]["kind"] == 0.0
    assert any(f["category"] == "kind_mislabel" for f in s["findings"])
    assert s["primary"] < 1.0


def test_field_wrong_is_emitted_and_lowers_field_f1():
    _, gt = _first(1, clean=True)
    out = _oracle_output(gt)
    # Corrupt one field's value.
    a_field = next(iter(gt["fields"]))
    out["fields"][a_field] = "TOTALLY WRONG VALUE"
    s = scorer.score(out, gt)
    assert s["breakdown"]["field_f1"] < 1.0
    assert any(f["category"] == "field_wrong" for f in s["findings"])


def test_fields_are_not_graded_when_there_is_no_power_analysis():
    """v3 (2026-11-08): a no-power excerpt that names its alpha may be extracted from.

    v1 counted the excerpt's own ".05" as a hallucinated field, so a correct "no power
    analysis" call that followed the prompt's "extract the fields the text reports"
    scored 0.667 (5 of 104 stored correct calls on the revealed split).
    """
    _, gt = _first(2, mistake="no_power_analysis")
    out = {"has_power_analysis": False, "kind": None,
           "fields": {"alpha": ".05"}, "confidence": 0.5}
    s = scorer.score(out, gt)
    assert s["breakdown"]["field_f1"] == 1.0
    assert s["primary"] == 1.0


def test_a_field_inside_a_real_power_analysis_that_gold_lacks_is_field_wrong():
    _, gt = _first(1, clean=True)
    out = {"has_power_analysis": True, "kind": gt["kind"],
           "fields": dict(gt["fields"]), "confidence": 1.0}
    dropped = next(iter(gt["fields"]))
    gt = dict(gt, fields={k: v for k, v in gt["fields"].items() if k != dropped})
    s = scorer.score(out, gt)
    assert any(f["category"] == "field_wrong" for f in s["findings"])
    assert s["breakdown"]["field_f1"] < 1.0


def test_brier_punishes_confident_wrong_detection_without_touching_primary():
    _, gt = _first(1, clean=True)
    confident_wrong = {"has_power_analysis": False, "kind": None, "fields": {}, "confidence": 1.0}
    humble_wrong = dict(confident_wrong, confidence=0.0)
    a, b = scorer.score(confident_wrong, gt), scorer.score(humble_wrong, gt)
    assert a["primary"] == b["primary"]
    assert a["breakdown"]["brier"] == 1.0 and b["breakdown"]["brier"] == 0.0


def test_missing_confidence_no_longer_zeroes_a_perfect_answer():
    """v1 read a missing confidence as 0, so calibration -- and the composite -- was 0."""
    _, gt = _first(1, clean=True)
    out = {"has_power_analysis": True, "kind": gt["kind"], "fields": dict(gt["fields"])}
    s = scorer.score(out, gt)
    assert s["primary"] == 1.0 and s["breakdown"]["brier"] is None


def test_a_missing_detection_verdict_earns_no_detection_credit():
    _, gt = _first(2, mistake="no_power_analysis")
    s = scorer.score({"kind": None, "fields": {}, "confidence": 0.9}, gt)
    assert s["breakdown"]["detection"] == 0.0


import pytest  # noqa: E402


@pytest.mark.parametrize("field,gold,pred,match", [
    ("sample", "a total of 64 participants", "64", True),
    ("sample", "a total of 64 participants", "64 participants in total", True),
    ("sample", "200 participants (100 per group)", "200", True),
    ("sample", "an effective sample of 88", "86", False),
    # v5 (consult 2026-11-08, Sol): only the first number was compared, so a wrong total
    # with the right leading number, or per-group N for a total, scored as right.
    ("sample", "a total of 64 participants", "64 per group (128 total)", False),
    ("sample", "a total of 64 participants", "64 per group", False),
    ("sample", "200 participants (100 per group)", "200 participants (100 per group)", True),
    ("sample", "200 participants (100 per group)", "100 per group", False),
    ("power", ".80", "0.80", True),
    ("power", "80%", ".80", True),
    ("power", ".90", ".80", False),
    ("alpha", ".05 (two-tailed)", "0.05", True),
    ("alpha", ".05", ".01", False),
    # v5: the sign and exponent notation were dropped ("-0.05" read as .05, "5e-02" as 5).
    ("alpha", ".05", "5e-02", True),
    ("alpha", ".05", "-0.05", False),
    ("power", ".80", "-.80", False),
    ("power", ".80", "8e-1", True),
    ("test", "an independent-samples t-test", "independent samples t test", True),
    ("test", "a 2x2 between-subjects ANOVA", "2 x 2 between-subjects ANOVA", True),
    ("test", "a multiple regression with three predictors", "multiple regression", False),
    ("test", "a paired-samples t-test", "an independent-samples t-test", False),
    ("effect_size", "a medium effect (d = 0.50)", "d = 0.50", True),
    ("effect_size", "a medium effect (d = 0.50)", "0.5", True),
    ("effect_size", "an expected r = .30", "r = 0.30", True),
    ("effect_size", "an odds ratio of 1.7", "OR = 1.7", True),
    ("effect_size", "a medium effect (d = 0.50)", "r = 0.50", False),
    ("effect_size", "Cohen's d = 0.40", "d = 0.50", False),
    # v7 (Sol 6.1 consult 2026-11-09): the effect-size pair dropped the exponent, so the
    # wrong "r = 0.3e2" (r = 30) matched r = .30 and the right "r = 3.0e-1" did not.
    ("effect_size", "an expected r = .30", "r = 0.3e2", False),
    ("effect_size", "an expected r = .30", "r = 3.0e-1", True),
    ("effect_size", "Cohen's d = 0.40", "d = 4E-1", True),
    ("effect_size", "Cohen's d = 0.40", "d = 0.4e1", False),
    ("software", "the pwr package in R", "R pwr package", True),
    ("software", "the pwr package in R", "R", False),
    ("software", "G*Power 3.1", "G*Power", True),
    ("software", "G*Power", "G*Power 3.1", False),
    ("software", "PASS 2021", "G*Power", False),
])
def test_fields_are_matched_by_meaning(field, gold, pred, match):
    """v3: the prompt says "extract", not "verbatim"; both directions are pinned."""
    assert scorer._field_match(field, pred, gold) is match


def test_findings_use_object_anchors():
    """Anchors must be objects (findings.schema.json), so redaction strips cleanly."""
    _, gt = _first(1, clean=True)
    out = {"has_power_analysis": False, "kind": None, "fields": {}, "confidence": 0.8}
    s = scorer.score(out, gt)
    assert s["findings"]
    for f in s["findings"]:
        if "anchor" in f:
            assert isinstance(f["anchor"], dict)


def test_primary_in_unit_interval_across_tiers():
    for t in generator.generate("v1", seed=0):
        gt = generator.ground_truth(t["task_id"])
        s = scorer.score(_oracle_output(gt), gt)
        assert 0.0 <= s["primary"] <= 1.0
        assert s["primary"] == 1.0  # oracle is perfect everywhere


def test_a_kind_given_on_an_excerpt_with_no_power_analysis_costs_the_kind_point():
    """v5: the prompt says kind=null when has_power_analysis is false; v4 ignored it."""
    for t in generator.generate("v1", seed=0):
        gt = generator.ground_truth(t["task_id"])
        if not gt["has_power_analysis"]:
            break
    good = _oracle_output(gt)
    assert scorer.score(good, gt)["primary"] == 1.0
    bad = dict(good, kind="apriori")
    s = scorer.score(bad, gt)
    assert s["breakdown"]["kind"] == 0.0 and abs(s["primary"] - 2 / 3) < 1e-9


def test_power_or_effect_size_on_an_excerpt_with_no_power_analysis_is_invented():
    """Sol 6.1 (tier-3 consult 2026-11-08, d-9496e8): on pr-t2-0-s0 an answer that calls the excerpt
    PA-free but fills a power and an effect size scored 1.0. Those are quantities of a power
    analysis, which the excerpt does not have, so they can only be invented (v6). Fields such
    an excerpt can state (its test, alpha, sample, software) stay unpenalised."""
    for t in generator.generate("v1", seed=0):
        gt = generator.ground_truth(t["task_id"])
        if not gt["has_power_analysis"]:
            break
    good = _oracle_output(gt)
    stated = dict(good, fields={"test": "a paired-samples t-test", "alpha": ".05"})
    assert scorer.score(stated, gt)["primary"] == 1.0
    for f, v in (("power", ".80"), ("effect_size", "d = 0.50")):
        s = scorer.score(dict(good, fields={f: v}), gt)
        assert s["breakdown"]["field_f1"] == 0.0 and abs(s["primary"] - 2 / 3) < 1e-9, (f, s["primary"])
        assert any(x["category"] == "field_wrong" and x["anchor"]["field"] == f for x in s["findings"])
