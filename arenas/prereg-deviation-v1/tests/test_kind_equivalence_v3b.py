"""Kind-label equivalence for task set v3 (owner ruling 7, 2026-12-03; d-611c85).

Class members tested: every folded pair is credited (one case each, read from the map so a new
fold is covered automatically); a pair the map keeps distinct is not credited; a label folded on
one dimension is NOT credited on another (classes are dimension-scoped); v1 gold (no selector) and
v4 gold keep their formulas; v3 gold from the generator selects v3b; the map file is consistent
(no fold lands on another dimension's catalog label, every observed pair has a verdict).
"""
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ARENA_DIR = Path(__file__).resolve().parents[1]


def _load(mod_name, filename):
    spec = importlib.util.spec_from_file_location(mod_name, ARENA_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


scorer = _load("_pd_scorer_v3b", "scorer.py")
g3 = _load("_pd_generator_v3_v3b", "generator_v3.py")
MAP = yaml.safe_load((ARENA_DIR / "kind_equivalence_v3.yaml").read_text(encoding="utf-8"))
DIM_OF = {k: d for d, k in g3.KIND.items()}


def _gold(dim, scoring="v3b"):
    g = {"dimensions": [{"dimension": dim, "deviation": True, "deviation_kind": g3.KIND[dim]},
                        {"dimension": "sample_size" if dim != "sample_size" else "data_source",
                         "deviation": False, "deviation_kind": None}]}
    if scoring:
        g["scoring"] = scoring
    return g


def _answer(dim, kind):
    other = "sample_size" if dim != "sample_size" else "data_source"
    return {"deviations": [{"dimension": dim, "deviation": True, "deviation_kind": kind, "confidence": 1.0},
                           {"dimension": other, "deviation": False, "deviation_kind": None, "confidence": 1.0}]}


FOLDED = [(gold, label) for gold, c in MAP["classes"].items() for label in c["also_credited"]]
KEPT = [(m["gold"], m["player"]) for m in MAP["observed_mismatches"] if m["verdict"] == "keep"]


@pytest.mark.parametrize("gold_kind, label", FOLDED)
def test_each_folded_label_gets_kind_credit_under_v3b(gold_kind, label):
    dim = DIM_OF[gold_kind]
    out = scorer.score(_answer(dim, label), _gold(dim))
    assert out["breakdown"]["kind_accuracy"] == 1.0 and out["primary"] == 1.0
    assert not [f for f in out["findings"] if f["category"] == "kind_mislabel"]


@pytest.mark.parametrize("gold_kind, label", KEPT)
def test_each_kept_distinct_label_gets_no_kind_credit(gold_kind, label):
    dim = DIM_OF[gold_kind]
    out = scorer.score(_answer(dim, label), _gold(dim))
    assert out["breakdown"]["kind_accuracy"] == 0.0 and out["primary"] == 0.0


def test_classes_are_dimension_scoped():
    """primary_outcome_timepoint_change names the fact on primary_outcome_timepoint only: on
    measured_variables (a different variable made primary, no timepoint change) it is wrong."""
    ok = scorer.score(_answer("primary_outcome_timepoint", "primary_outcome_timepoint_change"),
                      _gold("primary_outcome_timepoint"))
    wrong = scorer.score(_answer("measured_variables", "primary_outcome_timepoint_change"),
                         _gold("measured_variables"))
    assert ok["breakdown"]["kind_accuracy"] == 1.0
    assert wrong["breakdown"]["kind_accuracy"] == 0.0


@pytest.mark.parametrize("gold_kind, label", FOLDED)
def test_v1_gold_without_the_selector_keeps_exact_match(gold_kind, label):
    dim = DIM_OF[gold_kind]
    g = _gold(dim, scoring=None)
    assert scorer.formula_id_for(g) == scorer.FORMULA_ID
    assert scorer.score(_answer(dim, label), g)["breakdown"]["kind_accuracy"] == 0.0


def test_v4_gold_keeps_its_formula():
    g = {"instrument": scorer.INSTRUMENT_V4, "scoring": "v3b", "dimensions": []}
    assert scorer.formula_id_for(g) == scorer.FORMULA_ID_V4


def test_v3_generator_gold_selects_v3b_and_v1_and_v4_do_not():
    generator = _load("_pd_generator_v3b_sel", "generator.py")
    for ts, want in (("v3", scorer.FORMULA_ID_V3B), ("v1", scorer.FORMULA_ID), ("v4", scorer.FORMULA_ID_V4)):
        env = next(iter(generator.generate(ts, 1)))
        assert scorer.formula_id_for(generator.ground_truth(env["task_id"])) == want, ts


def test_the_map_never_folds_onto_another_dimensions_catalog_label():
    """A fold onto another dimension's catalog label would credit a different fact, except the
    one reviewed pair outcome_switch <- primary_outcome_switch (see the map's `why`)."""
    allowed = {("outcome_switch", "primary_outcome_switch")}  # one direction only (consult 2026-12-04)
    catalog = set(g3.KIND.values())
    for gold_kind, label in FOLDED:
        assert gold_kind in catalog
        if label in catalog:
            assert (gold_kind, label) in allowed, (gold_kind, label)


def test_every_observed_pair_has_a_verdict_and_folds_match_the_classes():
    folded = set(FOLDED)
    for m in MAP["observed_mismatches"]:
        assert m["verdict"] in ("fold", "keep")
        assert ((m["gold"], m["player"]) in folded) == (m["verdict"] == "fold"), m


# --- Consult 2026-12-04 (Sonnet) findings 7 and 8, each watched failing first ---------------

def test_the_two_outcome_labels_are_not_folded_both_ways():
    """Finding 8(b, d): outcome_switch was credited on primary_outcome_timepoint and
    primary_outcome_switch on measured_variables, so one label earned kind credit on both
    dimensions. d_timepoint never changes the variable, so outcome_switch is wrong there."""
    out = scorer.score(_answer("primary_outcome_timepoint", "outcome_switch"), _gold("primary_outcome_timepoint"))
    assert out["breakdown"]["kind_accuracy"] == 0.0


@pytest.mark.parametrize("label", ["measured_variables_change", "measured_variable_change"])
def test_a_label_naming_the_dimension_counts_where_a_synonym_already_does(label):
    """Finding 8(c): crediting primary_outcome_switch on measured_variables while refusing a label
    that names that dimension's own deviation was inconsistent."""
    out = scorer.score(_answer("measured_variables", label), _gold("measured_variables"))
    assert out["breakdown"]["kind_accuracy"] == 1.0


@pytest.mark.parametrize("kind", [["outcome_switch"], {"k": "outcome_switch"}, 3])
def test_a_non_string_kind_scores_instead_of_crashing(kind):
    """Finding 7: `label in frozenset` raised TypeError on a list or dict label under v3b."""
    out = scorer.score(_answer("measured_variables", kind), _gold("measured_variables"))
    assert out["breakdown"]["kind_accuracy"] == 0.0


def test_the_generator_kind_table_is_one_to_one():
    """Finding 8(e): dimension scoping rests on each catalog kind belonging to one dimension."""
    assert len(set(g3.KIND.values())) == len(g3.KIND)
    for gold_kind, c in MAP["classes"].items():
        assert DIM_OF[gold_kind] == c["dimension"], gold_kind


def test_v1_scoring_does_not_need_the_map_file(monkeypatch):
    """Finding 7: the map was read at import, so a bundle without the YAML (the Kaggle export
    copies scorer.py only) could not score v1 or v4 either."""
    monkeypatch.setattr(scorer, "_EQUIVALENCE_PATH", ARENA_DIR / "missing.yaml")
    scorer._kind_classes.cache_clear()
    try:
        out = scorer.score(_answer("measured_variables", "outcome_switch"), _gold("measured_variables", scoring=None))
        assert out["primary"] == 1.0
    finally:
        scorer._kind_classes.cache_clear()
