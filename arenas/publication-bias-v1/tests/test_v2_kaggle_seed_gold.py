"""The private split's gold for TWO seeds: the site seed and the Kaggle-only seed (2026-11-08).

Owner 2026-11-08 wrote a Kaggle-only private seed for publication-bias v2. Private task ids
carry nothing of the seed, so the site-seed and Kaggle-seed tasks share ids; their gold lives
in two files under _held_out/ (_r_gold.json, _r_gold.kaggle.json) and the generator picks,
per task, the entry whose input_sha256 matches the dataset it just drew. Before this, a
Kaggle-seed export found the site gold under the same id and refused (different dataset), so
the Kaggle-only seed could not be used at all.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ARENA_DIR = Path(__file__).resolve().parents[1]


def _load(mod_name, path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


generator = _load("_pubbias_kseed_generator", ARENA_DIR / "generator.py")

SEED_SITE, SEED_KAGGLE = 1234567890, 987654321098765432  # test seeds, not the real ones


def _gold_for(seed, marker):
    envs = list(generator._generate_v2("v2", seed, "private", require_gold=False))
    gold = {"_meta": {"marker": marker}}
    for e in envs:
        gold[e["task_id"]] = {"input_sha256": generator.v2_input_sha256(e["input"]["studies"]),
                              "gold_stats": dict(_GOOD, marker=marker)}  # complete, so it passes _check_gold_stats
    return gold


@pytest.fixture
def two_golds(tmp_path, monkeypatch):
    site, kaggle = tmp_path / "_r_gold.json", tmp_path / "_r_gold.kaggle.json"
    site.write_text(json.dumps(_gold_for(SEED_SITE, "site")), encoding="utf-8")
    kaggle.write_text(json.dumps(_gold_for(SEED_KAGGLE, "kaggle")), encoding="utf-8")
    monkeypatch.setattr(generator, "_v2_gold_path", lambda v, s: site)
    monkeypatch.setattr(generator, "_v2_kaggle_gold_path", lambda v: kaggle)
    return site, kaggle


def test_the_two_seeds_share_task_ids():
    a = [e["task_id"] for e in generator._generate_v2("v2", SEED_SITE, "private", require_gold=False)]
    b = [e["task_id"] for e in generator._generate_v2("v2", SEED_KAGGLE, "private", require_gold=False)]
    assert a == b and len(a) == 12


@pytest.mark.parametrize("seed,marker", [(SEED_SITE, "site"), (SEED_KAGGLE, "kaggle")])
def test_each_seed_is_served_its_own_gold(two_golds, seed, marker):
    envs = list(generator.generate("v2", seed, split="private"))
    assert len(envs) == 12
    for e in envs:
        gt = generator.ground_truth(e["task_id"])
        assert gt["gold_stats"]["marker"] == marker
        assert gt["input_sha256"] == generator.v2_input_sha256(e["input"]["studies"])


def test_a_third_seed_matches_neither_file_and_fails_loudly(two_golds):
    with pytest.raises(ValueError, match="different dataset"):
        list(generator.generate("v2", 555, split="private"))


def test_without_the_kaggle_file_the_kaggle_seed_fails_loudly(two_golds, tmp_path, monkeypatch):
    monkeypatch.setattr(generator, "_v2_kaggle_gold_path", lambda v: tmp_path / "absent.json")
    with pytest.raises(ValueError, match="different dataset"):
        list(generator.generate("v2", SEED_KAGGLE, split="private"))
    assert len(list(generator.generate("v2", SEED_SITE, split="private"))) == 12


def test_the_revealed_split_never_reads_the_kaggle_file(tmp_path, monkeypatch):
    poison = tmp_path / "_r_gold.kaggle.json"
    poison.write_text("not json", encoding="utf-8")
    monkeypatch.setattr(generator, "_v2_kaggle_gold_path", lambda v: poison)
    assert len(list(generator.generate("v2", 0, split="revealed"))) == 12


# --------------------------------------------------------------------------- #
# d-4ec8c3: private RoBMA stability is published as aggregates only.
# --------------------------------------------------------------------------- #
build_gold = _load("_pubbias_kseed_build_gold", ARENA_DIR / "tools" / "build_gold_v2.py")
BANDS = {"bf_bias": 0.05, "mu": 0.01}


def _fake(n=3):
    gold = {f"pubbias2-t{i}-0-private": {"bf_bias": 3.0 + i * 0.731, "mu": 0.2 + i * 0.0137} for i in range(n)}
    refits = {}
    for t, g in gold.items():
        refits[(t, 1)] = {"bf_bias": g["bf_bias"] * 1.01, "mu": g["mu"] + 0.002}
        refits[(t, 2)] = {"bf_bias": g["bf_bias"] * 0.99, "mu": g["mu"] - 0.004}
    return gold, refits


def test_private_stability_names_no_task_and_no_value():
    gold, refits = _fake()
    agg = build_gold.private_stability_aggregate(gold, refits, BANDS)
    text = json.dumps(agg)
    assert "pubbias2" not in text and "private" not in text
    for g in gold.values():
        for v in g.values():
            assert repr(round(v, 4)) not in text
    assert agg["n_datasets"] == 3 and agg["n_refits"] == 6 and agg["refit_seeds"] == [1, 2]
    assert agg["within_band"] is True
    assert agg["abs_delta_mu"]["max"] == pytest.approx(0.004)


def test_private_stability_counts_refits_outside_the_band():
    gold, refits = _fake()
    t = next(iter(gold))
    refits[(t, 2)] = {"bf_bias": gold[t]["bf_bias"] * 1.2, "mu": gold[t]["mu"]}
    agg = build_gold.private_stability_aggregate(gold, refits, BANDS)
    assert agg["within_band"] is False and agg["abs_delta_ln_bf_bias"]["refits_outside_band"] == 1


def test_private_stability_refuses_a_dataset_without_a_refit():
    gold, refits = _fake()
    refits = {k: v for k, v in refits.items() if k[0] != next(iter(gold))}
    with pytest.raises(SystemExit, match="every held-out dataset"):
        build_gold.private_stability_aggregate(gold, refits, BANDS)


def test_the_builder_refuses_kaggle_source_on_the_revealed_split_before_running_r():
    with pytest.raises(SystemExit, match="private split only"):
        build_gold.main(["--split", "revealed", "--seed-source", "kaggle"])


# Sonnet 5.5 (final readiness consult 2026-11-09): gold statistics were cached as they stood,
# so a null raised inside the scorer, a NaN scored NaN (Kaggle refuses it) and a bf_bias <= 0
# raised on log(). Every model would score 0 or NaN on that task with no failing check.
_GOOD = {"egger": {"p": 0.2}, "begg": {"tau": 0.1, "p": 0.3}, "trimfill": {"k0": 2, "estimate": 0.3},
         "pet": {"estimate": 0.2}, "peese": {"estimate": 0.25}, "three_psm": {"estimate": 0.3, "lrt_p": 0.4},
         "robma": {"bf_bias": 1.5, "mu": 0.2}}


def test_complete_finite_gold_is_accepted():
    generator._check_gold_stats("t", _GOOD)


@pytest.mark.parametrize("method,stat,value", [
    ("egger", "p", None), ("pet", "estimate", float("nan")), ("robma", "bf_bias", 0.0),
    ("robma", "bf_bias", -1.0), ("trimfill", "k0", 1.5), ("begg", "tau", float("inf")), ("robma", "mu", "0.2")])
def test_incomplete_or_non_finite_gold_is_refused(method, stat, value):
    import copy
    g = copy.deepcopy(_GOOD)
    g[method][stat] = value
    with pytest.raises(ValueError, match=f"{method}.{stat}"):
        generator._check_gold_stats("t", g)


def test_a_missing_statistic_is_refused():
    import copy
    g = copy.deepcopy(_GOOD)
    del g["three_psm"]["lrt_p"]
    with pytest.raises(ValueError, match="three_psm.lrt_p"):
        generator._check_gold_stats("t", g)
