"""Task set v2 of p-curve-v1: the v1 tiers plus four tiers a cheap cue gets wrong (d-d7d8a2).

Prepared 2026-11-08 after the tier-3 consult (kaggle-v3-final #15): on v1 the cue "evidential
iff the significant p-values average below .025" matches the key on 99.4% of public draws.
v2 must keep every single cue in the probe at or below CUE_CEILING, while a player applying
the prompt's rule exactly still agrees with the key on every task. v1 must not change.

v2 is not yet a declared task set (arena.yaml has no draft status); these tests pin the
generator so it is ready to switch in. Switching in: add the v2 entry to arena.yaml, point
the p-curve players at players/prompts/pcurve_evidential_v2.txt, remove the probe's
DISCLOSED_LIMITS, create the v2 seeds (CHANGELOG.md, "v2 (prepared)").
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from framework import validity
from framework.paths import arenas_root
from framework import runner

ARENA = "p-curve-v1"
SEEDS = range(0, 26)
CUE_CEILING = 0.75


@pytest.fixture(scope="module")
def gen():
    return runner._import_arena_module(arenas_root() / ARENA, "generator")


@pytest.fixture(scope="module")
def v2(gen):
    return {s: [(e, gen.ground_truth(e["task_id"])) for e in gen.generate("v2", s)] for s in SEEDS}


def test_v1_is_unchanged(gen):
    """The launch tasks: ids, findings and keys for revealed seeds 0-2 hash as before the v2 code."""
    h = hashlib.sha256()
    for s in range(3):
        for e in gen.generate("v1", s):
            h.update(json.dumps([e, gen.ground_truth(e["task_id"])], sort_keys=True).encode())
    assert h.hexdigest() == "ef2ec6caa28e7aa8bb341e5fa764710702561b1adf8fb463bd928f15c173f46a"


def test_v2_has_ten_balanced_tiers(v2):
    for s, tasks in v2.items():
        by_tier = defaultdict(Counter)
        for e, g in tasks:
            assert e["task_set_version"] == "v2"
            by_tier[e["difficulty"]["tier"]][g["evidential_value"]] += 1
        assert sorted(by_tier) == list(range(1, 11))
        for tier, c in by_tier.items():
            assert c[True] == c[False], (s, tier, c)


def test_an_id_index_does_not_name_the_label(v2):
    """In v1, index 0 is always the evidential set. In v2 the order inside a tier is shuffled."""
    labels = defaultdict(set)
    for tasks in v2.values():
        for e, g in tasks:
            tier, idx = e["task_id"].split("-")[1:3]
            labels[(tier, idx)].add(g["evidential_value"])
    assert all(v == {True, False} for v in labels.values()), {k: v for k, v in labels.items() if len(v) < 2}


def test_hard_tier_sets_meet_their_construction(gen, v2):
    """Each tiers 7-10 set is what its mechanism says, measured on the findings the player sees."""
    seen = Counter()
    for tasks in v2.values():
        for e, g in tasks:
            mech = e["difficulty"].get("mechanism")
            if e["difficulty"]["tier"] < 7:
                continue
            seen[mech] += 1
            ps = [gen.two_sided_p(f) for f in e["input"]["findings"]]
            mean_p, rs = sum(ps) / len(ps), g["right_skew_p"]
            assert all(p < 0.05 for p in ps)
            if mech == "few_strong":
                assert g["evidential_value"] and rs <= 0.01 and mean_p > 0.0265
            elif mech == "moderate_many":
                assert g["evidential_value"] and rs <= 0.01 and min(ps) >= 0.0012
            elif mech == "moderate_few":
                assert not g["evidential_value"] and rs >= 0.15 and mean_p < 0.0235
            elif mech == "one_strong":
                assert not g["evidential_value"] and rs >= 0.12 and mean_p < 0.0235 and min(ps) < 0.001
            else:
                raise AssertionError(mech)
    assert set(seen) == {"few_strong", "moderate_many", "moderate_few", "one_strong"}


def test_the_prompt_rule_applied_literally_agrees_with_the_key_on_v2():
    """scipy, not the generator's code (validity_probe.literal), over 26 public draws."""
    for s in SEEDS:
        fx = validity.load(ARENA, "v2", seed=s)
        low = {t: v for t, v in fx.run(lambda e, g: fx.probe.literal(e)).items() if v < 1.0}
        assert not low, (s, low)


def test_no_single_cue_solves_v2():
    """Every cue in the probe at or below CUE_CEILING on v2 (on v1 they score 0.94-0.99)."""
    names = list(validity._load_probe(arenas_root() / ARENA).CUES)
    means = validity.cue_means(ARENA, names, SEEDS, task_set="v2")
    over = {n: round(m, 3) for n, m in means.items() if m > CUE_CEILING}
    assert not over, f"cues above {CUE_CEILING} on v2: {over} (all: { {n: round(m, 3) for n, m in means.items()} })"


def test_the_v2_prompt_differs_from_v1_only_by_the_test_decides_line_and_confidence():
    repo = Path(__file__).resolve().parents[3]
    v1 = (repo / "players/prompts/pcurve_evidential.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
    v2 = (repo / "players/prompts/pcurve_evidential_v2.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
    added = [ln for ln in v2.split("\n") if ln not in v1.split("\n")]
    assert [ln for ln in v1.split("\n") if ln not in v2.split("\n")] == []
    assert added == [
        "The shapes above are the intuition; the test decides. When your impression of the p-values "
        "and the test disagree, report what the test gives.",
        '- "confidence" is the probability, from 0 to 1, that your verdict is correct.',
    ]
