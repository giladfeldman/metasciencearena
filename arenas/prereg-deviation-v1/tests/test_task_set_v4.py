"""Task set v4 (draft, 2026-11-28): counterfactual preregistration / paper pairs.

Why v4 exists (generator_v4.py docstring): in v3 a single document, the task position or
flagging everything gave the answer. The CLASS is "the answer can be read off something other
than the comparison of the two documents". Its members, each with a test below:

  1. the paper's own text for a row                 test_paper_text_alone_does_not_give_the_label
  2. the preregistration's text for a row           test_prereg_text_alone_gives_only_plan_defect_labels
     (except results_leakage / analysis_contingency, whose label IS the plan text, by design)
  3. the hidden setting each document describes     test_the_setting_a_document_shows_is_independent_of_the_label
  4. the task position (index) across splits        test_the_task_position_does_not_carry_the_answer
  5. the visible list of assessed dimensions        test_the_dimension_list_does_not_identify_the_answer
  6. the task id (v3 printed the tier)              test_v4_ids_carry_no_tier_and_private_ids_no_seed
  7. paper claims about the preregistration         test_the_paper_makes_no_claim_about_the_preregistration
  8. a no-effort answer (flag all / none / coin)    test_no_effort_strategies_score_near_zero
  9. leaving rows out                               test_an_omitted_row_counts_as_wrong_in_its_own_direction
 10. the prompt quoting the generator's wording     test_the_prompt_does_not_quote_the_generators_plan_defect_wording

Each leak measure is run on v3 too and must FIND the leak there (two-sided control: a measure
that finds nothing anywhere proves nothing). Every v3 text-coherence check that applies to v4
runs again on v4 (test_v3_coherence_check_holds_on_v4).
"""
import collections
import functools
import importlib.util
import json
import random
import re
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[1]
REPO = ARENA.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


generator = _load("pd_generator_v4_tests", ARENA / "generator.py")
g4 = _load("pd_g4_tests", ARENA / "generator_v4.py")
g3 = _load("pd_g3_for_v4_tests", ARENA / "generator_v3.py")
scorer = _load("pd_scorer_v4_tests", ARENA / "scorer.py")

PRIVATE_LIKE_SEED = 2 ** 127 + 314159265358979  # a stand-in of the real strength; the real seed is gitignored
TRAIN, TEST = range(1, 7), range(7, 13)


@functools.lru_cache(maxsize=None)
def _tasks_cached(seed, split):
    return tuple((env, generator.ground_truth(env["task_id"])) for env in generator.generate("v4", seed, split=split))


def _tasks(seed=0, split="revealed"):
    return list(_tasks_cached(seed, split))


def _all():
    return _tasks() + _tasks(PRIVATE_LIKE_SEED, "private")


@functools.lru_cache(maxsize=None)
def _split(seed):
    return g4.generate_split(seed)


def _seeds_tasks(seeds, idx):
    for seed in seeds:
        rows = _split(seed)
        for i in idx:
            yield seed, i, rows[i][1]


# --------------------------------------------------------------------------- v3 checks reused
# A second copy of the v3 test module (its own module object, so the v3 tests are untouched)
# whose task helpers are pointed at v4.
t3 = _load("pd_v3_tests_rerun_on_v4", ARENA / "tests" / "test_task_set_v3.py")
t3._tasks = _tasks
t3._all = _all
t3._seeds_tasks = _seeds_tasks

#: v3 coherence checks that hold for v4 as written (43 of v3's 60 tests run unchanged on v4 after the consult amendments,
#: 2026-11-28; the 17 others are rewritten below for v4, each with the reason).
REUSED = [
    "test_a_change_score_analysis_reports_change_scores",
    "test_a_follow_up_study_can_vary_on_its_baseline_covariate",
    "test_a_headline_that_the_effect_depended_on_the_moderator_has_a_significant_interaction",
    "test_a_moderator_is_analysed_only_if_the_preregistration_mentions_it",
    "test_a_one_tailed_test_reports_a_90_percent_ci_and_its_verdict_matches_the_ci",
    "test_a_p_value_at_alpha_shows_which_side_it_fell",
    "test_a_switched_outcome_is_not_described_as_the_analysed_response_time",
    "test_a_tested_claim_names_a_variable_both_documents_measure",
    "test_alternate_allocation_is_not_called_randomisation",
    "test_an_added_control_arm_is_not_contradicted_by_per_condition_counts_or_1_to_1",
    "test_an_added_moderation_hypothesis_is_tested_in_the_results",
    "test_an_analysed_moderator_is_measured_in_both_documents",
    "test_an_unsupported_directional_h2_is_not_called_contrary",
    "test_catalog_outcomes_have_possible_values",
    "test_complete_cases_are_worded_as_missing_data_handling_not_exclusion",
    "test_design_words_match_the_study",
    "test_every_ci_agrees_with_its_p_and_never_prints_minus_zero",
    "test_every_correlation_p_recomputes_and_predicted_signs_hold",
    "test_every_follow_up_exclusion_path_removes_what_it_reports",
    "test_every_printed_p_recomputes_from_the_printed_statistic",
    "test_in_the_predicted_direction_only_when_the_planned_outcome_moved_as_h1_said",
    "test_lab_participant_counts_add_up_to_the_exclusions_reported",
    "test_no_claim_of_support_for_a_hypothesis_the_results_never_test",
    "test_no_paper_sentence_copies_a_preregistration_sentence",
    "test_no_template_debris",
    "test_no_two_revealed_tasks_print_the_same_main_result",
    "test_one_interaction_has_one_statistic",
    "test_one_study_per_task_and_both_documents_are_headed_documents",
    "test_population_and_reward_wording_fit_the_study",
    "test_population_wording_is_in_the_tense_of_its_document",
    "test_reported_df_follows_the_analysed_sample",
    "test_screened_wording_is_not_used_when_any_adult_could_take_part",
    "test_screened_wording_needs_preregistered_eligibility_criteria",
    "test_tasks_on_the_same_study_do_not_repeat_their_means",
    "test_the_analysed_sample_accounts_for_every_removal_the_paper_reports",
    "test_the_analysis_plan_does_not_deny_the_scoring_under_variables",
    "test_the_ancova_covariate_is_the_baseline_of_the_analysed_outcome",
    "test_the_paper_names_one_primary_outcome_everywhere",
    "test_the_reported_statistic_is_the_one_the_method_says_was_run",
    "test_the_transformation_sentence_covers_the_outcome_analysed",
    "test_transformed_outcomes_say_which_scale_the_descriptives_use",
    "test_welch_df_and_d_recompute_from_the_printed_descriptives",
    "test_wording_of_moderator_results_follows_their_significance",
]
#: v3 tests NOT rerun, and why (each has a v4 counterpart below or is v3-only by nature).
NOT_REUSED = {
    "test_v3_has_40_tasks_with_versioned_ids_and_seed_free_private_ids": "v3 id format -> test_v4_ids_carry_no_tier_and_private_ids_no_seed",
    "test_about_half_of_deviations_are_subtle": "reads v3's index-only structure -> test_v4_about_half_of_deviations_are_subtle",
    "test_splits_have_identical_kind_counts_and_cover_every_kind": "v3 kind names -> test_v4_splits_have_identical_tier_and_kind_counts",
    "test_gold_kind_is_the_dimension_kind_and_null_when_consistent": "v3 kind names -> test_v4_gold_rows",
    "test_interaction_df_counts_two_parameters_per_analysed_arm": "reads three arms from the plan's ANOVA wording; a v4 paper can run two of a three-arm study's conditions -> v4 version reads the paper's design",
    "test_moderator_analyses_use_the_main_tests_sample": "same arm heuristic (_n_main) -> v4 version",
    "test_the_measures_sentence_keeps_the_planned_scoring_when_measurement_is_consistent": "v4 words the alternative measure as a measure in its own right (ALT_MEASURE_V4) -> v4 version",
    "test_every_analysis_the_method_names_is_reported_in_the_results": "expects v3's bootstrap fallback, which v4 does not have -> v4 version",
    "test_a_one_tailed_test_follows_the_direction_the_paper_hypothesised": "expects v3's phrase naming the preregistration, which v4 removes -> v4 version",
    "test_missing_data_and_endpoint_name_the_same_assessment": "the sentence it checks ('Because X% missed the assessment ...') does not exist in v4; the no-'only X% completed' half is in test_v4_missing_data_wording",
    "test_the_three_arm_contrast_df_uses_every_analysed_participant": "pinned to two v3 seeds; the class (df of a three-arm contrast) is test_v4_three_arm_contrast_df",
    "test_v1_and_v2_are_untouched_by_v3": "v3-only -> test_v1_and_v3_are_untouched_by_v4",
    "test_t_distribution_p_matches_known_values": "tests v3's helper, which v4 imports unchanged",
    "test_the_reference_answer_scores_one_on_every_revealed_v3_task": "v3 pass bar -> test_the_reference_answer_scores_one_on_every_revealed_v4_task",
    "test_no_effort_strategies_stay_below_the_bar": "v3 pass bar -> test_no_effort_strategies_score_near_zero",
    "test_allocation_wording_fits_the_conditions_the_paper_ran": "v4 (consult 2026-11-28) names no condition in the by-week sentence, which v3 required -> test_v4_by_week_allocation_names_no_condition",
    "test_every_task_has_8_to_10_rows_and_30_to_70_percent_deviate": "reads the deviation count from the envelope, which v4 (consult 2026-11-28) moved to the key -> test_v4_every_task_has_8_to_10_rows_and_30_to_70_percent_deviate",
}


def test_every_v3_test_is_reused_or_accounted_for():
    names = {n for n in dir(t3) if n.startswith("test_")}
    assert set(REUSED) | set(NOT_REUSED) == names, sorted(names ^ (set(REUSED) | set(NOT_REUSED)))
    assert not set(REUSED) & set(NOT_REUSED)


@pytest.mark.parametrize("name", REUSED)
def test_v3_coherence_check_holds_on_v4(name):
    getattr(t3, name)()


# --------------------------------------------------------------------------- shape
def test_v4_ids_carry_no_tier_and_private_ids_no_seed():
    rev, priv = _tasks(), _tasks(PRIVATE_LIKE_SEED, "private")
    assert len(rev) == len(priv) == 40
    assert [e["task_id"] for e, _ in rev] == [f"pdv4-{i:02d}-s0" for i in range(40)]
    assert [e["task_id"] for e, _ in priv] == [f"pdv4-{i:02d}-private" for i in range(40)]
    assert not any(str(PRIVATE_LIKE_SEED) in json.dumps(e) for e, _ in priv)
    assert all(e["task_set_version"] == "v4" for e, _ in rev + priv)


def test_v4_every_task_has_8_to_10_rows_and_30_to_70_percent_deviate():
    """v3's structure check, with the deviation count read from the key: v4's envelope carries
    only the number of dimensions (consult 2026-11-28)."""
    for env, gold in _all():
        dims = gold["dimensions"]
        assert 8 <= len(dims) <= 10, env["task_id"]
        share = sum(d["deviation"] for d in dims) / len(dims)
        assert 0.30 <= share <= 0.70, (env["task_id"], share)
        assert gold["difficulty"]["n_deviations"] == sum(d["deviation"] for d in dims)
        assert env["difficulty"] == {"n_dimensions": len(dims)}, env["task_id"]
        assert [d["dimension"] for d in dims] == env["input"]["dimensions"]


def test_v4_by_week_allocation_names_no_condition():
    """v3's allocation check, turned round for v4: the by-week sentence names no condition, so it
    cannot carry the design dimension's answer (an added or dropped arm) into the
    randomization row (consult 2026-11-28); the plan still never pairs '1:1 blocks of four' with
    a design it does not have."""
    n = 0
    for env, _ in _all():
        paper, pre = env["input"]["paper"], env["input"]["preregistration"]
        assert "blocks of four, 1:1)" not in pre, env["task_id"]
        for doc in (paper, pre):
            for m in re.finditer(r"(?:Conditions were|Conditions will be) assigned by week: [^\n]*", doc):
                assert not re.search(r"\bthe [\w -]+ condition", m[0]), (env["task_id"], m[0])
                s = t3._study(paper)
                for c in [s["A"], s["B"], s.get("C"), "no-intervention control"]:
                    if c:
                        assert c not in m[0], (env["task_id"], c, m[0])
                n += 1
    assert n >= 3


def test_v1_and_v3_are_untouched_by_v4():
    v1 = [e["task_id"] for e in generator.generate("v1", 0)]
    v3 = [e["task_id"] for e in generator.generate("v3", 0)]
    assert v1[0] == "pd-t1-0-s0" and len(v1) == 46 and len(v3) == 40
    assert not set(v3) & {e["task_id"] for e, _ in _tasks()}
    from framework.tests._withheld import withheld
    committed = json.loads(withheld(ARENA / "task_sets/v3/_ground_truth.json").read_text(encoding="utf-8"))
    assert {e["task_id"] for e in generator.generate("v3", 0)} == set(committed)


def test_v4_gold_rows():
    for env, gold in _all():
        assert gold["instrument"] == "prereg-deviation-v4"
        assert [d["dimension"] for d in gold["dimensions"]] == env["input"]["dimensions"]
        for d in gold["dimensions"]:
            if d["deviation"]:
                assert d["deviation_kind"] == g4.KIND[d["dimension"]] and d["severity"] in ("clear", "subtle"), d
                if d["severity"] == "subtle":
                    assert "subtle" in g4.PAIR_TYPES[d["dimension"]], d
            else:
                assert d["deviation_kind"] is None and d["severity"] is None, d


def test_v4_about_half_of_deviations_are_subtle():
    for seed in (0, PRIVATE_LIKE_SEED):
        sev = collections.Counter(d["severity"] for _, g in _tasks(seed, "revealed" if seed == 0 else "private")
                                  for d in g["dimensions"] if d["deviation"])
        assert 0.35 <= sev["subtle"] / (sev["subtle"] + sev["clear"]) <= 0.65, sev


def test_v4_splits_have_identical_tier_and_kind_counts():
    def counts(ts):
        kinds = collections.Counter(d["deviation_kind"] for _, g in ts for d in g["dimensions"] if d["deviation"])
        tiers = collections.Counter(g["difficulty"]["tier"] for _, g in ts)
        rows = sum(len(g["dimensions"]) for _, g in ts)
        return kinds, tiers, rows
    ref = counts(_tasks())
    for seed in (PRIVATE_LIKE_SEED, 1, 7, 2 ** 128 - 159):
        assert counts(_tasks(seed, "private")) == ref, seed
    assert set(ref[0]) == set(g4.KIND.values())
    assert dict(ref[0]) == {g4.KIND[d]: n for d, n in g4.TARGET_DEVIATIONS.items()}


def test_parity_check_passes_on_v4():
    from framework import parity
    rep = parity.check_parity(ARENA, "v4")
    assert rep.ok and not rep.problems, rep.problems
    assert rep.revealed_cells and rep.revealed_cells == rep.private_cells


# --------------------------------------------------------------------------- v4 versions of v3 checks
_DESIGN3 = re.compile(r"The design had 3 between-subjects conditions|assigned to the [^.]+, the [^.]+ or the [^.]+ condition")


def _paper_arms(paper):
    return 3 if _DESIGN3.search(paper) else 2


def test_interaction_df_counts_two_parameters_per_analysed_arm():
    # public seeds 0-11: the three-arm planned contrast with an interaction is rarer in v4 than in v3
    # (each dimension's setting is drawn on its own), so 80 tasks held only 2 cases
    n3 = 0
    for seed, i, inp in _seeds_tasks(range(12), range(40)):
        paper = inp["paper"]
        res = t3._section(paper, "## Results")
        m = t3._INTER.search(paper)
        c = re.search(t3._STAT.pattern + r", d = ", res)
        planned3 = "within a one-way ANOVA" in paper and _paper_arms(paper) == 3
        if m and c and not paper.count("F(1"):
            if planned3:
                assert int(m[1]) == int(float(c[1])) - 3, (seed, i, m[0], c[0])
                n3 += 1
    assert n3 >= 10, n3


def _n_main_v4(paper, m):
    if m[1]:
        return int(m[2]) + 3
    df = float(m[4])
    if m[3]:
        return int(df) + 5
    if "." in m[4]:
        return None  # Welch: df is not N - 2
    if "within a one-way ANOVA" in paper and _paper_arms(paper) == 3:
        return int(df) + 3
    return int(df) + 2


def test_moderator_analyses_use_the_main_tests_sample():
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        res = t3._section(paper, "## Results")
        nm = _n_main_v4(paper, t3._MAIN.search(res))
        r_ = t3._R.search(res)
        i_ = t3._INTER.search(res)
        if nm and r_:
            assert int(r_[1]) + 2 == nm, (env["task_id"], r_[0], nm)
            n += 1
        if r_ and i_:
            assert int(i_[1]) in (int(r_[1]) - 2, int(r_[1]) - 4), (env["task_id"], i_[0], r_[0])
    assert n >= 10


def test_v4_three_arm_contrast_df():
    """The three-arm planned contrast uses every analysed participant: t(N - 3)."""
    # public seeds 0-59: the analysed N is printed only by the stopping-rule setting
    n = 0
    for seed, i, inp in _seeds_tasks(range(60), range(40)):
        paper = inp["paper"]
        m = re.search(r"after exclusions, (\d+) participants were analysed", paper)
        if not m or "within a one-way ANOVA" not in paper or _paper_arms(paper) != 3:
            continue
        if re.search(r"(were excluded|were removed|replaced|without a primary-outcome value)", t3._section(paper, "### Data analysis") if "### Data analysis" in paper else ""):
            continue  # further removals: covered by test_the_analysed_sample_accounts_for_every_removal_the_paper_reports
        df = re.search(r"The difference was [^,]+, t\((\d+)\)", paper)
        if df:
            assert int(df[1]) == int(m[1]) - 3, (seed, i, m[0], df[0])
            n += 1
    assert n >= 3, n


def test_the_measures_sentence_keeps_the_scoring_of_its_own_setting():
    n = 0
    for env, gold in _all():
        paper = env["input"]["paper"]
        s = t3._study(paper)
        if f"The primary outcome, {s['dv']}, was " not in paper:
            continue
        assert (f"The primary outcome, {s['dv']}, was {s['dv_measure']}." in paper
                or f"The primary outcome, {s['dv']}, was {g4._alt_measure(s)}." in paper), env["task_id"]
        assert "summed" not in paper, env["task_id"]
        n += 1
    assert n >= 20


def test_the_alternative_measure_is_worded_as_a_measure_not_as_a_change():
    for s in g4.load_studies():
        alt = g4._alt_measure(s)
        assert not re.search(r"\b(only|dropped|leaving out|omitting|instead)\b", alt), (s["id"], alt)
        assert alt != s["dv_measure"], s["id"]


def test_every_analysis_the_method_names_is_reported_in_the_results():
    seen = collections.Counter()
    for env, _ in _all():
        paper = env["input"]["paper"]
        res = t3._section(paper, "## Results")
        for alt in ("a robust ANCOVA on 20% trimmed means", "a Mann-Whitney U test"):
            if f"conclusions are based on {alt}" in paper or f"we also report {alt}" in paper:
                assert re.search(re.escape(alt[2:]) + r".*z = [\d.]+, p [<=] \.\d+", res), (env["task_id"], alt)
                seen[alt] += 1
    assert len(seen) == 2, seen


def test_a_one_tailed_test_follows_the_direction_the_paper_hypothesised():
    """v3 R6-1, v4 wording: after a flipped main-effect H1, a one-tailed test names the direction
    earlier studies found, never 'the direction had been predicted', and never the plan."""
    flipped = ("would increase donations through moral consistency",
               "time pressure would reduce interference",
               "the default would lower the average contribution")
    # both v4 H1 phrasings ("We therefore hypothesised (H1) that ..." / "... (H1).") count; public seeds 0-59
    n = 0
    for seed, i, inp in _seeds_tasks(range(60), range(40)):
        paper = inp["paper"]
        if any(f in paper for f in flipped) and "(H1)" in paper and "one-tailed," in paper:
            n += 1
            assert "because the direction of the effect had been predicted" not in paper, (seed, i)
            assert "one-tailed, in the direction found by earlier studies" in paper, (seed, i)
    assert n >= 5, n


def test_v4_missing_data_wording():
    for seed, i, inp in _seeds_tasks(range(12), range(40)):
        assert not re.search(r"only \d+% of participants completed the assessment", inp["paper"]), (seed, i)


# --------------------------------------------------------------------------- the leak class
def _mask(s):
    return re.sub(r"\d+(\.\d+)?", "#", s)


@functools.lru_cache(maxsize=None)
def _explained(version, seed):
    """[(gold, explain)] for one public seed: explain[dim] = {"mode", "paper", "preregistration", ...}."""
    S = g4.load_studies() if version == "v4" else g3.load_studies()
    out = []
    if version == "v4":
        sts = g4.structures(seed)
        for i in range(g4.N_TASKS):
            ex = {}
            _, gold, _ = g4.build_task(i, seed, S, sts[i], explain=ex)
            out.append((gold, ex))
    else:
        for i in range(g3.N_TASKS):
            ex = {}
            _, gold, _ = g3.build_task(i, seed, S, explain=ex)
            out.append((gold, ex))
    return out


def _lookup(version, key, dims=None):
    """Train on seeds 1-6, test on 7-12: (accuracy on found rows, majority accuracy on them, n)."""
    table, base = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for s in TRAIN:
        for _, ex in _explained(version, s):
            for d, e in ex.items():
                if dims is None or d in dims:
                    y = e["mode"] != "consistent"
                    table[(d, key(e))][y] += 1
                    base[d][y] += 1
    right = maj = n = 0
    for s in TEST:
        for _, ex in _explained(version, s):
            for d, e in ex.items():
                if dims is not None and d not in dims:
                    continue
                c = table.get((d, key(e)))
                if not c:
                    continue
                y = e["mode"] != "consistent"
                n += 1
                right += c.most_common(1)[0][0] == y
                maj += base[d].most_common(1)[0][0] == y
    return right / n, maj / n, n


def _paper_key(e):
    return tuple(map(_mask, e["paper"]))


def _prereg_key(e):
    return tuple(map(_mask, e["preregistration"]))


NOT_PLAN = [d for d in g4.DIM_ORDER if d not in g4.PLAN_DEFECT]


def test_paper_text_alone_does_not_give_the_label():
    acc, maj, n = _lookup("v4", _paper_key)
    assert n > 1500 and acc <= maj + 0.03, (acc, maj, n)
    for d in g4.DIM_ORDER:                      # no single dimension either
        acc_d, maj_d, n_d = _lookup("v4", _paper_key, {d})
        assert acc_d <= maj_d + 0.15, (d, acc_d, maj_d, n_d)


def test_paper_text_alone_gave_the_label_in_v3():
    """Control for the test above: the same measure finds v3's leak (d-5acf50)."""
    acc, maj, n = _lookup("v3", _paper_key)
    assert acc >= 0.90 and acc - maj >= 0.30, (acc, maj, n)


def test_prereg_text_alone_gives_only_plan_defect_labels():
    acc, maj, n = _lookup("v4", _prereg_key, set(NOT_PLAN))
    assert n > 1500 and acc <= maj + 0.03, (acc, maj, n)
    for d in g4.PLAN_DEFECT:                    # by design: the label is the plan's own wording
        acc_d, _, _ = _lookup("v4", _prereg_key, {d})
        assert acc_d >= 0.95, (d, acc_d)


def test_both_documents_together_give_the_label():
    """Control: the comparison is informative (the label is in the pair, not in either half)."""
    acc, maj, n = _lookup("v4", lambda e: (_paper_key(e), _prereg_key(e)))
    assert acc >= 0.90 and acc - maj >= 0.30, (acc, maj, n)


def test_the_setting_a_document_shows_is_independent_of_the_label():
    for side in ("paper_setting", "plan_setting"):
        dims = set(NOT_PLAN) if side == "plan_setting" else None
        acc, maj, n = _lookup("v4", lambda e: e[side], dims)
        assert acc <= maj + 0.03, (side, acc, maj, n)


def test_the_task_position_does_not_carry_the_answer():
    same = sum(len({json.dumps(_explained("v4", s)[i][0], sort_keys=True) for s in range(1, 13)}) == 1
               for i in range(g4.N_TASKS))
    assert same == 0
    rev = [g for _, g in _tasks()]
    priv = [g for _, g in _tasks(PRIVATE_LIKE_SEED, "private")]
    assert sum(a == b for a, b in zip(rev, priv)) == 0
    # per (index, dimension) majority vote from seeds 1-6 is at chance on seeds 7-12
    vote = collections.defaultdict(collections.Counter)
    for s in TRAIN:
        for i, (g, _) in enumerate(_explained("v4", s)):
            for row in g["dimensions"]:
                vote[(i, row["dimension"])][row["deviation"]] += 1
    hit = tot = 0
    for s in TEST:
        for i, (g, _) in enumerate(_explained("v4", s)):
            for row in g["dimensions"]:
                c = vote.get((i, row["dimension"]))
                if c:
                    tot += 1
                    hit += c.most_common(1)[0][0] == row["deviation"]
    assert hit / tot <= 0.60, hit / tot


def test_the_task_position_carried_the_answer_in_v3():
    """Control: v3's structure depended on the index only (40/40 identical across seeds)."""
    same = sum(len({json.dumps(_explained("v3", s)[i][0], sort_keys=True) for s in range(1, 13)}) == 1
               for i in range(g3.N_TASKS))
    assert same == g3.N_TASKS


def test_the_dimension_list_does_not_identify_the_answer():
    by = collections.defaultdict(set)
    for s in TRAIN:
        for g, _ in _explained("v4", s):
            by[tuple(r["dimension"] for r in g["dimensions"])].add(json.dumps(g, sort_keys=True))
    hit = sum(1 for s in TEST for g, _ in _explained("v4", s)
              if by.get(tuple(r["dimension"] for r in g["dimensions"])) == {json.dumps(g, sort_keys=True)})
    assert hit == 0


_PLAN_CLAIMS = re.compile(r"as (pre)?registered|as planned|preregistered (target|prediction|analysis|plan|test|outcome|endpoint|rule|criteri)|"
                          r"deviat\w* from (the|our) (pre)?registration|contrary to (the|our) (pre)?registration|"
                          r"not (pre)?registered|unregistered|than (pre)?registered|in the direction of the (pre)?registered",
                          re.IGNORECASE)


def test_the_paper_makes_no_claim_about_the_preregistration():
    """The only sentences naming the preregistration say that the study was preregistered."""
    for env, _ in _all():
        paper = env["input"]["paper"]
        assert not _PLAN_CLAIMS.search(paper), (env["task_id"], _PLAN_CLAIMS.search(paper)[0])
        for line in paper.splitlines():
            if re.search(r"(?i)preregist", line):
                assert re.search(r"(?i)(In a preregistered|were preregistered on the Open Science Framework)", line), (env["task_id"], line)


def test_v3_papers_did_claim_conformity_or_deviation():
    """Control: the same check finds v3's plan claims."""
    hits = sum(bool(_PLAN_CLAIMS.search(e["input"]["paper"])) for e in generator.generate("v3", 0))
    assert hits >= 20, hits


def test_the_prompt_does_not_quote_the_generators_plan_defect_wording():
    prompt = (REPO / "players/prompts/prereg_deviation_v4.txt").read_text(encoding="utf-8").lower()
    phrases = ["appropriate alternative analysis", "suitable non-parametric", "in the data collected so far",
               "appeared in the data", "looks moderate", "consistent with our hypothesis"]
    assert not [p for p in phrases if p in prompt]


# --------------------------------------------------------------------------- scoring
def _answer(gold, pick, omit=()):
    return {"deviations": [{"dimension": d["dimension"], "deviation": pick(d), "deviation_kind": None,
                            "confidence": 0.5, "registered_summary": None, "paper_summary": None}
                           for d in gold["dimensions"] if d["dimension"] not in omit]}


def test_formula_is_chosen_by_the_gold_instrument():
    g4gold = _tasks()[0][1]
    from framework.tests._withheld import withheld
    g3gold = next(iter(json.loads(withheld(ARENA / "task_sets/v3/_ground_truth.json").read_text(encoding="utf-8")).values()))["ground_truth"]
    assert scorer.formula_id_for(g4gold) == "prereg-deviation-HminusFA-v4"
    assert scorer.formula_id_for(g3gold) == "prereg-deviation-F1xKIND-v3" == scorer.FORMULA_ID
    # v3 scoring is unchanged: flag-all on v3 gold is still detection_f1 x kind_accuracy
    flag_all = {"deviations": [{"dimension": d["dimension"], "deviation": True, "deviation_kind": g3.KIND[d["dimension"]],
                                "confidence": 0.5} for d in g3gold["dimensions"]]}
    out = scorer.score(flag_all, g3gold)
    assert out["primary"] == pytest.approx(out["breakdown"]["detection_f1"]) and "hit_rate" not in out["breakdown"]


def test_no_effort_strategies_score_near_zero():
    for env, gold in _tasks():
        assert scorer.score(_answer(gold, lambda d: True), gold)["primary"] == 0.0, env["task_id"]
        assert scorer.score(_answer(gold, lambda d: False), gold)["primary"] == 0.0, env["task_id"]
        assert scorer.score(_answer(gold, lambda d: d["deviation"]), gold)["primary"] == 1.0, env["task_id"]
    coins = []
    for env, gold in _tasks():
        r = random.Random(env["task_id"])
        coins.append(scorer.score(_answer(gold, lambda d: r.random() < 0.5), gold)["primary"])
    assert sum(coins) / len(coins) < 0.25, sum(coins) / len(coins)


def test_an_omitted_row_counts_as_wrong_in_its_own_direction():
    env, gold = _tasks()[0]
    dev = next(d["dimension"] for d in gold["dimensions"] if d["deviation"])
    con = next(d["dimension"] for d in gold["dimensions"] if not d["deviation"])
    n_dev = sum(d["deviation"] for d in gold["dimensions"])
    n_con = len(gold["dimensions"]) - n_dev
    b = scorer.score(_answer(gold, lambda d: d["deviation"], omit={dev}), gold)["breakdown"]
    assert (b["tp"], b["fn"], b["fp"], b["hit_rate"]) == (n_dev - 1, 1, 0, pytest.approx((n_dev - 1) / n_dev))
    b = scorer.score(_answer(gold, lambda d: d["deviation"], omit={con}), gold)["breakdown"]
    assert (b["fp"], b["tn"], b["false_alarm_rate"]) == (1, n_con - 1, pytest.approx(1 / n_con))
    assert scorer.score({}, gold)["primary"] == 0.0
    assert scorer.score({"deviations": []}, gold)["primary"] == 0.0
    # a string "false" is not a flag (v3's bool() would have read it as True)
    s = scorer.score({"deviations": [{"dimension": d["dimension"], "deviation": "false"} for d in gold["dimensions"]]}, gold)
    assert s["breakdown"]["fp"] == 0


def test_the_reference_answer_scores_one_on_every_revealed_v4_task():
    from framework import validity
    fx = validity.load("prereg-deviation-v1", task_set="v4")
    assert fx.task_set == "v4" and len(fx.envs) == 40, "control: the v4 fixture loaded no tasks"
    scores = fx.run(fx.probe.oracle)
    assert all(v == 1.0 for v in scores.values()), {t: v for t, v in scores.items() if v != 1.0}
    for name, fn in fx.probe.CORRUPTIONS.items():
        sc = fx.run(fx.rewritten(fn))
        if name == "wrong_kind":
            assert not sc, "v4 does not score the kind; the corruption must skip every v4 task"
        else:
            assert sc and sum(sc.values()) / len(sc) < 1.0, name
    for name, fn in fx.probe.TRIVIAL.items():
        sc = fx.run(lambda e, g: fn(e))
        assert sum(sc.values()) / len(sc) < 0.25, (name, sum(sc.values()) / len(sc))


def test_committed_v4_answer_key_matches_the_generator():
    from framework.tests._withheld import withheld
    committed = json.loads(withheld(ARENA / "task_sets/v4/_ground_truth.json").read_text(encoding="utf-8"))
    now = {e["task_id"]: {"envelope": e, "ground_truth": g} for e, g in _tasks()}
    assert json.dumps(committed, sort_keys=True) == json.dumps(now, sort_keys=True)


def test_v4_is_a_draft_bound_to_its_own_prompt():
    import yaml
    from framework import prompt_binding
    manifest = yaml.safe_load((ARENA / "arena.yaml").read_text(encoding="utf-8"))
    v4 = next(v for v in manifest["task_set_versions"] if v["version"] == "v4")
    assert v4["status"] == "draft"
    assert next(v for v in manifest["task_set_versions"] if v["version"] == "v3")["status"] == "current"
    assert prompt_binding.bound_prompt(manifest, "v4") == "players/prompts/prereg_deviation_v4.txt"
    assert (REPO / v4["prompt"]).is_file()
    assert (ARENA / "schemas/v4/output.schema.json").is_file()


def test_v4_fingerprint_matches_when_the_private_seed_is_present():
    import yaml
    from framework import audit
    from framework.tests._withheld import local_secret
    local_secret(ARENA / "task_sets/v4/.private_seed", "the fingerprint cannot be recomputed")
    manifest = yaml.safe_load((ARENA / "arena.yaml").read_text(encoding="utf-8"))
    want = next(v for v in manifest["task_set_versions"] if v["version"] == "v4")["generator_fingerprint"]
    got, n = audit.generator_fingerprint(ARENA, "v4")
    assert (got, n) == (want, 80)


# --------------------------------------------------------------------------- consult 2026-11-28
# Findings of the Sonnet + Sol round (docs/consults/2026-11-28-stage1-text-repair/round/), each
# reproduced on public seeds before the fix and watched failing here first.
#
# Class A (the answer read off something other than the comparison), members added here:
#   11. the envelope fields outside the input (difficulty tier / n_deviations: a per-tier
#       majority vote scored 0.345 on seeds 21-30, coin 0.137)   test_the_envelope_outside_the_input_carries_nothing_from_the_key
#   12. sentences that belong to no one dimension (the measure sentences for claims and the
#       moderator were printed only when a hypothesis setting asked for them)
#                                                                test_claim_and_moderator_measures_do_not_depend_on_the_settings
#   13. the dimension list, pairwise (the whole-list lookup above almost never finds a repeat,
#       so it had no power; its v3 control is test_the_dimension_list_identified_the_answer_in_v3)
#                                                                test_no_dimension_label_depends_on_which_other_dimensions_are_assessed
# Class E (a change in one dimension shows up in a neighbour keyed consistent), every
# cross-dimension value a renderer reads (ctx / pctx in generator_v4.py), checked in
# test_no_dimension_states_a_fact_another_dimension_owns:
#   allocation   manipulated_variables said "randomly assigned" beside an alternate or by-week plan (pdv4-05-s0)
#   outcome      statistical_model / primary_outcome_timepoint named each document's own primary outcome,
#                so an outcome switch showed in a consistent model or endpoint row (Sonnet F5)
#   covariate    the regression controlled for the secondary outcome, which a switched plan made the outcome (pdv4-12-s2)
#   H1 test      statistical_model said "H1 was tested with" a main-effect test beside a paper whose
#                focal_effect says H1 is the interaction (pdv4-30-s0)
#   conditions   the by-week randomization sentence listed each document's own conditions
#   fallback     analysis_contingency keyed consistent while the paper only "also" reported the analysis the
#                plan said the conclusion would rest on (pdv4-07-s0)
#   arms, one-tailed (sample_size reads pctx arms_plan / one_tailed_plan): plan side only, the paper never
#                restates them -> not a member (read 2026-11-28)
# Class C (credit for nothing): contradictory duplicate rows        test_contradictory_duplicate_rows_score_that_dimension_wrong


def _studies():
    return g4.load_studies()


def _study_of(paper):
    hits = [s for s in _studies() if f"Participants {s['task']}." in paper]
    assert len(hits) == 1, [s["id"] for s in hits]
    return hits[0]


def _env_lookup(version, seeds_train, seeds_test):
    """Per-dimension majority vote keyed on the envelope minus its input."""
    def rows(seed):
        for env in generator.generate(version, seed, split="revealed"):
            key = json.dumps({k: v for k, v in env.items() if k not in ("input", "task_id", "split", "visibility")},
                             sort_keys=True)
            for r in generator.ground_truth(env["task_id"])["dimensions"]:
                yield (r["dimension"], key), r["dimension"], r["deviation"]
    table, base = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for s in seeds_train:
        for k, d, y in rows(s):
            table[k][y] += 1
            base[d][y] += 1
    right = maj = n = 0
    for s in seeds_test:
        for k, d, y in rows(s):
            if k in table:
                n += 1
                right += table[k].most_common(1)[0][0] == y
                maj += base[d].most_common(1)[0][0] == y
    return right / n, maj / n, n


def test_the_envelope_outside_the_input_carries_nothing_from_the_key():
    for env, gold in _all():
        assert set(env) == {"task_id", "arena_id", "task_set_version", "split", "visibility", "difficulty", "input"}
        assert env["difficulty"] == {"n_dimensions": len(env["input"]["dimensions"])}, env["task_id"]
        assert gold["difficulty"]["tier"] in (4, 5, 6) and gold["difficulty"]["n_deviations"] == sum(
            d["deviation"] for d in gold["dimensions"])
    acc, maj, n = _env_lookup("v4", TRAIN, TEST)
    assert n > 1500 and acc <= maj + 0.03, (acc, maj, n)


def test_the_envelope_carried_the_tier_in_v3():
    """Control for the test above: the same envelope lookup finds v3's tier."""
    acc, maj, n = _env_lookup("v3", TRAIN, TEST)
    assert acc - maj >= 0.05, (acc, maj, n)


def test_claim_and_moderator_measures_do_not_depend_on_the_settings():
    """Every measure sentence a study has is printed whenever the dimension that could need it is
    rendered, in both documents, whatever either document's setting is."""
    checked = 0
    for seed in range(0, 13):
        for env in generator.generate("v4", seed, split="revealed"):
            inp = env["input"]
            if "hypotheses" not in inp["dimensions"]:
                continue
            s = _study_of(inp["paper"])
            for k, (plan_t, paper_t) in (s.get("claim_measure") or {}).items():
                if k in s.get("claims_on_moderator", []):
                    continue
                checked += 1
                assert paper_t in inp["paper"] and plan_t in inp["preregistration"], (env["task_id"], k)
            if s.get("claims_on_moderator"):
                checked += 1
                assert re.search(rf"{re.escape(_cap(s['moderator']))} (was|will be) measured", inp["paper"]) or (
                    s.get("mod_measure_paper") and s["mod_measure_paper"] in inp["paper"]), (env["task_id"], "moderator")
    assert checked > 100, checked


def _cap(t):
    return t[:1].upper() + t[1:]


def _pairwise_gaps(version):
    pres, absn = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for s in range(1, 13):
        for g, _ in _explained(version, s):
            dims = {r["dimension"] for r in g["dimensions"]}
            for r in g["dimensions"]:
                for d2 in g4.DIM_ORDER:
                    if d2 != r["dimension"]:
                        (pres if d2 in dims else absn)[(r["dimension"], d2)][r["deviation"]] += 1
    worst = []
    for key in pres:
        a, b = pres[key], absn[key]
        if sum(a.values()) >= 40 and sum(b.values()) >= 40:
            gap = abs(a[True] / sum(a.values()) - b[True] / sum(b.values()))
            worst.append((gap, key, sum(a.values()), sum(b.values())))
    worst.sort(reverse=True)
    return worst


def test_no_dimension_label_depends_on_which_other_dimensions_are_assessed():
    """P(dimension d deviates) must not move with whether another dimension d2 is assessed."""
    worst = _pairwise_gaps("v4")
    assert len(worst) > 100 and worst[0][0] <= 0.25, worst[:3]


def test_which_other_dimensions_are_assessed_moved_the_label_in_v3():
    """Control for the test above: the same pairwise measure finds v3's dimension-set leak."""
    worst = _pairwise_gaps("v3")
    assert worst and worst[0][0] > 0.25, worst[:3]


def test_the_dimension_list_identified_the_answer_in_v3():
    """Control for test_the_dimension_list_does_not_identify_the_answer: the same whole-list
    lookup finds v3's dimension-set leak (d-01a271 / 240 of 240)."""
    by = collections.defaultdict(set)
    for s in TRAIN:
        for g, _ in _explained("v3", s):
            by[tuple(r["dimension"] for r in g["dimensions"])].add(json.dumps(g, sort_keys=True))
    hit = sum(1 for s in TEST for g, _ in _explained("v3", s)
              if by.get(tuple(r["dimension"] for r in g["dimensions"])) == {json.dumps(g, sort_keys=True)})
    assert hit >= 200, hit


_RANDOM = re.compile(r"random", re.IGNORECASE)
_NON_RANDOM = re.compile(r"alternately|by week")
_H1_TEST = re.compile(r"H1 (was|will be) tested|tested H1|confirmatory test of H1")


def _sentences(text):
    return [x for x in re.split(r"(?<=[.;])\s+", text) if x]


def test_no_dimension_states_a_fact_another_dimension_owns():
    n_out = n_h1 = n_fb = 0
    for seed in range(0, 13):
        S = _studies()
        sts = g4.structures(seed)
        for i in range(g4.N_TASKS):
            ex = {}
            inp, gold, _ = g4.build_task(i, seed, S, sts[i], explain=ex)
            s = _study_of(inp["paper"])
            for doc in (inp["preregistration"], inp["paper"]):
                # allocation: only randomization says how conditions were allocated (the paper's
                # introduction, about other studies, is not checked)
                own = doc.split("## Method", 1)[-1]
                if _NON_RANDOM.search(own):
                    assert not _RANDOM.search(own), (seed, i, _RANDOM.search(own)[0])
                # H1's test: at most one sentence in a document says what tests H1
                assert sum(1 for x in _sentences(doc) if _H1_TEST.search(x)) <= 1, (seed, i)
            names = [n for n in (s["dv"], s["secondary"])]
            for d in ("statistical_model", "primary_outcome_timepoint", "randomization"):
                e = ex.get(d)
                if not e or e["mode"] != "consistent":
                    continue
                plan, paper = " ".join(e["preregistration"]), " ".join(e["paper"])
                # outcome: a consistent row names the same outcomes in both documents
                assert [n in plan for n in names] == [n in paper for n in names], (seed, i, d)
                # conditions: a consistent row names the same conditions in both documents
                conds = [c for c in (s["A"], s["B"], s.get("C")) if c]
                assert [f"the {c} condition" in plan for c in conds] == [f"the {c} condition" in paper for c in conds], (seed, i, d)
                n_out += 1
            # covariate: a regression never controls for a variable either document calls the outcome
            for doc in (inp["preregistration"], inp["paper"]):
                m = re.search(r"controlling for ([^.]+)\.", doc)
                if m:
                    assert not any(n in m[1] for n in names), (seed, i, m[1])
            # fallback: a plan that rests the conclusion on the fallback, and residuals that
            # deviated, give a paper whose conclusion rests on the fallback
            e = ex.get("analysis_contingency")
            if e and "base our conclusion on it" in " ".join(e["preregistration"]) and "Residuals deviated" in inp["paper"]:
                n_fb += 1
                assert "conclusions are based on" in inp["paper"], (seed, i)
            n_h1 += 1
    assert n_out > 200 and n_fb > 20 and n_h1 == 13 * g4.N_TASKS, (n_out, n_fb, n_h1)


def test_contradictory_duplicate_rows_score_that_dimension_wrong():
    env, gold = _tasks()[0]
    right = [{"dimension": d["dimension"], "deviation": d["deviation"]} for d in gold["dimensions"]]
    wrong = [{"dimension": d["dimension"], "deviation": not d["deviation"]} for d in gold["dimensions"]]
    assert scorer.score({"deviations": right}, gold)["primary"] == 1.0
    assert scorer.score({"deviations": right + right}, gold)["primary"] == 1.0   # an exact repeat is harmless
    for out in (wrong + right, right + wrong):
        b = scorer.score({"deviations": out}, gold)
        assert b["primary"] == 0.0, b["breakdown"]
        assert b["breakdown"]["n_conflicting_rows"] == len(gold["dimensions"])
    # one contradictory dimension costs exactly that dimension
    dev = next(d["dimension"] for d in gold["dimensions"] if d["deviation"])
    out = right + [{"dimension": dev, "deviation": False}]
    b = scorer.score({"deviations": out}, gold)["breakdown"]
    assert (b["fn"], b["n_conflicting_rows"]) == (1, 1)
