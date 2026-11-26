"""Task set v3: narrative preregistration / short-paper pairs, 30-70% deviating.

Owner, 2026-11-12: v1 was "WAY too easy" and did not look like real papers. These
tests pin the properties that make v3 harder, so a later edit cannot quietly
slide back: the deviation share, the subtle share, rewording of every sentence,
one coherent study per task, statistics that recompute, and split parity.
"""
import collections
import importlib.util
import json
import math
import re
from pathlib import Path

ARENA = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pd_generator_v3_tests", ARENA / "generator.py")
generator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generator)
_spec3 = importlib.util.spec_from_file_location("pd_g3_tests", ARENA / "generator_v3.py")
g3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(g3)

PRIVATE_LIKE_SEED = 314159265358  # a stand-in: the real private seed is gitignored


def _tasks(seed=0, split="revealed"):
    out = []
    for env in generator.generate("v3", seed, split=split):
        out.append((env, generator.ground_truth(env["task_id"])))
    return out


def test_v3_has_40_tasks_with_versioned_ids_and_seed_free_private_ids():
    rev = _tasks()
    priv = _tasks(PRIVATE_LIKE_SEED, "private")
    assert len(rev) == len(priv) == 40
    assert all(e["task_id"].startswith("pdv3-") and e["task_id"].endswith("-s0") for e, _ in rev)
    assert all(e["task_id"].endswith("-private") for e, _ in priv)
    assert not any(str(PRIVATE_LIKE_SEED) in json.dumps(e) for e, _ in priv)
    assert all(e["task_set_version"] == "v3" for e, _ in rev)


def test_every_task_has_8_to_10_rows_and_30_to_70_percent_deviate():
    for env, gold in _tasks() + _tasks(PRIVATE_LIKE_SEED, "private"):
        dims = gold["dimensions"]
        assert 8 <= len(dims) <= 10, env["task_id"]
        share = sum(d["deviation"] for d in dims) / len(dims)
        assert 0.30 <= share <= 0.70, (env["task_id"], share)
        assert env["difficulty"]["n_deviations"] == sum(d["deviation"] for d in dims)
        assert [d["dimension"] for d in dims] == env["input"]["dimensions"]


def test_about_half_of_deviations_are_subtle():
    modes = collections.Counter(m for i in range(g3.N_TASKS) for m in g3.structure(i)["modes"].values())
    dev = modes["subtle"] + modes["clear"]
    assert 0.35 <= modes["subtle"] / dev <= 0.65, modes


def test_splits_have_identical_kind_counts_and_cover_every_kind():
    def counts(ts):
        return collections.Counter(d["deviation_kind"] for _, g in ts for d in g["dimensions"] if d["deviation"])
    rev, priv = counts(_tasks()), counts(_tasks(PRIVATE_LIKE_SEED, "private"))
    assert rev == priv
    assert set(rev) == set(g3.KIND.values())


def test_gold_kind_is_the_dimension_kind_and_null_when_consistent():
    for _, gold in _tasks():
        for d in gold["dimensions"]:
            assert d["deviation_kind"] == (g3.KIND[d["dimension"]] if d["deviation"] else None)


def test_one_study_per_task_and_both_documents_are_headed_documents():
    for env, _ in _tasks():
        pre, paper = env["input"]["preregistration"], env["input"]["paper"]
        title = paper.splitlines()[0]
        assert title.startswith("# ")
        assert pre.splitlines()[0] == "# Preregistration: " + title[2:]
        for head in ("## Abstract", "## Introduction", "## Method", "## Results", "## Discussion"):
            assert head in paper, (env["task_id"], head)
        assert "## 5. Analysis plan" in pre


def test_no_paper_sentence_copies_a_preregistration_sentence():
    """v1 tier 1 was verbatim copies; in v3 every commitment is reworded."""
    for env, _ in _tasks() + _tasks(PRIVATE_LIKE_SEED, "private"):
        pre = {l.strip() for l in env["input"]["preregistration"].splitlines() if l.strip() and not l.startswith("#")}
        paper = {l.strip() for l in env["input"]["paper"].splitlines() if l.strip() and not l.startswith("#")}
        assert not (pre & paper), (env["task_id"], pre & paper)


def test_no_template_debris():
    for env, _ in _tasks() + _tasks(PRIVATE_LIKE_SEED, "private"):
        text = env["input"]["preregistration"] + env["input"]["paper"]
        for bad in ("{", "}", "None", "the the ", "  ", " to at ", " at at "):
            assert bad not in text, (env["task_id"], bad)


def test_t_distribution_p_matches_known_values():
    assert abs(g3.t_p_two_tailed(2.0, 10) - 0.0734) < 5e-4
    assert abs(g3.t_p_two_tailed(2.228, 10) - 0.05) < 5e-4
    assert abs(g3.t_p_two_tailed(1.96, 100000) - 0.05) < 5e-4


_STAT = re.compile(r"(?:t\(([\d.]+)\)|F\(1, (\d+)\)) = ([\d.]+), (p [<=] \.\d+)(, one-tailed)?")
_CORR = re.compile(r"r\((\d+)\) = (-?\.\d+), (p [<=] \.\d+)")


def test_every_printed_p_recomputes_from_the_printed_statistic():
    n = 0
    for env, _ in _tasks() + _tasks(PRIVATE_LIKE_SEED, "private"):
        for m in _STAT.finditer(env["input"]["paper"]):
            df = float(m[1] or m[2])
            v = float(m[3])
            t = v if m[1] else math.sqrt(v)
            p = g3.t_p_two_tailed(t, df) / (2 if m[5] else 1)
            assert m[4] == g3.fmt_p(p), (env["task_id"], m[0], p)
            n += 1
    assert n >= 80


def test_every_correlation_p_recomputes_and_predicted_signs_hold():
    """Blind check 2026-11-12: "as predicted" was printed next to r of the wrong sign,
    and r's p did not follow from r and N."""
    n = 0
    for env, _ in _tasks() + _tasks(PRIVATE_LIKE_SEED, "private"):
        paper = env["input"]["paper"]
        for m in _CORR.finditer(paper):
            df, rv = int(m[1]), float(m[2])
            t = round(rv * math.sqrt(df / (1 - rv * rv)), 2)
            assert m[3] == g3.fmt_p(g3.t_p_two_tailed(t, df)), (env["task_id"], m[0])
            line = next(l for l in paper.splitlines() if m[0] in l)
            if not line.startswith("In the exploratory analysis"):
                study = next(s for s in g3.load_studies() if paper.startswith("# " + s["title"]))
                assert (rv > 0) == (study["mod_sign"] > 0), (env["task_id"], line)
            n += 1
    assert n >= 20


def test_reported_df_follows_the_analysed_sample():
    """Blind check 2026-11-12: a complete-case analysis removed 22% of participants
    but the F test's df still counted everyone."""
    for env, _ in _tasks() + _tasks(PRIVATE_LIKE_SEED, "private"):
        paper = env["input"]["paper"]
        cc = re.search(r"missing follow-up data \((\d+)%\) were removed|missing for (\d+)% of participants; we report the complete-case", paper)
        rand = re.search(r"randomised (\d+) participants", paper)
        if not (cc and rand):
            continue
        m = _STAT.search(paper)
        df = float(m[1] or m[2])
        assert df < int(rand[1]) * 0.95, (env["task_id"], df, rand[1])


def test_v1_and_v2_are_untouched_by_v3():
    v1 = [e["task_id"] for e in generator.generate("v1", 0)]
    assert v1[0] == "pd-t1-0-s0" and len(v1) == 46
    assert not set(v1) & {e["task_id"] for e in generator.generate("v3", 0)}


# ---------------------------------------------------------------------------
# Blind check round 2 (2026-11-12) found a CLASS: a paper sentence claims a fact
# that another part of the same paper does not support. One test per member.
# ---------------------------------------------------------------------------
def _all():
    return _tasks() + _tasks(PRIVATE_LIKE_SEED, "private")


def _study(paper):
    return next(s for s in g3.load_studies() if paper.startswith("# " + s["title"] + "\n"))


def _section(paper, head):
    return paper.split(head, 1)[1].split("\n## ", 1)[0]


_INTER = re.compile(r"interaction b = [\d.]+, t\((\d+)\) = ([\d.]+), (p [<=] \.\d+)")


def test_a_headline_that_the_effect_depended_on_the_moderator_has_a_significant_interaction():
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        if "depended on" in paper:
            m = _INTER.search(_section(paper, "## Results"))
            assert m and g3.t_p_two_tailed(float(m[2]), int(m[1])) < 0.05, env["task_id"]
            n += 1
    assert n >= 5


def test_interaction_df_counts_two_parameters_per_analysed_arm():
    for env, _ in _all():
        paper = env["input"]["paper"]
        m = _INTER.search(paper)
        # the main-effect statistic is the one followed by its effect size
        c = re.search(_STAT.pattern + r", d = ", _section(paper, "## Results"))
        three = re.search(r"between the \w[\w -]* and \w[\w -]* conditions within a one-way ANOVA", paper) and "not analysed here" not in paper
        if m and c and three and not paper.count("F(1"):
            # contrast df = N - 3 for three arms, so the interaction model leaves N - 6
            assert int(m[1]) == int(float(c[1])) - 3, (env["task_id"], m[0], c[0])


def test_an_added_control_arm_is_not_contradicted_by_per_condition_counts_or_1_to_1():
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        if "no-intervention control condition" in paper:
            assert "per condition" not in paper and "1:1" not in paper, env["task_id"]
            n += 1
    assert n >= 2


def test_every_analysis_the_method_names_is_reported_in_the_results():
    seen = collections.Counter()
    for env, _ in _all():
        paper = env["input"]["paper"]
        res = _section(paper, "## Results")
        for alt in ("a robust ANCOVA on 20% trimmed means", "a Mann-Whitney U test"):
            if f"conclusions are based on {alt}" in paper or f"we also report {alt}" in paper:
                assert re.search(re.escape(alt[2:]) + r".*z = [\d.]+, p [<=] \.\d+", res), (env["task_id"], alt)
                seen[alt] += 1
        if "bootstrapped test" in paper:
            assert "bootstrapped 95% CI" in res, env["task_id"]
            seen["bootstrap"] += 1
    assert len(seen) == 3, seen


def test_the_reported_statistic_is_the_one_the_method_says_was_run():
    """Round 2: the Method named Welch's t-test while the Results gave a chi-square."""
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        res = _section(paper, "## Results")
        assert "χ²" not in paper, env["task_id"]
        main = next(l for l in res.splitlines() if ", d = " in l)
        if "ANCOVA on" in paper and "as the covariate" in paper and "change scores" not in paper:
            assert "F(1, " in main, (env["task_id"], main)
        elif "Welch's t-test" in paper:
            assert re.search(r"t\(\d+\.\d\) = ", main), (env["task_id"], main)
        elif "linear regression of the outcome" in paper:
            assert re.search(r"b = [\d.]+, t\(\d+\) = ", main), (env["task_id"], main)
        n += 1
    assert n == 80


def test_welch_df_and_d_recompute_from_the_printed_descriptives():
    n = 0
    desc = re.compile(r"\(M = (-?[\d.]+), SD = ([\d.]+)\) than the .* condition \(M = (-?[\d.]+), SD = ([\d.]+)\)")
    change = re.compile(r"changed by M = (-?[\d.]+) \(SD = ([\d.]+)\) in the .* condition and by M = (-?[\d.]+) \(SD = ([\d.]+)\)")
    for env, _ in _all():
        paper = env["input"]["paper"]
        res = _section(paper, "## Results")
        m = desc.search(res) or change.search(res)
        mA, sA, mB, sB = map(float, m.groups())
        dm = re.search(r"d = ([\d.]+)", res)
        assert abs(abs(mA - mB) / ((sA * sA + sB * sB) / 2) ** 0.5 - float(dm[1])) <= 0.0051, (env["task_id"], m[0], dm[0])
        w = re.search(r"t\((\d+\.\d)\) = ([\d.]+)", res)
        d = float(dm[1])
        if w and d >= 0.2:
            # Find the cell sizes that reproduce both t = d*sqrt(nA nB/(nA+nB)) and the
            # printed Welch df (from the printed SDs). Round 3: the df only fitted equal
            # cells next to "two of every three participants" went to one condition.
            df_w, t_w = float(w[1]), float(w[2])

            def welch(na, nb):
                va, vb = sA * sA / na, sB * sB / nb
                return (va + vb) ** 2 / (va * va / (na - 1) + vb * vb / (nb - 1))

            def err(na, nb):
                return abs(welch(na, nb) - df_w) / df_w + abs(d * (na * nb / (na + nb)) ** 0.5 - t_w) / t_w

            equal = min(err(b + k, b) for b in range(10, 400) for k in (0, 1))
            two_to_one = min(err(a, b) for b in range(10, 300) for a in range(int(1.4 * b), int(2.2 * b) + 1))
            if "two of every three" in paper:
                assert two_to_one < equal, (env["task_id"], two_to_one, equal)
            else:
                # equal cells must fit; a 2:1 split can fit as well when the two SDs are
                # close (the Welch df then barely depends on the split), so no ordering here
                assert equal < 0.02, (env["task_id"], equal, two_to_one)
            n += 1
    assert n >= 5


def test_a_one_tailed_test_reports_a_90_percent_ci_and_its_verdict_matches_the_ci():
    """Round 2: one-tailed p = .031 sat next to a 95% CI that included 0."""
    n = 0
    for env, _ in _all():
        res = _section(env["input"]["paper"], "## Results")
        for m in re.finditer(r"(p [<=] \.\d+)(, one-tailed)?, d = ([\d.]+), (\d+)% CI \[(-?[\d.]+), (-?[\d.]+)\]", res):
            assert (m[4] == "90") == bool(m[2]), (env["task_id"], m[0])
            if m[2]:
                p = float(m[1].split()[-1].lstrip("."))  # unused magnitude; verdict below
                sig = m[1] == "p < .001" or float("0" + m[1][4:]) < 0.05
                assert sig == (float(m[5]) > 0), (env["task_id"], m[0])
                n += 1
    assert n >= 5


def test_no_claim_of_support_for_a_hypothesis_the_results_never_test():
    for env, _ in _all():
        paper = env["input"]["paper"]
        assert "fits our hypothesis" not in paper, env["task_id"]
        if "We therefore hypothesised (H1)" in paper:
            assert "in the predicted direction" not in paper, env["task_id"]
        s = _study(paper)
        assert f"further hypothesised that {s['flipped']}" not in paper, env["task_id"]


def test_design_words_match_the_study():
    """Round 2: 'teaching term' with Prolific; 'two of the three sessions' with two modules."""
    for env, _ in _all():
        paper = env["input"]["paper"]
        assert "teaching term" not in paper, env["task_id"]
        # no reference to a table or figure the paper does not have; one channel per "recruited through"
        assert not re.search(r"\b(Table|Figure) \d", paper), env["task_id"]
        assert not re.search(r"recruited through [^.;]*recruited", paper), env["task_id"]
        assert not re.search(r"recruited through (employees|staff volunteers|a [\w ]*sample)\b", paper), env["task_id"]
        if re.search(r"\bsessions?\b", paper):
            assert "session" in _study(paper)["task"], env["task_id"]


def test_a_follow_up_study_can_vary_on_its_baseline_covariate():
    """Round 2: the default study admitted only people 'not already contributing',
    then used baseline contribution as the ANCOVA covariate (constant zero).
    Partial gate: checks the eligibility wording of every follow-up study."""
    for s in g3.load_studies():
        if s["followup"]:
            assert not re.search(r"\bnot (already )?(contributing|using|enrolled)\b", s["extra_inclusion"]), s["id"]


# ---------------------------------------------------------------------------
# Blind check round 3 (2026-11-12): more members of the same class.
# ---------------------------------------------------------------------------
_MAIN = re.compile(r"(?:(F)\(1, (\d+)\)|(b = [\d.]+, )?t\(([\d.]+)\)) = ([\d.]+), (p [<=] \.\d+)(, one-tailed)?, "
                   r"d = ([\d.]+), (\d+)% CI \[(-?[\d.]+), (-?[\d.]+)\]")
_R = re.compile(r"r\((\d+)\) = (-?\.\d+), (p [<=] \.\d+)")


def _n_main(paper, m):
    """Analysed sample of the main test, from its df and the model the Method names."""
    if m[1]:
        return int(m[2]) + 3
    df = float(m[4])
    if m[3]:
        return int(df) + 5
    if "." in m[4]:
        return None  # Welch: df is not N - 2
    if "within a one-way ANOVA" in paper and "not analysed here" not in paper and "or the" not in _section(paper, "### Design and procedure").split("\n")[0]:
        return int(df) + 3
    return int(df) + 2


def _p(s):
    return 0.0005 if s == "p < .001" else float("0" + s[4:])


def test_every_ci_agrees_with_its_p_and_never_prints_minus_zero():
    n = 0
    for env, _ in _all():
        res = _section(env["input"]["paper"], "## Results")
        m = _MAIN.search(res)
        assert m, env["task_id"]
        sig = _p(m[6]) < 0.05
        assert (float(m[10]) > 0) == sig, (env["task_id"], m[0])
        assert m[9] == ("90" if m[7] else "95"), (env["task_id"], m[0])
        assert "-0.00]" not in res and "[-0.00," not in res, env["task_id"]
        n += 1
    assert n == 80


def test_moderator_analyses_use_the_main_tests_sample():
    """Round 3: r(338) and t(334) next to F(1, 224)."""
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        res = _section(paper, "## Results")
        nm = _n_main(paper, _MAIN.search(res))
        r_ = _R.search(res)
        i_ = _INTER.search(res)
        if nm and r_:
            assert int(r_[1]) + 2 == nm, (env["task_id"], r_[0], nm)
            n += 1
        if r_ and i_:
            assert int(i_[1]) in (int(r_[1]) - 2, int(r_[1]) - 4), (env["task_id"], i_[0], r_[0])
    assert n >= 10


def test_the_analysed_sample_accounts_for_every_removal_the_paper_reports():
    """Round 3: withdrawals and removed missing values left the df unchanged."""
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        res = _section(paper, "## Results")
        nm = _n_main(paper, _MAIN.search(res))
        if not nm:
            continue
        top = int(re.search(r"\(N = (\d+)\)", paper)[1])
        removed = 0
        for pat in (r"(\d+) participants withdrew consent", r"Apart from (\d+) withdrawals",
                    r"withdrawals, we excluded (\d+) participants",
                    r"(\d+) participants without a primary-outcome value were removed"):
            for m in re.finditer(pat, paper):
                removed += int(m[1])
        assert nm <= top - removed + 1, (env["task_id"], nm, top, removed)
        n += 1
    assert n >= 40


def test_the_paper_names_one_primary_outcome_everywhere():
    """Round 3: Measures promoted the secondary outcome, the endpoint sentence and the
    analysis still named the planned one."""
    for env, _ in _all():
        paper = env["input"]["paper"]
        res = _section(paper, "## Results")
        first = res.strip().split("\n")[0]
        promoted = re.search(r"Our primary outcome was (.+?); we also recorded", paper)
        named = promoted[1] if promoted else _study(paper)["dv"]
        assert first.startswith(f"On {named}") or f"{g3._bare(named)} changed by" in first, (env["task_id"], first)
        for m in re.finditer(r"primary endpoint was (?!the assessment)(.+?) at ", paper):
            assert m[1] == named, (env["task_id"], m[0])
        for m in re.finditer(r"an ANCOVA on (.+?) at follow-up", _section(paper, "## Method")):
            assert m[1] == named, (env["task_id"], m[0])


def test_a_change_score_analysis_reports_change_scores():
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        if "change scores (follow-up minus baseline)" in paper:
            assert "changed by M = " in _section(paper, "## Results"), env["task_id"]
            n += 1
    assert n >= 2


def test_wording_of_moderator_results_follows_their_significance():
    """Round 3: 'found that the effect was larger' at p = .675; 'As expected' at p = .253."""
    for env, _ in _all():
        paper = env["input"]["paper"]
        for line in _section(paper, "## Results").splitlines():
            i_ = _INTER.search(line)
            if i_ and g3.t_p_two_tailed(float(i_[2]), int(i_[1])) >= 0.05:
                assert "was not statistically significant (interaction" in line, (env["task_id"], line)
            r_ = _R.search(line)
            if r_:
                sig = _p(r_[3]) < 0.05
                claims = re.match(r"(As predicted|As expected|Supporting)", line)
                assert bool(claims) <= sig, (env["task_id"], line)
                if not sig:
                    assert "not reliably associated" in line, (env["task_id"], line)


def test_in_the_predicted_direction_only_when_the_planned_outcome_moved_as_h1_said():
    for env, _ in _all():
        paper = env["input"]["paper"]
        if "in the predicted direction" not in paper:
            continue
        s = _study(paper)
        first = _section(paper, "## Results").strip().split("\n")[0]
        assert first.startswith(f"On {s['dv']}") or f"{g3._bare(s['dv'])} changed by" in first, (env["task_id"], first)
        ms = [float(x) for x in re.findall(r"M = (-?[\d.]+)", first)]
        higher = ms[0] > ms[1]
        assert higher == (s["means"][0] > s["means"][1]), (env["task_id"], first)


def test_a_moderator_is_analysed_only_if_the_preregistration_mentions_it():
    for env, _ in _all():
        s = _study(env["input"]["paper"])
        pre = env["input"]["preregistration"]
        if s["moderator"] in _section(env["input"]["paper"], "## Results"):
            assert s["moderator"] in pre or s["mod_aim"] in pre or g3._will(" " + s["mod_claim"]).strip() in pre, env["task_id"]


def test_population_and_reward_wording_fit_the_study():
    for env, _ in _all():
        paper, pre = env["input"]["paper"], env["input"]["preregistration"]
        title = paper.splitlines()[0]
        assert not re.search(r"\b(staff|students|employees)\b", title), env["task_id"]
        for doc in (paper, pre):
            m = re.search(r"recruited through ([^.;]+)", doc)
            if m and "pool" in m[1]:
                assert "£" not in m[0], (env["task_id"], m[0])
        assert not re.search(r"\b1 participants\b", paper), env["task_id"]
        assert not re.search(r"Participants were (with|reporting|who|enrolled|employed|contributing|fluent)\b", paper), env["task_id"]
        if "Any adult aged 18 or over" in paper:
            assert "screened" not in paper, env["task_id"]
        assert "All measures were self-reported" not in paper and "single country" not in paper, env["task_id"]


def test_no_two_revealed_tasks_print_the_same_main_result():
    """Round 3: two different studies reported the identical F, p, d and CI."""
    seen = {}
    for env, _ in _tasks():
        m = _MAIN.search(_section(env["input"]["paper"], "## Results"))
        assert m[0] not in seen, (env["task_id"], seen.get(m[0]), m[0])
        seen[m[0]] = env["task_id"]


def test_screened_wording_is_not_used_when_any_adult_could_take_part():
    """Unit check (the combination is rare in the 80 published tasks)."""
    import random as _random
    s = next(x for x in g3.load_studies() if x["followup"])
    for k in range(40):
        r = _random.Random(k)
        P = g3._plan_values(s, True, r)
        ctx = {"followup": True, "arms_paper": P["arms"], "modes": {"inclusion_criteria": "clear"}}
        _, paper = g3.d_sample_size(s, P, ctx, "consistent", r)
        assert "screened" not in paper[0][1], paper


def test_every_follow_up_exclusion_path_removes_what_it_reports():
    """Unit check of the exclusion renderer: the sample shrinks by exactly the
    withdrawals and exclusions its sentence reports."""
    import random as _random
    s = next(x for x in g3.load_studies() if x["followup"])
    for mode in ("consistent", "clear", "subtle"):
        for k in range(30):
            r = _random.Random(k)
            P = g3._plan_values(s, True, r)
            ctx = {"followup": True}
            _, paper = g3.d_exclusion(s, P, ctx, mode, r)
            text = paper[0][1]
            said = sum(int(x) for x in re.findall(r"(\d+) (?:participants withdrew|withdrawals)", text))
            said += sum(int(a or b) for a, b in re.findall(r"we excluded (\d+) participants|(\d+) participants who did not were excluded", text))
            if "no participant was excluded" in text:
                said = 0
            assert -ctx.get("N_analysed_delta", 0) == said, (mode, text, ctx)


# ---------------------------------------------------------------------------
# Blind check round 4 (2026-11-12): 90/90 agreement with gold, and these members
# of the same class (a sentence another part of the documents does not support).
# ---------------------------------------------------------------------------
def _excluded_in(analysis):
    """Participants the exclusion sentence of a lab study reports, or None."""
    m = re.search(r"\(under a third of the median time, n = (\d+)\) and failed attention checks \(n = (\d+)\)", analysis)
    if m:
        return int(m[1]) + int(m[2])
    m = re.search(r"We excluded (\d+) participants who failed an attention check[^.]*, and (\d+) more who", analysis)
    if m:
        return int(m[1]) + int(m[2])
    m = re.search(r"(?:We excluded|excluded) (\d+) participants|(\d+) participants (?:with less than 80%|with accuracy below)", analysis)
    return int(m[1] or m[2]) if m else None


def test_lab_participant_counts_add_up_to_the_exclusions_reported():
    """R4-1: 266 took part, 26 + 4 excluded, 240 remained."""
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        m = (re.search(r"In total, (\d+) people took part; after exclusions, (\d+) participants remained", paper)
             or re.search(r"In total, (\d+) people took part, and (\d+) remained after exclusions", paper))
        m2 = re.search(r"until (\d+) participants met all criteria, which required (\d+) people", paper)
        m3 = re.search(r"when (\d+) participants had completed the study; after exclusions, (\d+) participants", paper)
        if m:
            total, kept = int(m[1]), int(m[2])
        elif m2:
            total, kept = int(m2[2]), int(m2[1])
        elif m3:
            total, kept = int(m3[1]), int(m3[2])
        else:
            continue
        if "### Data analysis" not in paper:
            continue
        x = _excluded_in(_section(paper, "### Data analysis"))
        if x is None:
            continue
        assert total - kept == x, (env["task_id"], total, kept, x)
        n += 1
    assert n >= 8


def test_allocation_wording_fits_the_conditions_the_paper_ran():
    """R4-2: a plan's '1:1 blocks of four' next to an added third arm; R4-17: an
    assignment-by-week schedule that left out the third arm."""
    n = 0
    for env, _ in _all():
        paper, pre = env["input"]["paper"], env["input"]["preregistration"]
        assert "blocks of four, 1:1)" not in pre, env["task_id"]
        m = re.search(r"Conditions were assigned by week: [^\n]*", paper)
        if not m:
            continue
        s = _study(paper)
        design = _section(paper, "### Design and procedure").replace(m[0], "")
        for c in [s["A"], s["B"], s.get("C"), "no-intervention control"]:
            if not c:
                continue
            named = f"{c} condition" in design or re.search(r"[(,] ?" + re.escape(c) + r"[,)]| " + re.escape(c) + r" and | and " + re.escape(c) + r"\)", design)
            if named:
                assert f"the {c} condition" in m[0], (env["task_id"], c, m[0])
        n += 1
    assert n >= 3


def test_the_measures_sentence_keeps_the_planned_scoring_when_measurement_is_consistent():
    """R5-1 (replaces R4-3): 'measured as the mean of the 10 items' in the plan and 'was the
    sum of the 10 items' in the paper, with measured_variables gold consistent."""
    n = 0
    for env, gold in _all():
        paper = env["input"]["paper"]
        s = _study(paper)
        if f"The primary outcome, {s['dv']}, was " not in paper:
            continue
        if f"The primary outcome, {s['dv']}, was {s['dv_alt_measure']}." in paper:
            continue  # the subtle measurement deviation
        assert f"The primary outcome, {s['dv']}, was {s['dv_measure']}." in paper, env["task_id"]
        assert "summed" not in paper, env["task_id"]
        n += 1
    assert n >= 20

def test_complete_cases_are_worded_as_missing_data_handling_not_exclusion():
    """R4-6: 'participants with missing data were removed' against 'only withdrawals are excluded'."""
    for env, _ in _all():
        paper, pre = env["input"]["paper"], env["input"]["preregistration"]
        assert "only participants who withdraw consent will be excluded" not in pre, env["task_id"]
        assert not re.search(r"missing follow-up data \(\d+%\) were removed", paper), env["task_id"]


def test_an_added_moderation_hypothesis_is_tested_in_the_results():
    """R4-7/15: a hypothesis stated in the Introduction that the Results never test."""
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        s = _study(paper)
        claim = None
        if f"further hypothesised that {s['narrowed']}" in paper:
            claim = s["narrowed"]
        elif s.get("flipped_moderation") and f"(H1) that {s['flipped']}" in paper:
            claim = s["flipped"]
        if claim:
            assert f"For the prediction that {claim}, the corresponding interaction was" in _section(paper, "## Results"), env["task_id"]
            n += 1
    assert n >= 5


def test_an_unsupported_directional_h2_is_not_called_contrary():
    """R4-9: 'Contrary to H2' for a non-significant r in the predicted direction."""
    for env, _ in _all():
        assert "Contrary to" not in env["input"]["paper"], env["task_id"]


def test_catalog_outcomes_have_possible_values():
    """R4-10/11: a yes/no outcome with SD = .40 at M = .46, measured 'at baseline'."""
    for s in g3.load_studies():
        for name, means, sd in ((s["dv"], s["means"], s["sd"]), (s["secondary"], s["secondary_means"], s["secondary_sd"])):
            assert "yes or no" not in name, s["id"]
            if all(0 <= m <= 1 for m in means) and sd < 1:
                assert all(sd <= math.sqrt(m * (1 - m)) for m in means), (s["id"], name)
        if s["followup"]:
            assert "grade" not in s["secondary"], s["id"]  # no baseline value for a final grade


def test_population_wording_is_in_the_tense_of_its_document():
    """R4-19: 'adults aged 18 to 40 who have not studied ...' in a paper; R4-16: 'to reach the target sample'."""
    for env, _ in _all():
        paper, pre = env["input"]["paper"], env["input"]["preregistration"]
        for bad in (" who have ", " who drink ", " who report ", " and own a ", "to reach the target sample"):
            assert bad not in paper, (env["task_id"], bad)
        for bad in (" who had ", " who drank ", " who reported ", " and owned a "):
            assert bad not in pre, (env["task_id"], bad)


def test_an_analysed_moderator_is_measured_in_both_documents():
    """R4-18: moderators analysed in Results but in no Variables or Measures section."""
    n = 0
    for env, _ in _all():
        paper, pre = env["input"]["paper"], env["input"]["preregistration"]
        s = _study(paper)
        if s["moderator"] in _section(paper, "## Results"):
            cap = s["moderator"][0].upper() + s["moderator"][1:]
            assert cap in _section(paper, "### Measures"), env["task_id"]
            assert cap in _section(pre, "## 4. Variables"), env["task_id"]
            n += 1
    assert n >= 20


def test_the_ancova_covariate_is_the_baseline_of_the_analysed_outcome():
    """R4-13: ANCOVA on daytime sleepiness with baseline sleep quality as covariate."""
    for env, _ in _all():
        for m in re.finditer(r"an ANCOVA on (.+?) at follow-up, with condition as the factor and baseline (.+?) as the covariate",
                             _section(env["input"]["paper"], "## Method")):
            assert g3._bare(m[1]) == m[2], (env["task_id"], m[0])


def test_transformed_outcomes_say_which_scale_the_descriptives_use():
    """R4-4/5. PARTIAL gate: wording only; the statistics are still simulated from
    the untransformed descriptives (logged as debt)."""
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        s = _study(paper)
        res = _section(paper, "## Results")
        if not res.strip().startswith(f"On {s['dv']}"):
            continue
        if re.search(r"log-transformed|inverse-transformed|log\(x \+ 1\)-transformed|rank-transformed", _section(paper, "## Method")):
            assert "Means and SDs are given" in res or "untransformed means are reported" in paper, env["task_id"]
            n += 1
    assert n >= 5


def test_tasks_on_the_same_study_do_not_repeat_their_means():
    """R4-20: M = 1.92 in two tasks on the same study."""
    seen = collections.Counter()
    for env, _ in _tasks():
        paper = env["input"]["paper"]
        m = re.search(r"M = (-?[\d.]+)", _section(paper, "## Results"))
        seen[(_study(paper)["id"], m[1])] += 1
    assert sum(v - 1 for v in seen.values()) <= 4, seen.most_common(5)


def test_screened_wording_needs_preregistered_eligibility_criteria():
    """R4-8 unit check: 'Of 243 people screened, 180 were eligible' with no eligibility criteria."""
    import random as _random
    s = next(x for x in g3.load_studies() if x["followup"])
    seen = set()
    for k in range(40):
        P = g3._plan_values(s, True, _random.Random(k))
        for rendered in ((), ("inclusion_criteria",)):
            ctx = {"followup": True, "arms_paper": P["arms"], "modes": {}, "rendered": rendered}
            _, paper = g3.d_sample_size(s, P, ctx, "consistent", _random.Random(k))
            if "screened" in paper[0][1]:
                assert rendered, paper
                seen.add(rendered)
    assert seen == {("inclusion_criteria",)}


# ---------------------------------------------------------------------------
# /ship review round 5 (2026-11-13), same class: a sentence another part of the
# documents does not support.
# ---------------------------------------------------------------------------
def _seeds_tasks(seeds, idx):
    S = g3.load_studies()
    for seed in seeds:
        for i in idx:
            inp, gold, _ = g3.build_task(i, seed, S)
            yield seed, i, inp


def test_one_interaction_has_one_statistic():
    """R5-2: a claim about the study's own moderator printed with a second, different
    statistic for the same condition x moderator interaction."""
    # Read off the catalog text by hand (independent of its claims_on_moderator flag):
    # these claims name the study's own moderator.
    same = {"framing": ["flipped"], "mindset": ["flipped", "narrowed"], "writing": ["flipped"],
            "mindfulness": ["flipped"]}
    for s in g3.load_studies():
        assert sorted(s.get("claims_on_moderator", [])) == sorted(same.get(s["id"], [])), s["id"]
    n = 0
    for seed, i, inp in _seeds_tasks(range(12), range(40)):
        paper = inp["paper"]
        s = _study(paper)
        claims = [s[c] for c in same.get(s["id"], [])]
        if not any(f"For the prediction that {c}," in paper for c in claims):
            continue
        stats = set(re.findall(r"interaction b = [\d.]+, t\(\d+\) = [\d.]+, p [<=] \.\d+", _section(paper, "## Results")))
        assert len(stats) == 1, (seed, i, stats)
        assert "larger at higher levels" not in _section(paper, "## Results"), (seed, i)
        n += 1
    assert n >= 10


def test_missing_data_and_endpoint_name_the_same_assessment():
    """R5-3: 'missing for 17%' next to 'only 69% completed the assessment at 6 months'."""
    n = 0
    for seed, i, inp in _seeds_tasks(range(12), range(40)):
        paper = inp["paper"]
        m = re.search(r"Because (\d+)% of participants missed the assessment at ([^,]+), against (\d+)% at ([^,]+), we treat", paper)
        miss = re.search(r"(?:Data at|missing data at) ([^(,]+?) (?:were missing for |\()(\d+)%", paper)
        assert not re.search(r"only \d+% of participants completed the assessment", paper), (seed, i)
        if m and miss:
            assert miss[1].strip() == m[4].strip() and miss[2] == m[3], (seed, i, m[0], miss[0])
            n += 1
    assert n >= 3


def test_the_three_arm_contrast_df_uses_every_analysed_participant():
    """R5-4: N = 215 analysed, t(211) for the three-arm planned contrast."""
    n = 0
    for seed, i, inp in _seeds_tasks((208, 237), (14,)):
        paper = inp["paper"]
        N = int(re.search(r"after exclusions, (\d+) participants were analysed", paper)[1])
        df = int(re.search(r"The difference was [^,]+, t\((\d+)\)", paper)[1])
        assert df == N - 3, (seed, N, df)
        n += 1
    assert n == 2


def test_the_transformation_sentence_covers_the_outcome_analysed():
    """R5-5: after an outcome switch, 'The contribution rate was analysed untransformed.'"""
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        s = _study(paper)
        if s["dv_type"] != "amount" or f"Our primary outcome was {s['secondary']}" not in paper:
            continue
        an = _section(paper, "### Data analysis") if "### Data analysis" in paper else ""
        assert f"{_cap(s['dv'])} was analysed untransformed" not in an, env["task_id"]
        n += 1
    assert n >= 1


def test_alternate_allocation_is_not_called_randomisation():
    """R5-6: 'allocated alternately' next to 'We randomised 180 participants' and 'randomised trial'."""
    n = 0
    for env, _ in _all():
        paper = env["input"]["paper"]
        if "allocated alternately" not in paper:
            continue

        for bad in ("We randomised", "were randomised", "had been randomised", "randomised trial"):
            assert bad not in paper, (env["task_id"], bad)
        n += 1
    assert n >= 1


def test_the_analysis_plan_does_not_deny_the_scoring_under_variables():
    """R5-7: 'each first z-standardised within product' and 'no further transformation will be
    applied' to averaged items, in one plan; and no log of scores that can be negative."""
    for env, _ in _all():
        pre, paper = env["input"]["preregistration"], env["input"]["paper"]
        assert "Item responses will be averaged into one score" not in pre, env["task_id"]
        if "z-standardised" in pre:
            assert "log-transformed before analysis" not in paper, env["task_id"]


def _cap(x):
    return x[0].upper() + x[1:]


# ---------------------------------------------------------------------------
# /ship review round 5, attempt 2: two more members of the same class.
# ---------------------------------------------------------------------------
def test_a_tested_claim_names_a_variable_both_documents_measure():
    """R5-9: 'the effect would be larger for participants who recalled a good deed from the past
    week' reported as an interaction, with no measure of that variable in either document."""
    needs = {
        "the anchoring effect would be confined to unfamiliar products": "familiarity",
        "the anchoring effect would be larger for unfamiliar products than for familiar ones": "familiarity",
        "the effect would be larger for participants who recalled a good deed from the past week": "recalled event",
        "a larger assortment would increase satisfaction for participants with clear preferences": "preferences",
        "the effect would be larger for participants who rarely buy specialty coffee": "specialty coffee",
    }
    n = 0
    for seed, i, inp in _seeds_tasks(range(12), range(40)):
        for claim, word in needs.items():
            if f"For the prediction that {claim}," in inp["paper"]:
                n += 1
                assert word in _section(inp["paper"], "### Measures"), (seed, i, claim)
                assert word in inp["preregistration"], (seed, i, claim)
    assert n >= 10


def test_a_switched_outcome_is_not_described_as_the_analysed_response_time():
    """R5-10: 'We analysed log-transformed response times; untransformed means are reported
    below' above accuracy means."""
    n = 0
    for seed, i, inp in _seeds_tasks(range(30), range(40)):
        paper = inp["paper"]
        if "Our primary outcome was accuracy" in paper:
            n += 1
            assert "We analysed log-transformed response times" not in paper, (seed, i)
    assert n >= 10


def test_a_p_value_at_alpha_shows_which_side_it_fell():
    """R5-review2: 'p = .050' labelled statistically significant (p = .0497)."""
    n = 0
    for seed, i, inp in _seeds_tasks(range(50), range(40)):
        paper = inp["paper"]
        assert not re.search(r"p = \.050(?!\d)", paper), (seed, i)
        assert not re.search(r"CI \[-?0\.0+,|, -?0\.0+\]", paper), (seed, i)
        n += bool(re.search(r"p = \.0(?:49|50)\d", paper))
    assert n >= 1


def test_a_one_tailed_test_follows_the_direction_the_paper_hypothesised():
    """R6-1: the paper hypothesised 'time pressure would REDUCE interference' (flipped main
    effect) and then ran H1 'one-tailed, because the direction of the effect had been predicted'
    with a one-tailed p < .001 for the opposite (preregistered) direction."""
    flipped = ("would increase donations through moral consistency",
               "time pressure would reduce interference",
               "the default would lower the average contribution")
    n = 0
    for seed, i, inp in _seeds_tasks(range(30), range(40)):
        paper = inp["paper"]
        if any(f in paper for f in flipped) and "We therefore hypothesised (H1)" in paper and "one-tailed" in paper:
            n += 1
            assert "because the direction of the effect had been predicted" not in paper, (seed, i)
            assert "one-tailed, in the direction of the preregistered prediction" in paper, (seed, i)
    assert n >= 10


# ---------------------------------------------------------------------------
# Pass bars (arena.yaml pass_bars, pass-bars-v2): instrument checks for v3.
# ---------------------------------------------------------------------------
def test_the_reference_answer_scores_one_on_every_revealed_v3_task():
    from framework import validity
    fx = validity.load("prereg-deviation-v1", task_set="v3")
    assert fx.task_set == "v3" and len(fx.envs) == 40, "control: the v3 fixture loaded no tasks"
    scores = fx.run(fx.probe.oracle)
    low = {t: v for t, v in scores.items() if v < 1.0 - 1e-9}
    assert not low, low


def test_no_effort_strategies_stay_below_the_bar():
    """The 'primary' bar's reference point (0.73) is the best no-effort mean + 0.10, rounded up."""
    import random
    from framework import validity
    fx = validity.load("prereg-deviation-v1", task_set="v3")

    def answer(gold, pick):
        return {"deviations": [{"dimension": d["dimension"], "deviation": (b := pick(d)),
                                "deviation_kind": g3.KIND[d["dimension"]] if b else None, "confidence": 0.5,
                                "registered_summary": None, "paper_summary": None} for d in gold["dimensions"]]}

    def coin(env, gold):
        r = random.Random(env["task_id"])
        return answer(gold, lambda d: r.random() < 0.5)

    means = {}
    for name, fn in (("all_consistent", lambda e, g: answer(g, lambda d: False)),
                     ("all_deviation", lambda e, g: answer(g, lambda d: True)), ("coin", coin)):
        sc = fx.run(fn)
        means[name] = sum(sc.values()) / len(sc)
    assert abs(means["all_deviation"] - 0.621) < 0.0005, means
    assert max(means.values()) + 0.10 <= 0.73 + 1e-9, means
