"""framework/headroom.py: one headroom row per arena x task-set version (stream 0-2, 2026-11-26).

Each computation is pinned against a value worked out by hand or from an outside reference, not
against the module's own output: the family count, the paired interval, the power, the board
(common task set, ranked cohort, policy-assigned zeros), the label and the drift summary.
"""
from __future__ import annotations

import math

import pytest

from framework import headroom as hr


def rec(player, task, primary, *, error=None, vis="public", ptype="ai-model", pver="v1",
        formula=None, scorer="s1", run="r1", trials=None):
    score = {"primary": primary, "breakdown": ({"error": error} if error else {})}
    r = {"player_id": player, "player_version": pver, "player_type": ptype, "task_id": task,
         "task_visibility": vis, "score": score, "run_id": run,
         "instrument": {"scorer_sha256": scorer}, "provenance": {}}
    if formula:
        r["instrument"]["formula_id"] = formula
    if trials:
        r["provenance"]["trials"] = trials
    return r


# --------------------------------------------------------------------------- source families

def test_pdf_twins_share_one_source_family():
    assert hr.source_family("pu1-iso-B01") == hr.source_family("pu1-twin-B01")
    assert hr.source_family("pu1-iso-B01") != hr.source_family("pu1-iso-B02")
    assert hr.source_family("pu1-iso-B01") != hr.source_family("pu1-iso-F01")


def test_an_ordinary_task_id_is_its_own_family():
    assert hr.source_family("pcurve-t1-0-s0") == "pcurve-t1-0-s0"
    assert hr.source_family("pu1-ed661cb87c") == "pu1-ed661cb87c"
    assert hr.source_family("pmc-PMC00000000") == "pmc-PMC00000000"


def test_family_count_counts_families_not_rows():
    ids = ["pu1-iso-B01", "pu1-twin-B01", "pu1-iso-B02", "pu1-twin-B02", "pu1-iso-F01", "x-1"]
    assert len(ids) == 6
    assert hr.family_count(ids) == 4          # B01, B02, F01, x-1


def test_family_count_of_nothing_is_zero_not_one():
    assert hr.family_count([]) == 0


# --------------------------------------------------------------------------- paired interval

def test_paired_gap_interval_matches_the_hand_computed_t_interval():
    # five independent sources, differences .1 .2 .3 .4 .5: mean .3, sd sqrt(.025)=.158114,
    # t(.975, 4) = 2.776445 -> half-width 2.776445 * .158114 / sqrt(5) = .196318
    a = {f"t{i}": 0.5 + d for i, d in enumerate([.1, .2, .3, .4, .5])}
    b = {f"t{i}": 0.5 for i in range(5)}
    g = hr.paired_gap(a, b)
    assert g["n_units"] == 5
    assert g["mean_diff"] == pytest.approx(0.3)
    assert g["lo"] == pytest.approx(0.3 - 0.196318, abs=2e-5)
    assert g["hi"] == pytest.approx(0.3 + 0.196318, abs=2e-5)
    assert g["sd"] == pytest.approx(0.158114, abs=2e-6)


def test_paired_gap_counts_a_twin_pair_once():
    # ten tasks, five twin pairs with identical differences: the interval must be the five-source
    # one, not the (much narrower) ten-task one.
    diffs = [.1, .2, .3, .4, .5]
    a, b = {}, {}
    for i, d in enumerate(diffs):
        for kind in ("iso", "twin"):
            a[f"pu1-{kind}-B0{i}"] = 0.5 + d
            b[f"pu1-{kind}-B0{i}"] = 0.5
    g = hr.paired_gap(a, b)
    assert g["n_units"] == 5
    assert g["lo"] == pytest.approx(0.3 - 0.196318, abs=2e-5)
    per_task = hr.paired_gap(a, b, by_family=False)
    assert per_task["n_units"] == 10
    assert per_task["hi"] - per_task["lo"] < g["hi"] - g["lo"]      # the per-task interval over-claims


def test_paired_gap_with_no_variation_is_flagged_not_zero_width_certainty():
    a = {f"t{i}": 1.0 for i in range(6)}
    g = hr.paired_gap(a, dict(a))
    assert g["mean_diff"] == 0.0 and g["degenerate"] is True


def test_paired_gap_needs_two_units_for_an_interval():
    g = hr.paired_gap({"t0": 0.9}, {"t0": 0.4})
    assert g["mean_diff"] == pytest.approx(0.5)
    assert g["lo"] is None and g["hi"] is None


def test_paired_gap_uses_only_tasks_both_players_have():
    g = hr.paired_gap({"t0": 1.0, "t1": 0.0, "t2": 0.5}, {"t0": 0.0, "t1": 0.0})
    assert g["n_units"] == 2


# --------------------------------------------------------------------------- power

def test_power_matches_gpower_for_a_paired_t_test():
    # G*Power, t test, means: difference from constant, two-tailed, alpha .05, d = .5:
    # N = 34 gives power .8077; N = 20 gives .5645.
    assert hr.power_to_separate(sd=1.0, n=34, delta=0.5) == pytest.approx(0.8077, abs=0.004)
    assert hr.power_to_separate(sd=1.0, n=20, delta=0.5) == pytest.approx(0.5645, abs=0.004)


def test_power_is_alpha_when_there_is_no_true_difference():
    assert hr.power_to_separate(sd=1.0, n=30, delta=0.0) == pytest.approx(0.05, abs=1e-6)


def test_power_is_none_without_variance_or_units():
    assert hr.power_to_separate(sd=0.0, n=30, delta=0.1) is None
    assert hr.power_to_separate(sd=0.3, n=1, delta=0.1) is None


def test_minimum_detectable_difference_gives_eighty_percent_power():
    m = hr.minimum_detectable_difference(sd=1.0, n=34)
    assert m == pytest.approx(0.4986, abs=0.01)
    assert hr.power_to_separate(sd=1.0, n=34, delta=m) == pytest.approx(0.80, abs=0.002)
    assert hr.minimum_detectable_difference(sd=0.0, n=34) is None


# --------------------------------------------------------------------------- board

def test_board_ranks_only_players_who_ran_the_common_set_and_means_over_it():
    records = [rec("a", t, p) for t, p in [("t1", 1.0), ("t2", 1.0), ("t3", 0.0)]]
    records += [rec("b", t, p) for t, p in [("t1", 1.0), ("t2", 0.0), ("t3", 0.0)]]
    records += [rec("c", "t1", 1.0)]                 # c ran one task only: it is not co-ranked to completion
    bd = hr.compute_board(records, best_effort=set())
    assert bd["common"] == ["t1"]                    # the intersection is what ALL attempters ran
    assert sorted(bd["ranked"]) == ["a", "b", "c"]
    assert bd["means"] == {"a": 1.0, "b": 1.0, "c": 1.0}


def test_board_best_effort_players_do_not_narrow_the_common_set():
    records = [rec("a", t, 1.0) for t in ("t1", "t2", "t3")] + [rec("b", t, 0.5) for t in ("t1", "t2", "t3")]
    records += [rec("slow", "t1", 0.9)]
    bd = hr.compute_board(records, best_effort={"slow"})
    assert bd["common"] == ["t1", "t2", "t3"]
    assert "slow" in bd["partial"] and "slow" not in bd["ranked"]


def test_board_zeroes_a_task_failure_when_someone_else_scored_it_and_drops_an_orphan():
    # the unscoreable policy (owner decision 2026-08-19): b's failure on t2 is b's; nobody scored t3.
    records = [rec("a", "t1", 1.0), rec("a", "t2", 1.0), rec("a", "t3", None, error="schema"),
               rec("b", "t1", 1.0), rec("b", "t2", None, error="schema"), rec("b", "t3", None, error="schema")]
    bd = hr.compute_board(records, best_effort=set())
    assert bd["means"]["a"] == pytest.approx(1.0)    # t3 orphaned, left out of the mean
    assert bd["means"]["b"] == pytest.approx(0.5)    # t2 zeroed by policy, t3 left out
    assert bd["orphans"] == ["t3"]


def test_board_collapses_trials_to_one_observation_per_task():
    records = [rec("a", "t1", 1.0, run="x"), rec("a", "t1", 0.0, run="y"), rec("a", "t2", 1.0),
               rec("b", "t1", 0.5), rec("b", "t2", 0.5)]
    bd = hr.compute_board(records, best_effort=set())
    assert bd["means"]["a"] == pytest.approx(0.75)   # (0.5 + 1.0) / 2, not (1 + 0 + 1) / 3
    assert bd["per_task"]["a"]["t1"] == pytest.approx(0.5)


def test_board_with_one_player_has_a_ranked_player_and_no_pair():
    bd = hr.compute_board([rec("a", "t1", 0.7)], best_effort=set())
    assert bd["ranked"] == ["a"] and bd["means"] == {"a": 0.7}


def test_board_of_nothing_is_empty_not_an_error():
    bd = hr.compute_board([], best_effort=set())
    assert bd["ranked"] == [] and bd["common"] == [] and bd["means"] == {}


# --------------------------------------------------------------------------- row

def _board_records(means: dict[str, list[float]], **kw):
    out = []
    for p, vals in means.items():
        out += [rec(p, f"t{i}", v, **kw) for i, v in enumerate(vals)]
    return out


def test_row_reports_best_median_min_and_players_at_the_ceiling():
    rows = hr.row_for(_board_records({"a": [1.0] * 30, "b": [0.5] * 30, "c": [0.2] * 30, "d": [1.0] * 30}),
                      arena_id="x-v1", version="v1", status="current")
    r = rows
    assert r["n_ranked"] == 4 and r["n_common"] == 30
    assert r["best_score"] == 1.0 and r["min_score"] == pytest.approx(0.2)
    assert r["median_score"] == pytest.approx(0.75)
    assert r["n_at_ceiling"] == 2


def test_row_separates_best_ai_model_from_best_tool():
    recs = _board_records({"ref": [1.0] * 30}, ptype="tool") + _board_records({"m1": [0.6] * 30, "m2": [0.4] * 30})
    r = hr.row_for(recs, arena_id="x-v1", version="v1", status="current")
    assert r["best_player"] == "ref" and r["best_ai_player"] == "m1"
    assert r["best_ai_score"] == pytest.approx(0.6)


# --------------------------------------------------------------------------- label

def _stub(**kw):
    base = dict(n_ranked=5, n_common=40, median_score=0.5, best_score=0.7, families=40, tiered=False,
                n_records=100)
    base.update(kw)
    # the label reads the AI-model fields (release review 2026-11-27); here every player is a model
    base.setdefault("n_ai_models", base["n_ranked"])
    base.setdefault("ai_median_score", base["median_score"])
    base.setdefault("n_ai_at_ceiling", base.get("n_at_ceiling"))
    # the separator label also needs the top two separated or the power to be (consult S3)
    base.setdefault("separated", True)
    return base


def test_label_reason_never_prints_a_median_that_reads_as_equal_to_the_ceiling():
    """Release 2026-11-27: power-review-code's median AI model .949653 printed as
    'median AI model 0.950 < 0.95', which reads as a contradiction. The reason must show enough
    digits to tell the value from the ceiling, and say how many AI models the median is over."""
    label, why = hr.propose_label(_stub(median_score=0.949653, n_ranked=2))
    assert label == "separator"
    assert "0.950 <" not in why and "0.9497" in why, why
    assert "2 AI models" in why, why
    label, why = hr.propose_label(_stub(median_score=0.9502, n_ranked=2))
    assert label == "basic-competence check" and "0.950 >=" in why and "2 AI models" in why, why


def test_label_and_gap_read_the_ai_models_not_tools_or_baselines():
    """Sonnet consult S2: reference tools at 1.0 pushed the field 'to the ceiling' and took the
    top-two gap. The question the label answers is whether MODELS separate."""
    recs = _board_records({f"ref{i}": [1.0] * 30 for i in range(5)}, ptype="tool")
    recs += _board_records({"m1": [0.6] * 15 + [0.5] * 15, "m2": [0.4] * 30, "m3": [0.3] * 30})
    r = hr.row_for(recs, arena_id="x-v1", version="v1", status="current")
    assert r["n_at_ceiling"] == 5 and r["best_player"] == "ref0", "site-matching columns keep every ranked player"
    assert r["n_ai_at_ceiling"] == 0 and r["ai_median_score"] == pytest.approx(0.4)
    assert r["label"] == "separator", r["label_reason"]
    assert r["gap"]["mean_diff"] == pytest.approx(0.55 - 0.4), "the gap is between the top two models"
    only_one = _board_records({"ref": [1.0] * 30}, ptype="tool") + _board_records({"m1": [0.6] * 30})
    r1 = hr.row_for(only_one, arena_id="x-v1", version="v1", status="current")
    assert r1["label"] == "unscored" and "AI model" in r1["label_reason"]


def test_separator_needs_the_top_two_separated_or_the_power_to_separate():
    """Sonnet consult S3: a median under the ceiling on enough sources said 'separator' even when the
    top four AI models were indistinguishable. Now the gap must be separated, or the board must have
    power .8 at the default delta."""
    label, why = hr.propose_label(_stub(separated=False, power=0.3))
    assert label == "no separation shown" and "not separated" in why, why
    assert hr.propose_label(_stub(separated=False, power=0.85))[0] == "separator"
    assert hr.propose_label(_stub(separated=True, power=None))[0] == "separator"
    assert hr.propose_label(_stub(separated=None, power=None))[0] == "no separation shown"


def test_top_two_gap_is_adjusted_for_choosing_the_pair_on_the_same_data():
    """Sonnet consult S1: the top two are picked on the data their gap is computed from; the
    interval, power and MDD80 are Bonferroni-adjusted over every pair of AI models."""
    import random
    rnd = random.Random(3)
    means = {f"m{k}": [min(1.0, max(0.0, 0.6 - 0.02 * k + rnd.gauss(0, 0.2))) for _ in range(40)] for k in range(4)}
    r = hr.row_for(_board_records(means), arena_id="x-v1", version="v1", status="current")
    g, raw = r["gap"], r["gap_unadjusted"]
    assert g["n_pairs"] == 6 and g["alpha"] == pytest.approx(0.05 / 6)
    assert g["mean_diff"] == pytest.approx(raw["mean_diff"])
    assert (g["hi"] - g["lo"]) > (raw["hi"] - raw["lo"]) * 1.2
    p_raw = hr.power_to_separate(sd=raw["sd"], n=raw["n_units"], delta=r["delta"])
    assert r["power"] < p_raw


def test_label_saturated_field_is_a_basic_competence_check():
    assert hr.propose_label(_stub(median_score=0.96, best_score=1.0))[0] == "basic-competence check"


def test_label_median_just_under_the_ceiling_is_not_saturated():
    assert hr.propose_label(_stub(median_score=0.949))[0] == "separator"


def test_label_five_players_at_the_ceiling_is_saturated_even_with_a_low_median():
    # a long tail of weak local models drags the median down; the frontier still sits at the ceiling
    assert hr.propose_label(_stub(median_score=0.5, n_at_ceiling=5))[0] == "basic-competence check"
    assert hr.propose_label(_stub(median_score=0.5, n_at_ceiling=4))[0] == "separator"
    assert hr.propose_label(_stub(median_score=0.5, n_at_ceiling=5, families=12))[0] == "basic-competence check"


def test_label_few_families_beats_separator_but_not_saturation():
    assert hr.propose_label(_stub(families=12))[0] == "too few sources"
    assert hr.propose_label(_stub(families=12, median_score=0.99, best_score=1.0))[0] == "basic-competence check"


def test_label_family_boundary_is_twenty_five():
    assert hr.propose_label(_stub(families=24))[0] == "too few sources"
    assert hr.propose_label(_stub(families=25))[0] == "separator"


def test_label_unscored_when_no_pair_can_be_compared():
    assert hr.propose_label(_stub(n_ranked=1))[0] == "unscored"
    assert hr.propose_label(_stub(n_ranked=0, n_common=0))[0] == "unscored"
    assert hr.propose_label(_stub(n_records=0, n_ranked=0))[0] == "unscored"


def test_label_always_carries_its_reason():
    for kw in (dict(), dict(families=3), dict(n_ranked=0), dict(median_score=0.99)):
        label, why = hr.propose_label(_stub(**kw))
        assert why and label


# --------------------------------------------------------------------------- drift

def test_drift_counts_mixed_formulas_scorers_and_player_versions():
    recs = [rec("a", "t1", 1.0, formula="f1"), rec("a", "t2", 1.0, formula="f2", scorer="s2"),
            rec("b", "t1", 0.5, pver="1.0"), rec("b", "t2", 0.5, pver="2.0")]
    d = hr.drift_of(recs)
    assert d["formulas"] == ["f1", "f2"] and d["n_scorers"] == 2
    assert d["multi_version_players"] == ["b"]


def test_drift_of_a_clean_board_is_clean():
    recs = [rec("a", "t1", 1.0, formula="f1"), rec("b", "t1", 0.5, formula="f1")]
    d = hr.drift_of(recs)
    assert d["formulas"] == ["f1"] and d["n_scorers"] == 1 and d["multi_version_players"] == []


def test_shift_between_versions_is_the_largest_change_among_shared_players():
    s = hr.shift_between({"a": 0.9, "b": 0.5, "c": 0.1}, {"a": 0.6, "b": 0.55, "d": 1.0})
    assert s["n_shared"] == 2
    assert s["max_abs_shift"] == pytest.approx(0.3)
    assert hr.shift_between({"a": 1}, {"b": 1}) is None


# --------------------------------------------------------------------------- snapshot comparison

SNAP = (
    "arena                                status   ver  nply ntask    max median    min n>=.95 top\n"
    "p-curve-v1                           live     v1     26   12  1.000  1.000  0.333    15 anthropic-api-haiku-5-5-high-pcurve\n"
    "citation-claim-fidelity-v1           design   v4   no ranked players (tiered=True)\n"
    "code-paper-consistency-v1            design   no manifest\n"
    "planned:prereg-quality-assessment    design   no manifest\n"
)


def test_snapshot_parser_reads_ranked_tiered_and_manifestless_rows():
    p = hr.parse_snapshot(SNAP)
    assert p["p-curve-v1"] == dict(ver="v1", nply=26, ntask=12, max=1.0, median=1.0, min=0.333, n95=15,
                                   top="anthropic-api-haiku-5-5-high-pcurve")
    assert p["citation-claim-fidelity-v1"] == dict(ver="v4", nply=0, tiered=True)
    assert p["code-paper-consistency-v1"] == dict(no_manifest=True)
    assert "planned:prereg-quality-assessment" not in p


def test_snapshot_comparison_reports_every_disagreement_and_nothing_else():
    mine = {"p-curve-v1": dict(ver="v1", nply=26, ntask=12, max=1.0, median=1.0, min=0.3333, n95=15,
                               top="anthropic-api-haiku-5-5-high-pcurve")}
    snap = hr.parse_snapshot(SNAP)
    out = hr.compare_snapshot({k: v for k, v in snap.items() if k == "p-curve-v1"}, mine)
    assert out == []
    mine["p-curve-v1"]["max"] = 0.9
    mine["p-curve-v1"]["nply"] = 25
    out = hr.compare_snapshot({k: v for k, v in snap.items() if k == "p-curve-v1"}, mine)
    assert {m["field"] for m in out} == {"max", "nply"}


def test_snapshot_comparison_flags_an_arena_missing_from_my_output():
    out = hr.compare_snapshot(hr.parse_snapshot(SNAP), {})
    assert any(m["arena"] == "p-curve-v1" and m["field"] == "present" for m in out)


def test_headroom_probe_pending_text_when_no_floor_card(tmp_path):
    assert hr.attack_floor_for("p-curve-v1", search_dir=tmp_path) == "pending 0-1"


def test_attack_floor_reads_a_machine_card_when_present(tmp_path):
    (tmp_path / "floor-cards.json").write_text('{"p-curve-v1": {"floor": 0.995, "attack": "min-p"}}', encoding="utf-8")
    assert hr.attack_floor_for("p-curve-v1", search_dir=tmp_path) == "0.995 (min-p)"
    assert hr.attack_floor_for("grim-consistency-v1", search_dir=tmp_path) == "pending 0-1"


def test_power_of_a_clearly_separated_pair_is_one_not_nan():
    # scipy's noncentral t returns NaN once the gap is ~20 standard errors wide
    for n, sd, delta in [(34, 1.0, 4.0), (170, 0.05, 0.05), (12, 0.01, 0.9)]:
        p = hr.power_to_separate(sd=sd, n=n, delta=delta)
        assert p is not None and 0.99 < p <= 1.0


def test_published_players_empty_manifest_means_no_filter(tmp_path):
    # tiered arenas publish their ranking per tier: an empty top-level list must not filter everyone out
    from framework.headroom import published_players
    (tmp_path / "tiered").mkdir()
    (tmp_path / "tiered" / "manifest.json").write_text('{"players": []}', encoding="utf-8")
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "manifest.json").write_text('{"players": [{"player_id": "a"}]}', encoding="utf-8")
    assert published_players(tmp_path, "tiered") is None
    assert published_players(tmp_path, "plain") == {"a"}
    assert published_players(tmp_path, "absent") is None


# --------------------------------------------------------------------------- output

def test_markdown_and_text_render_a_row_without_error():
    recs = _board_records({"m1": [0.9] * 30, "m2": [0.5] * 30})
    row = hr.row_for(recs, arena_id="x-v1", version="v1", status="current")
    row["pass_bars"], row["attack_floor"] = "yes", "pending 0-1"
    row["probes"] = {"floor": "0.200 (abstain-empty-lists)", "trivial": "0.500 (flag_nothing)", "cue": "no validity_probe.py"}
    md = hr.render_markdown([row], meta={"generated": "2026-11-26", "commit": "abc", "argv": "--markdown",
                                         "preamble": ["Preamble text."]})
    assert "Preamble text." in md and "`x-v1`" in md and "95% CI" in md
    assert "0.200 (abstain-empty-lists)" in md and "m1" in md
    assert "x-v1" in hr.render_text([row])


def test_the_commit_stamp_says_when_the_code_had_uncommitted_changes(tmp_path):
    """Release 2026-11-27: the report said 'at commit 05332c77' while framework/headroom.py had
    uncommitted edits, so the stamp named code that did not produce the numbers."""
    import subprocess
    def git(*a):
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=tmp_path,
                       check=True, capture_output=True)
    (tmp_path / "framework").mkdir()
    (tmp_path / "framework" / "m.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "r.md").write_text("r\n", encoding="utf-8")
    git("init", "-q"); git("add", "-A"); git("commit", "-q", "-m", "c")
    clean = hr._git_head(tmp_path)
    assert clean and "uncommitted" not in clean
    (tmp_path / "docs" / "r.md").write_text("report rewritten\n", encoding="utf-8")
    assert hr._git_head(tmp_path) == clean, "the report file itself is not the code"
    (tmp_path / "framework" / "m.py").write_text("x = 2\n", encoding="utf-8")
    assert hr._git_head(tmp_path) == f"{clean} + uncommitted code changes"


def test_the_commit_stamp_counts_an_untracked_run_record_and_never_claims_clean_unchecked(tmp_path, monkeypatch):
    """Release review 2026-11-27: an untracked run file under arenas/ is an input the report reads,
    and a git status that failed is not evidence of a clean tree."""
    import subprocess
    def git(*a):
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=tmp_path,
                       check=True, capture_output=True)
    (tmp_path / "framework").mkdir()
    (tmp_path / "framework" / "m.py").write_text("x = 1\n", encoding="utf-8")
    git("init", "-q"); git("add", "-A"); git("commit", "-q", "-m", "c")
    clean = hr._git_head(tmp_path)
    runs = tmp_path / "arenas" / "a" / "runs" / "v1"
    runs.mkdir(parents=True)
    (runs / "new-player.jsonl").write_text("{}\n", encoding="utf-8")
    assert hr._git_head(tmp_path) == f"{clean} + uncommitted code changes", "an untracked input changes the numbers"
    (runs / "new-player.jsonl").unlink()
    real_run = subprocess.run

    def status_fails(cmd, *a, **k):
        if "status" in cmd:
            return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="fatal")
        return real_run(cmd, *a, **k)
    monkeypatch.setattr(subprocess, "run", status_fails)
    assert hr._git_head(tmp_path) == f"{clean} + uncommitted state unknown"


def test_a_constant_nonzero_gap_is_separated_by_the_sign_test():
    """Consult 2026-11-28 S7: model A beats B by exactly .2 on every source; the zero spread marked
    the gap degenerate and the pair "not separated" ("no separation shown")."""
    r = hr.row_for(_board_records({"m1": [0.6] * 30, "m2": [0.4] * 30, "m3": [0.1] * 30}),
                   arena_id="x-v1", version="v1", status="current")
    assert r["separated"] is True, r["gap"]
    assert r["gap"]["degenerate"] and r["gap"]["sign_p"] < r["gap"]["alpha"], r["gap"]
    tie = hr.row_for(_board_records({"m1": [0.6] * 30, "m2": [0.6] * 30}),
                     arena_id="x-v1", version="v1", status="current")
    assert tie["separated"] is False, "identical players are never separated"


def test_a_constant_nonzero_gap_is_not_rendered_as_identical_players():
    """Consult 2026-11-28 round 2 F7: the separated constant gap still printed "(identical)"."""
    r = hr.row_for(_board_records({"m1": [0.6] * 30, "m2": [0.4] * 30, "m3": [0.1] * 30}),
                   arena_id="x-v1", version="v1", status="current")
    text = hr._gap_text(r)
    assert "identical" not in text and "constant gap" in text, text
    tie = hr.row_for(_board_records({"m1": [0.6] * 30, "m2": [0.6] * 30}),
                     arena_id="x-v1", version="v1", status="current")
    assert "(identical)" in hr._gap_text(tie)
