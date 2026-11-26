"""Task set v2 (d-a94716): gold follows the source language, every statistic is defined,
and every restriction the prompt states is enforced (or no longer stated).

Mechanisms, one per class:
  A. A task's gold was computed under a DIFFERENT program's semantics than the task's
     source language (v1: one SPSS-semantics gold for the SPSS and the Stata task).
  B. An output field the player must report had no stated meaning.
  C. The prompt stated a restriction the harness did not enforce.

Members of A (constructs whose missing-value handling can differ between Stata, SPSS
and R), and whether the curated dataset reaches them, are enumerated in
MISSING_SEMANTICS below; the reachability claims are asserted against the data.

Watched failing 2026-11-12 with the v2 gates disabled (generator.is_v2 -> False for v2,
scorer._is_v2 -> False, PROMPT -> the v1 prompt).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from framework.publish import IN_PUBLIC_MIRROR

ARENA_DIR = Path(__file__).resolve().parents[1]
REPO = ARENA_DIR.parents[1]
PROMPT = REPO / "players" / "prompts" / "code_translation_r_v2.txt"
TASK_SET = "v2"


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


generator = _load("_xlat_generator", ARENA_DIR / "generator.py")
scorer = _load("_xlat_scorer", ARENA_DIR / "scorer.py")
r_runner = _load("_xlat_r_runner", ARENA_DIR / "r_runner.py")
needs_r = pytest.mark.skipif(r_runner.find_rscript() is None, reason="no local R")

ANALYSES = [e["id"] for e in generator._catalog()]
LANGS = ["spss", "stata"]


def _gt(analysis: str, lang: str, version: str = TASK_SET) -> dict:
    for env in generator.generate(version, 0):
        gt = generator.ground_truth(env["task_id"])
        if gt["analysis_id"] == analysis and gt["source_language"] == lang:
            return gt
    raise AssertionError(f"no {version} task for {analysis}/{lang}")


def _envs(version: str = TASK_SET) -> list[dict]:
    return list(generator.generate(version, 0))


def _rows() -> list[dict]:
    with (ARENA_DIR / "source_scripts" / "data" / "wellbeing.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- class A
#: construct -> (template, columns whose missingness it reads, reachable on this data?)
#: "reachable" = the dataset has a missing value where Stata, SPSS and R could disagree.
MISSING_SEMANTICS = {
    "keep if / SELECT IF / subset with a comparison on a missing value": ("pipeline_select_model", ["hours"], True),
    "summarize / DESCRIPTIVES variable-wise N": ("descriptives", ["age", "score", "hours"], True),
    "ttest / T-TEST on a missing outcome": ("ttest_groups", ["score"], True),
    "regress / REGRESSION listwise deletion": ("regression_multi", ["score", "age", "hours"], True),
    "pwcorr vs correlate (pairwise vs casewise)": ("correlations_pairwise", ["age", "hours", "score"], True),
    "recode of a missing source value": ("recode_transform", ["item1"], False),
    "== / replace on a missing value (99 -> missing)": ("recode_transform", ["item4"], False),
    "egen rowmean + rownonmiss vs MEAN.3": ("recode_transform", ["item1", "item2", "item3"], False),
    "anova on missing factor levels": ("anova_factorial", ["group", "condition"], False),
    "fweight / WEIGHT BY with a missing weight": ("weighted_descriptives", ["w"], False),
    "by-group / SPLIT FILE with a missing group (Stata sorts it last)": ("split_file_groups", ["group"], False),
}


def test_missing_semantics_reachability_claims_hold_on_the_data():
    """A construct marked unreachable must read only columns with no missing value."""
    rows = _rows()
    for construct, (_, cols, reachable) in MISSING_SEMANTICS.items():
        n_missing = sum(1 for r in rows for c in cols if r[c].strip() == "")
        assert (n_missing > 0) == reachable, (construct, cols, n_missing)


def test_every_template_appears_in_the_enumeration():
    assert {t for t, _, _ in MISSING_SEMANTICS.values()} == set(ANALYSES)


@pytest.mark.parametrize("analysis", ANALYSES)
@pytest.mark.parametrize("lang", LANGS)
def test_gold_comes_from_the_source_language(analysis, lang):
    gt = _gt(analysis, lang)
    if lang == "stata":
        want = json.loads((ARENA_DIR / "source_scripts" / "gold_v2" / f"{analysis}.stata.json")
                          .read_text(encoding="utf-8"))
    else:
        want = generator.load_gold(analysis)
    assert gt["gold_statistics"] == want
    assert gt.get("scoring_rules") == "v2"
    assert lang.lower() in gt.get("gold_source", "").lower() or (
        lang == "spss" and "spss" in gt.get("gold_source", "").lower())


@pytest.mark.parametrize("analysis", ANALYSES)
def test_languages_diverge_exactly_where_a_language_trap_is_declared(analysis):
    """SPSS and Stata gold differ beyond tolerance iff the Stata task declares the trap."""
    spss, stata = _gt(analysis, "spss"), _gt(analysis, "stata")
    differ = any(not scorer._close(stata["gold_statistics"][k], spss["gold_statistics"][k],
                                   exact=scorer.is_exact_statistic(k))
                 for k in spss["required_statistics"])
    declared = bool(generator.LANGUAGE_TRAPS_V2.get((analysis, "stata")))
    assert differ == declared, (analysis, spss["gold_statistics"], stata["gold_statistics"])
    if declared:
        assert set(generator.LANGUAGE_TRAPS_V2[(analysis, "stata")]) <= set(stata["mistake_kinds"])


def test_stata_pipeline_gold_keeps_the_rows_with_missing_hours():
    rows = _rows()
    kept = [r for r in rows if r["hours"].strip() == "" or float(r["hours"]) >= 20]
    complete = [r for r in kept if r["age"].strip() and r["score"].strip()]
    assert _gt("pipeline_select_model", "stata")["gold_statistics"]["n_analysed"] == len(complete) == 165
    assert _gt("pipeline_select_model", "spss")["gold_statistics"]["n_analysed"] == 161


STATA_FAITHFUL = (ARENA_DIR / "source_scripts" / "reference_r_v2" / "pipeline_select_model.stata.R")
SPSS_FAITHFUL = (ARENA_DIR / "source_scripts" / "reference_r" / "pipeline_select_model.R")


@needs_r
def test_stata_faithful_translation_scores_full_on_the_stata_task():
    res = scorer.score({"r_code": STATA_FAITHFUL.read_text(encoding="utf-8")},
                       _gt("pipeline_select_model", "stata"))
    assert res["primary"] == 1.0, res["findings"]


@needs_r
def test_spss_semantics_translation_loses_on_the_stata_task_only():
    code = SPSS_FAITHFUL.read_text(encoding="utf-8")
    assert scorer.score({"r_code": code}, _gt("pipeline_select_model", "spss"))["primary"] == 1.0
    assert scorer.score({"r_code": code}, _gt("pipeline_select_model", "stata"))["primary"] < 1.0


def _reference(analysis: str, lang: str) -> Path:
    own = ARENA_DIR / "source_scripts" / "reference_r_v2" / f"{analysis}.{lang}.R"
    return own if own.exists() else ARENA_DIR / "source_scripts" / "reference_r" / f"{analysis}.R"


@needs_r
@pytest.mark.parametrize("analysis", ANALYSES)
@pytest.mark.parametrize("lang", LANGS)
def test_reference_oracle_scores_full_on_every_v2_task(analysis, lang):
    """The reference_oracle pass bar: the language's reference scores 1.0 on its task."""
    gt = _gt(analysis, lang)
    res = scorer.score({"r_code": _reference(analysis, lang).read_text(encoding="utf-8")}, gt)
    assert res["primary"] == 1.0, res["findings"]
    assert scorer.formula_id_for(gt) == scorer.FORMULA_ID_V2


# --------------------------------------------------------------------------- class B
@pytest.mark.parametrize("analysis", ANALYSES)
@pytest.mark.parametrize("lang", LANGS)
def test_every_required_statistic_is_defined_in_the_input(analysis, lang):
    env = next(e for e in _envs() if generator.ground_truth(e["task_id"])["analysis_id"] == analysis
               and e["input"]["source_language"] == lang)
    defs = env["input"].get("statistic_definitions") or {}
    assert set(defs) == set(env["input"]["required_statistics"])
    assert all(isinstance(v, str) and len(v.strip()) >= 15 for v in defs.values()), defs


def test_n_missing_after_is_defined_as_the_count_including_the_99_code():
    env = next(e for e in _envs() if "recode_transform" in e["task_id"])
    text = (env["input"].get("statistic_definitions") or {}).get("n_missing_after", "")
    assert "item4" in text and "99" in text and "missing" in text


def test_a_held_out_statistic_with_no_definition_is_an_error_not_a_blank():
    with pytest.raises(ValueError):
        generator.statistic_definitions(None, ["t_statistic", "some_unknown_statistic"])
    assert set(generator.statistic_definitions(None, ["t_statistic", "df", "p_value", "mean_diff"]))


def test_v2_task_ids_never_carry_a_held_out_case_name():
    for case in ("paired-ttest-repeated", "x"):
        assert case not in generator._opaque_case_id(case)


# --------------------------------------------------------------------------- class C
DISALLOWED = 'suppressMessages(library(psych))\nout <- list(mean_age = mean(data$age, na.rm = TRUE))\ncat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 10))\n'
RECOMMENDED = 'suppressMessages(library(MASS))\nout <- list(mean_age = mean(data$age, na.rm = TRUE))\ncat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 10))\n'
ALLOWED = 'suppressMessages(library(dplyr))\nout <- list(mean_age = mean(data$age, na.rm = TRUE))\ncat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 10))\n'


@needs_r
def test_a_package_outside_the_prompts_list_fails_as_not_executing():
    res = scorer.score({"r_code": DISALLOWED}, _gt("descriptives", "spss"))
    assert res["primary"] == 0.0
    assert res["breakdown"]["execution_rate"] == 0.0
    assert any("disallowed_package" in f["detail"] and "psych" in f["detail"] for f in res["findings"])


@needs_r
@pytest.mark.parametrize("code", [RECOMMENDED, ALLOWED], ids=["recommended-MASS", "listed-dplyr"])
def test_a_package_the_prompt_allows_still_runs(code):
    res = scorer.score({"r_code": code}, _gt("descriptives", "spss"))
    assert res["breakdown"]["execution_rate"] == 1.0, res["findings"]


NAMESPACED = '''d <- haven::zap_labels(data)
out <- list(mean_age = mean(d$age, na.rm = TRUE))
cat(jsonlite::toJSON(out, auto_unbox = TRUE))
'''
INSTALLS = '''install.packages("doesnotexist")
out <- list(mean_age = mean(data$age, na.rm = TRUE))
cat(jsonlite::toJSON(out, auto_unbox = TRUE))
'''
JMV = "jmv::descriptives(data = data, vars = c('AGE', 'SCORE'), mean = TRUE, sd = TRUE, missing = TRUE)\n"


@needs_r
@pytest.mark.parametrize("code,pkg", [(NAMESPACED, "haven"), (INSTALLS, "install.packages")],
                         ids=["pkg-colon-colon", "install-packages"])
def test_every_way_of_reaching_another_package_is_refused(code, pkg):
    res = scorer.score({"r_code": code}, _gt("descriptives", "spss"))
    assert res["breakdown"]["execution_rate"] == 0.0
    assert any("disallowed_package" in f["detail"] and pkg in f["detail"] for f in res["findings"])


@needs_r
def test_an_allowed_package_is_not_charged_for_what_it_loads_itself():
    """jmv loads psych, tidyr, fastmap ... on its own; the player named only jmv."""
    res = scorer.score({"r_code": JMV}, _gt("descriptives", "spss"))
    assert res["primary"] == 1.0, res["findings"]


@needs_r
def test_v1_scoring_still_has_no_package_gate():
    res = scorer.score({"r_code": DISALLOWED}, _gt("descriptives", "spss", "v1"))
    assert res["breakdown"]["execution_rate"] == 1.0, res["findings"]
    assert scorer.formula_id_for(_gt("descriptives", "spss", "v1")) == scorer.FORMULA_ID


def _prompt() -> str:
    return PROMPT.read_text(encoding="utf-8")


def test_prompt_package_list_is_exactly_the_harness_allowlist():
    text = _prompt()
    m = re.search(r"Packages:(.*?)\n\s*\n", text, re.S)
    assert m, "the prompt names no package list"
    for pkg in r_runner.ALLOWED_PACKAGES_V2:
        assert re.search(rf"\b{re.escape(pkg)}\b", m.group(1)), pkg
    assert "base and recommended" in m.group(1)


def test_prompt_states_no_unenforced_output_restriction():
    text = _prompt()
    assert "Print exactly one JSON object" not in text      # the harvester accepts other forms
    assert '"confidence"' not in text                       # the scorer never reads it
    assert "statistic_definitions" in text


def test_prompt_says_a_hard_coded_path_will_not_exist():
    assert "will not exist" in _prompt()


@needs_r
def test_a_hard_coded_path_does_not_execute():
    code = 'd <- read.csv("wellbeing.csv")\nout <- list(mean_age = mean(d$age, na.rm = TRUE))\ncat(jsonlite::toJSON(out, auto_unbox = TRUE))\n'
    res = scorer.score({"r_code": code}, _gt("descriptives", "spss"))
    assert res["breakdown"]["execution_rate"] == 0.0


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (ARENA_DIR / "task_sets" / "v1" / "_held_out").is_dir(),
                    reason="the held-out R cases corpus is not in the public mirror -- NOT verified here")
def test_v2_held_out_ids_carry_no_seed_and_private_never_falls_back_to_the_public_matrix(monkeypatch):
    """Consult 2026-11-12 #1: v2 private ids carried the 128-bit seed, and without the
    real scripts the private split was the public matrix with public gold."""
    g = generator
    seed = 2**127 + 12345
    if g._held_out_cases():
        ids = [e["task_id"] for e in g.generate("v2", seed, "private")]
        assert ids and all(str(seed) not in t and t.endswith("-private") for t in ids)
    monkeypatch.setattr(g, "_held_out_cases", lambda: [])
    with pytest.raises(FileNotFoundError, match="never falls back"):
        list(g.generate("v2", seed, "private"))
    assert list(g.generate("v1", seed, "private"))  # v1 behaviour unchanged
