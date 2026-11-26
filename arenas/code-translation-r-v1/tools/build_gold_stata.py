"""Build task set v2's Stata gold by RUNNING each Stata source script in Stata (d-a94716).

v1 gave the Stata tasks the gold of the SPSS-semantics reference R. That is wrong wherever
the two languages treat a missing value differently: in Stata a numeric missing (.) is larger
than every number, so `keep if hours >= 20` KEEPS the rows whose hours is missing, while SPSS
`SELECT IF (hours >= 20)` drops them. The Stata translation that reproduces Stata scored 0
on those statistics.

So for v2 the Stata gold is what Stata itself prints. For each analysis this writes a do-file
that imports the fixed dataset, runs the source script VERBATIM, and then reads the required
statistics from Stata's own stored results (r() / e()) into a JSON file. Output:
source_scripts/gold_v2/<analysis>.stata.json. Requires a local Stata (batch mode, `/e`);
the path comes from STATA_EXE or the standard install folders.

Every collector below names the Stata result it reads, so the definition of each statistic
is the Stata command's own.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ARENA_DIR = Path(__file__).resolve().parents[1]
SRC = ARENA_DIR / "source_scripts"
OUT = SRC / "gold_v2"

#: analysis -> Stata code run AFTER the verbatim source script. Each writes a `name value`
#: line through the `_put` program defined in the prologue.
COLLECTORS: dict[str, str] = {
    # summarize is variable-wise: each variable's own non-missing N (= the verbatim call).
    "descriptives": """
foreach v in age score hours {
    quietly summarize `v'
    _put mean_`v' r(mean)
    _put sd_`v' r(sd)
    _put n_`v' r(N)
}
""",
    "ttest_groups": """
quietly ttest score, by(group)
_put t_statistic r(t)
_put df r(df_t)
_put p_value r(p)
_put mean_diff (r(mu_1) - r(mu_2))
""",
    "regression_multi": """
_put coef_age _b[age]
_put coef_hours _b[hours]
_put coef_intercept _b[_cons]
_put r_squared e(r2)
_put resid_df e(df_r)
""",
    # tabulate / summarize ignore missing; counts read with count.
    "recode_transform": """
quietly count if item1_high == 1
_put n_recoded_high r(N)
quietly summarize index
_put mean_index r(mean)
quietly count if missing(item4)
_put n_missing_after r(N)
""",
    # anova keeps e(); partial F per term = (ss_k/df_k) / (rss/df_r). Terms in model order:
    # group, condition, group#condition.
    "anova_factorial": """
_put f_group ((e(ss_1)/e(df_1)) / (e(rss)/e(df_r)))
_put f_condition ((e(ss_2)/e(df_2)) / (e(rss)/e(df_r)))
_put f_interaction ((e(ss_3)/e(df_3)) / (e(rss)/e(df_r)))
_put df_resid e(df_r)
""",
    "pipeline_select_model": """
_put n_analysed e(N)
_put coef_age _b[age]
_put coef_group _b[group]
_put r_squared e(r2)
""",
    # pwcorr is pairwise per pair; correlate is casewise over ALL listed variables.
    "correlations_pairwise": """
quietly pwcorr age hours, obs
_put r_pairwise_age_hours r(rho)
_put n_pairwise_age_hours r(N)
quietly correlate age hours score
_put r_listwise_age_hours el(r(C), 2, 1)
_put n_listwise_age_hours r(N)
""",
    # fweight: r(N) is the sum of the weights over non-missing score.
    "weighted_descriptives": """
quietly summarize score [fweight=w]
_put weighted_mean_score r(mean)
_put weighted_n r(N)
""",
    # by group: summarize is per group over non-missing score.
    "split_file_groups": """
quietly summarize score if group == 1
_put mean_score_group1 r(mean)
_put n_group1 r(N)
quietly summarize score if group == 2
_put mean_score_group2 r(mean)
_put n_group2 r(N)
""",
}

PROLOGUE = """version 19
clear all
set more off
set type {storage}
import delimited using "{data}", clear varnames(1) case(preserve)
capture program drop _put
program define _put
    gettoken name 0 : 0
    file write _gold "`name' " %24.17g (`0') _n
end
"""


def find_stata() -> str:
    env = os.environ.get("STATA_EXE")
    if env and Path(env).exists():
        return env
    for root in (Path(r"C:\Program Files"), Path(r"C:\Program Files (x86)")):
        for d in sorted(root.glob("Stata*"), reverse=True):
            for exe in ("StataMP-64.exe", "StataSE-64.exe", "StataBE-64.exe", "Stata-64.exe"):
                if (d / exe).exists():
                    return str(d / exe)
    for name in ("stata-mp", "stata-se", "stata"):
        if shutil.which(name):
            return shutil.which(name)
    raise SystemExit("Stata not found (set STATA_EXE)")


def run_one(stata: str, analysis: str, data_csv: Path, storage: str = "double") -> dict:
    source = (SRC / "stata" / f"{analysis}.do").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="xlat-stata-") as tmp:
        t = Path(tmp)
        shutil.copy(data_csv, t / "data.csv")
        do = (PROLOGUE.format(data="data.csv", storage=storage)
              + 'file open _gold using "gold.txt", write replace text\n'
              + "* ---- source script, verbatim ----\n" + source + "\n"
              + "* ---- collectors ----\n" + COLLECTORS[analysis]
              + "file close _gold\n")
        (t / "harness.do").write_text(do, encoding="utf-8")
        proc = subprocess.run([stata, "/e", "do", "harness.do"], cwd=tmp,
                              capture_output=True, text=True, timeout=300)
        log = (t / "harness.log").read_text(encoding="utf-8", errors="replace") if (t / "harness.log").exists() else ""
        gold_file = t / "gold.txt"
        if not gold_file.exists():
            raise SystemExit(f"{analysis}: Stata wrote no results. Log tail:\n{log[-2000:]}")
        out = {}
        for line in gold_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                name, value = line.split(None, 1)
                out[name] = float(value)
        # A Stata error ends the do-file early with an r(###) code on its own line.
        tail = [ln.strip() for ln in log.splitlines() if ln.strip()][-3:]
        if any(ln.startswith("r(") and ln.endswith(");") for ln in tail):
            raise SystemExit(f"{analysis}: Stata stopped with an error: {tail}")
        return out


def _scorer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_xlat_scorer_gold", ARENA_DIR / "scorer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    import yaml
    catalog = yaml.safe_load((SRC / "catalog.yaml").read_text(encoding="utf-8"))
    stata = find_stata()
    OUT.mkdir(parents=True, exist_ok=True)
    for entry in catalog:
        analysis = entry["id"]
        csv = SRC / "data" / f"{entry['dataset']}.csv"
        stats = run_one(stata, analysis, csv, "double")
        # The gold imports the CSV as double (the precision R reads it at). Stata's own
        # default storage is float; the float run must agree within the scorer's tolerance,
        # or the precision choice would decide a score and the build stops.
        as_float = run_one(stata, analysis, csv, "float")
        sc = _scorer()
        for k in entry["gold_statistics"]:
            if not sc._close(as_float.get(k), stats.get(k), exact=sc.is_exact_statistic(k)):
                raise SystemExit(f"{analysis}.{k}: float storage {as_float.get(k)!r} vs double "
                                 f"{stats.get(k)!r} differ beyond the scorer tolerance")
        missing = set(entry["gold_statistics"]) - set(stats)
        if missing:
            raise SystemExit(f"{analysis}: no Stata value for {sorted(missing)}")
        stats = {k: stats[k] for k in entry["gold_statistics"]}
        for k, v in stats.items():
            if float(v).is_integer() and (k.startswith(("n_", "df")) or k.endswith(("_n", "_df", "df"))):
                stats[k] = int(v)
        (OUT / f"{analysis}.stata.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n",
                                                   encoding="utf-8", newline="\n")
        print(analysis, json.dumps(stats))


if __name__ == "__main__":
    sys.exit(main())
