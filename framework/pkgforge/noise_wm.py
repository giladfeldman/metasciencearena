"""Package family `noise_wm`: a within-subject experiment (background noise x working memory).

Three conditions (quiet, white noise, babble), 36 recruited, 2 excluded, 34 analysed.
DVs: span (digit span), accuracy (% correct), effort (1-7 rating). Analyses: one-way
repeated-measures ANOVA per DV, Bonferroni-corrected paired t-tests for span.

`build(seed, planted)` returns the package files and a gold record. `planted` is a subset of
PLANTABLE; the clean twin is planted=().
"""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass

import numpy as np
from scipy import stats

from framework.paperforge import apa
from framework.paperforge.docbuild import Doc

CONDS = ("quiet", "white", "babble")
ORDERS = ("Q-W-B", "Q-B-W", "W-Q-B", "W-B-Q", "B-Q-W", "B-W-Q")  # full counterbalancing, cycled
LABEL = {"quiet": "quiet", "white": "white noise", "babble": "babble"}
PLANTABLE = (
    "multiplicity_mislabel", "descriptive_mismatch", "missing_variable", "code_cannot_run",
    "sample_size_inconsistency", "out_of_range_value", "indirect_identifiers", "statistic_inconsistent",
)
N_RECRUITED, N_EXCLUDED = 36, 2


# ---------------------------------------------------------------- simulation + analysis
def simulate(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = N_RECRUITED
    subj = rng.normal(0, 0.9, n)
    span = {c: np.round(5.6 + subj + e + rng.normal(0, 0.75, n), 2)
            for c, e in zip(CONDS, (0.0, -0.45, -0.30))}
    acc_subj = rng.normal(0, 5, n)
    acc = {c: np.clip(np.round(82 + acc_subj + e + rng.normal(0, 6, n), 1), 0, 100)
           for c, e in zip(CONDS, (0.0, -2.0, -3.5))}
    eff_subj = rng.normal(0, 0.8, n)
    eff = {c: np.clip(np.round(3.6 + eff_subj + e + rng.normal(0, 1.0, n)), 1, 7).astype(int)
           for c, e in zip(CONDS, (0.0, 0.4, 0.6))}
    attn = np.ones(n, dtype=int)
    attn[rng.choice(n, N_EXCLUDED, replace=False)] = 0
    age = rng.integers(18, 41, n)
    female = rng.random(n) < 0.6
    return {"span": span, "acc": acc, "eff": eff, "attn": attn, "age": age, "female": female}


def rm_anova(cols: list[np.ndarray]) -> dict:
    y = np.column_stack(cols)
    n, k = y.shape
    gm = y.mean()
    ss_c = n * ((y.mean(0) - gm) ** 2).sum()
    ss_s = k * ((y.mean(1) - gm) ** 2).sum()
    ss_t = ((y - gm) ** 2).sum()
    ss_e = ss_t - ss_c - ss_s
    df1, df2 = k - 1, (k - 1) * (n - 1)
    f = (ss_c / df1) / (ss_e / df2)
    return {"F": f, "df1": df1, "df2": df2, "p": float(stats.f.sf(f, df1, df2)),
            "eta2p": ss_c / (ss_c + ss_e)}


def analyse(sim: dict) -> dict:
    keep = sim["attn"] == 1
    out = {"n": int(keep.sum())}
    for dv in ("span", "acc", "eff"):
        cols = [sim[dv][c][keep].astype(float) for c in CONDS]
        out[dv] = {"anova": rm_anova(cols),
                   "desc": {c: (float(x.mean()), float(x.std(ddof=1))) for c, x in zip(CONDS, cols)}}
    pairs = {}
    for a, b in (("quiet", "white"), ("quiet", "babble"), ("white", "babble")):
        t = stats.ttest_rel(sim["span"][a][keep], sim["span"][b][keep])
        pairs[f"{a}-{b}"] = {"t": float(t.statistic), "df": out["n"] - 1, "p": float(t.pvalue),
                             "p_bonf": min(1.0, 3 * float(t.pvalue))}
    out["span_pairs"] = pairs
    return out


def prose_holds(r: dict) -> bool:
    """Every fixed sentence of the CLEAN paper is true of these results (no unplanted error):
    span omnibus significant; quiet > white, Bonferroni p < .05; quiet > babble with unadjusted
    p in (.01, .045) but Bonferroni p > .05 (the multiplicity plant needs this); white vs babble
    Bonferroni p > .05; accuracy omnibus significant with quiet above both noise conditions."""
    qw, qb, wb = (r["span_pairs"][k] for k in ("quiet-white", "quiet-babble", "white-babble"))
    acc = r["acc"]["desc"]
    return (r["span"]["anova"]["p"] < 0.01
            and qw["t"] > 0 and qw["p_bonf"] < 0.05
            and qb["t"] > 0 and 0.01 < qb["p"] < 0.045 and qb["p_bonf"] > 0.05
            and wb["p_bonf"] > 0.05
            and 0.005 < r["acc"]["anova"]["p"] < 0.04 and r["acc"]["anova"]["F"] >= 3.5
            and acc["quiet"][0] > acc["white"][0] and acc["quiet"][0] > acc["babble"][0])


def find_seed(start: int = 1) -> int:
    for s in range(start, start + 20000):
        if prose_holds(analyse(simulate(s))):
            return s
    raise RuntimeError("no seed found")


# ---------------------------------------------------------------- package rendering
def _csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _transpose_digits(s: str) -> str:
    """'1.24' -> '1.42': swap the two decimals (the error class of a typed table)."""
    i = s.index(".")
    return s[: i + 1] + s[i + 2] + s[i + 1] + s[i + 3:]


def build(seed: int, planted: tuple[str, ...] = ()) -> tuple[dict[str, str], dict]:
    bad = set(planted) - set(PLANTABLE)
    if bad:
        raise ValueError(f"unknown planted error(s): {sorted(bad)}")
    P = set(planted)
    sim = simulate(seed)
    r = analyse(sim)
    if not prose_holds(r):
        raise ValueError(f"seed {seed}: the fixed prose would be false of the data (unplanted error)")
    gold = {"family": "noise_wm", "seed": seed, "planted": [], "n_analysed": r["n"]}

    def plant(kind, where, printed, correct, conclusion_changing, note):
        gold["planted"].append({"id": f"P-{len(gold['planted']) + 1:02d}", "kind": kind, "where": where,
                                "printed": printed, "correct": correct,
                                "conclusion_changing": conclusion_changing, "note": note})

    # ----- data file
    rows = []
    rng = np.random.default_rng(seed + 7)
    for i in range(N_RECRUITED):
        row = {"id": f"S{i + 1:03d}", "age": int(sim["age"][i]), "gender": "F" if sim["female"][i] else "M",
               "attention_check": int(sim["attn"][i]), "order": ORDERS[i % 6]}
        for c in CONDS:
            row[f"span_{c}"] = f"{sim['span'][c][i]:.2f}"
        for c in CONDS:
            row[f"acc_{c}"] = f"{sim['acc'][c][i]:.1f}"
        for c in CONDS:
            row[f"effort_{c}"] = int(sim["eff"][c][i])
        if "indirect_identifiers" in P:
            row["date_of_birth"] = f"{2026 - int(sim['age'][i]) - 1}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"
            row["postcode"] = f"{rng.choice(['6020', '6010', '6060', '6063', '6071'])}"
        rows.append(row)
    if "missing_variable" in P:
        for row in rows:
            for c in CONDS:
                del row[f"acc_{c}"]
        plant("missing_variable", "data/noise_wm.csv", "no acc_* columns", "acc_quiet, acc_white, acc_babble",
              False, "the accuracy ANOVA reported in the paper cannot be recomputed from the deposit")
    if "out_of_range_value" in P:
        # an included participant's effort rating becomes 8 on a 1-7 scale; the PAPER is then computed on
        # the deposited value, so the printed effort statistics match the data and the error is the datum
        j = int(np.flatnonzero(sim["attn"] == 1)[3])
        for row in rows:
            if row["id"] == f"S{j + 1:03d}":
                row["effort_babble"] = 8
        sim["eff"]["babble"] = sim["eff"]["babble"].copy()
        sim["eff"]["babble"][j] = 8
        r = analyse(sim) | {"span_pairs": r["span_pairs"]}
        plant("out_of_range_value", f"data/noise_wm.csv row id=S{j + 1:03d}, effort_babble", "8",
              "a value within 1-7", False, "the paper states effort was rated on a 1-7 scale")
    if "indirect_identifiers" in P:
        plant("indirect_identifiers", "data/noise_wm.csv columns date_of_birth, postcode", "present", "absent",
              False, "date of birth + postcode in a public deposit are indirect identifiers")
    files = {"data/noise_wm.csv": _csv(rows)}

    # ----- analysis script (authors' code)
    path = "data/noise_wm_final.csv" if "code_cannot_run" in P else "data/noise_wm.csv"
    if "code_cannot_run" in P:
        plant("code_cannot_run", "code/analysis.R line 4", f"read.csv('{path}')", "read.csv('data/noise_wm.csv')",
              False, "the script reads a file that is not in the deposit, so it stops at line 4")
    acc_desc = "" if "missing_variable" in P else 'print(desc("acc")); '
    acc_block = "" if "missing_variable" in P else "\n# accuracy\nprint(rm('acc'))\n"
    files["code/analysis.R"] = f"""# Analysis script for "Background noise and working memory" (run from the package root)
# R >= 4.0, base R only. Prints Table 1 and every test reported in the Results.
d <- read.csv("{path}")
d <- d[d$attention_check == 1, ]
cat("N analysed:", nrow(d), "\\n")
long <- function(dv) {{
  data.frame(id = factor(rep(d$id, 3)), cond = factor(rep(c("quiet", "white", "babble"), each = nrow(d))),
             y = c(d[[paste0(dv, "_quiet")]], d[[paste0(dv, "_white")]], d[[paste0(dv, "_babble")]]))
}}
rm <- function(dv) {{
  s <- summary(aov(y ~ cond + Error(id / cond), data = long(dv)))[["Error: id:cond"]][[1]]
  c(F = round(s[1, "F value"], 2), df1 = s[1, "Df"], df2 = s[2, "Df"], p = round(s[1, "Pr(>F)"], 3),
    eta2p = round(s[1, "Sum Sq"] / (s[1, "Sum Sq"] + s[2, "Sum Sq"]), 2))
}}
desc <- function(dv) sapply(c("quiet", "white", "babble"), function(c) {{
  x <- d[[paste0(dv, "_", c)]]; c(M = round(mean(x), 2), SD = round(sd(x), 2)) }})
# Table 1
print(desc("span")); {acc_desc}print(desc("effort"))
# span: omnibus, then paired t-tests with Bonferroni correction for three comparisons
print(rm("span"))
pair <- function(a, b) {{ t <- t.test(d[[paste0("span_", a)]], d[[paste0("span_", b)]], paired = TRUE)
  c(t = round(unname(t$statistic), 2), df = unname(t$parameter), p = t$p.value) }}
pw <- rbind(quiet_white = pair("quiet", "white"), quiet_babble = pair("quiet", "babble"),
            white_babble = pair("white", "babble"))
pw <- cbind(pw, p_bonferroni = p.adjust(pw[, "p"], "bonferroni"))
pw[, "p"] <- round(pw[, "p"], 3); pw[, "p_bonferroni"] <- round(pw[, "p_bonferroni"], 3)
print(pw)
{acc_block}
# effort
print(rm("effort"))
"""
    files["README.txt"] = ("Background noise and working memory - data and code\n\n"
                           "data/noise_wm.csv   one row per recruited participant (attention_check 0 = excluded)\n"
                           "code/analysis.R     reproduces Table 1 and every test in the Results\n"
                           "Columns: span_* digit span; acc_* percent correct; effort_* rating 1 (very low) to 7 "
                           "(very high); _quiet/_white/_babble = condition; order = condition order "
                           "(Q quiet, W white noise, B babble).\n")

    # ----- paper
    n = r["n"]
    sa, aa, ea = r["span"]["anova"], r["acc"]["anova"], r["eff"]["anova"]
    qb, qw, wb = (r["span_pairs"][k] for k in ("quiet-babble", "quiet-white", "white-babble"))

    n_abstract = n
    if "sample_size_inconsistency" in P:
        n_abstract = N_RECRUITED
        plant("sample_size_inconsistency", "Abstract, sentence 2", f"{N_RECRUITED} adults", f"{n} adults",
              False, "the abstract states 36 analysed; the Method excludes 2 and every df implies 34")

    def p_pair(x):
        return x["p_bonf"]
    qb_p_print = qb["p_bonf"]
    babble_claim_sig = False
    if "multiplicity_mislabel" in P:
        qb_p_print = qb["p"]
        babble_claim_sig = True
        plant("multiplicity_mislabel", "Results, span pairwise paragraph",
              apa.p_value(qb["p"]), apa.p_value(qb["p_bonf"]), True,
              "described as Bonferroni-corrected but printed unadjusted; the claim that babble impairs span "
              "relative to quiet rests on it (Abstract and Discussion)")

    acc_F_print = aa["F"]
    if "statistic_inconsistent" in P:
        acc_F_print = float(_transpose_digits(apa.num(aa["F"])))
        plant("statistic_inconsistent", "Results, accuracy ANOVA",
              apa.f_test(acc_F_print, aa["df1"], aa["df2"], aa["p"]),
              apa.f_test(aa["F"], aa["df1"], aa["df2"], aa["p"]), False,
              "F digits transposed; the printed p belongs to the true F")

    d = Doc()
    d.heading("Background Noise Impairs Working Memory Span: A Within-Subject Experiment")
    d.heading("Abstract")
    babble_abs = ("Span was also lower under babble than in quiet." if babble_claim_sig else
                  "The difference between babble and quiet did not survive correction for multiple comparisons.")
    d.para("Open-plan workplaces expose people to background noise, but its effect on working memory is debated.",
           f"In a within-subject experiment, {n_abstract} adults completed a digit-span task, an accuracy task "
           "and an effort rating in quiet, white-noise and babble conditions.",
           f"Condition affected span, {apa.f_test(sa['F'], sa['df1'], sa['df2'], sa['p'])}.",
           f"Span was lower under white noise than in quiet (Bonferroni-corrected {apa.p_value(qw['p_bonf'])}).",
           babble_abs,
           "Data and code are openly available.")
    d.heading("Method")
    d.para(f"We recruited {N_RECRUITED} adults from a university participant pool. "
           "As preregistered, participants who failed an instructed-response attention check (an item asking "
           "them to select 'strongly disagree') were excluded. "
           f"{N_EXCLUDED} failed the attention check and were excluded, leaving {n} for analysis "
           f"(age M = {apa.num(float(sim['age'][sim['attn'] == 1].mean()))} years; "
           f"{int(sim['female'][sim['attn'] == 1].sum())} women).",
           "Each participant completed all three conditions in counterbalanced order: quiet, white noise "
           "(65 dB) and multi-talker babble (65 dB).",
           "Span was the longest correctly recalled digit sequence, averaged over trials. Accuracy was the "
           "percentage of correct responses on a recognition task. Effort was rated on a scale from 1 (very low) "
           "to 7 (very high).",
           "Each outcome was analysed with a one-way repeated-measures ANOVA. Pairwise comparisons for span used "
           "paired t-tests with Bonferroni correction for three comparisons. The alpha level was .05.")
    d.heading("Results")
    # Table 1
    tbl = ["Table 1", "Descriptive statistics by condition (M, SD)", "Outcome    Quiet          White noise    Babble"]
    printed_sd = {}
    for dv, name in (("span", "Span"), ("acc", "Accuracy"), ("eff", "Effort")):
        cells = []
        for c in CONDS:
            m, sd = r[dv]["desc"][c]
            sd_s = apa.num(sd)
            if dv == "span" and c == "white" and "descriptive_mismatch" in P:
                wrong = _transpose_digits(sd_s)
                if wrong == sd_s:
                    raise RuntimeError("transposition is a no-op for this seed")
                plant("descriptive_mismatch", "Table 1, Span, white noise, SD", wrong, sd_s, False,
                      "two decimals transposed")
                sd_s = wrong
            printed_sd[(dv, c)] = sd_s
            cells.append(f"{apa.num(m)} ({sd_s})")
        tbl.append(f"{name:<10} " + "   ".join(f"{x:<12}" for x in cells))
    d.raw("\n".join(tbl))
    d.para(f"Condition affected span, {apa.f_test(sa['F'], sa['df1'], sa['df2'], sa['p'])}, "
           f"partial eta squared = {apa.bounded(sa['eta2p'])}.",
           f"Bonferroni-corrected pairwise comparisons showed lower span under white noise than in quiet, "
           f"{apa.t_test(qw['t'], qw['df'], qw['p_bonf'])}.",
           (f"Span was also lower under babble than in quiet, "
            f"t({qb['df']}) = {apa.num(qb['t'])}, {apa.p_value(qb_p_print)}." if babble_claim_sig else
            f"Babble and quiet did not differ after correction, "
            f"t({qb['df']}) = {apa.num(qb['t'])}, {apa.p_value(qb_p_print)}."),
           f"White noise and babble did not differ, {apa.t_test(wb['t'], wb['df'], wb['p_bonf'])}.")
    if True:
        d.para(f"Condition affected accuracy, {apa.f_test(acc_F_print, aa['df1'], aa['df2'], aa['p'])}, "
               f"partial eta squared = {apa.bounded(aa['eta2p'])}.",
               f"Condition {'affected' if ea['p'] < .05 else 'did not affect'} rated effort, "
               f"{apa.f_test(ea['F'], ea['df1'], ea['df2'], ea['p'])}.")
    d.heading("Discussion")
    d.para("Background noise reduced working-memory span, and white noise did so reliably.",
           ("Babble had a comparable effect, which suggests that speech-like noise is as disruptive as "
            "broadband noise." if babble_claim_sig else
            "Whether babble is as disruptive as white noise remains open: its difference from quiet did not "
            "survive correction."),
           "Condition also affected recognition accuracy in the omnibus test; pairwise accuracy contrasts were "
           "not tested.")
    d.heading("Data availability")
    d.para("The data (data/noise_wm.csv) and the analysis script (code/analysis.R) are deposited with this "
           "article and reproduce every reported result.")
    files["paper/paper.txt"] = d.render()
    gold["n_planted"] = len(gold["planted"])
    gold["truth"] = json.loads(json.dumps({
        "span_anova": sa, "acc_anova": aa, "effort_anova": ea, "span_pairs": r["span_pairs"],
        "desc": {dv: {c: r[dv]["desc"][c] for c in CONDS} for dv in ("span", "acc", "eff")}}))
    return files, gold
