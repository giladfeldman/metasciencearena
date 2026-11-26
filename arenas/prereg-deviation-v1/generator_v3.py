"""Task set v3 of prereg-deviation-v1: narrative preregistration / short-paper pairs.

Why v3 exists (owner, 2026-11-12, after the Hackathon 1 class): the v1/v2 tasks
were 16 one-line sentences matched line by line, each sentence drawn from a
different study, with 0-3 of 16 dimensions deviating. A reader could solve them by
diffing lines, and "Consistent" was right most of the time.

v3 changes the construct, not just the wording:

* ONE coherent study per task (catalogs/v3_studies.yaml), run through an OSF-style
  preregistration (headed sections) and a short APA-style paper (Abstract,
  Introduction, Method, Results, Discussion). Information sits where a real paper
  puts it, not on the line opposite its counterpart.
* Every task assesses 8-10 of the 16 dimensions, and 30-70% of them deviate
  (the count is drawn uniformly from ceil(0.3k)..floor(0.7k)). About half of the
  deviations are SUBTLE (a changed cut-off, a stopping rule, a disclosed change,
  an age range that breaks the plan's limit) and half CLEAR.
* Consistent dimensions are always reworded, and about half of them are TRAPS that
  look like deviations but are not (exclusions that leave exactly the planned N,
  a pre-specified fallback that was triggered, a sensitivity analysis next to the
  planned one, an interaction labelled exploratory as planned).
* The paper's numbers follow from its own choices: the abstract's N is the
  reported N, a one-tailed test halves p, a switched outcome is the one in the
  results. Test statistics are computed (exact t distribution), not typed.
* results_leakage / analysis_contingency / hypothesis_directionality now sit where
  the prompt says they do: leakage and an unresolved contingency are defects of the
  PLAN; directionality is an exploratory plan reported as a directional prediction.

Parity: the STRUCTURE of task i (which dimensions, which deviate, clear or subtle,
two-arm or follow-up design) depends only on i, so the revealed and private
splits hold identical deviation-kind counts (count_tolerance 0). Everything else
(study, numbers, phrasing) comes from the split's seed.
"""
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

import yaml

ARENA_DIR = Path(__file__).resolve().parent
STUDIES_PATH = ARENA_DIR / "catalogs" / "v3_studies.yaml"

N_TASKS = 40
#: Display order of rows (the human form and the player's `dimensions` list).
DIM_ORDER = [
    "sample_size", "data_source", "inclusion_criteria", "exclusion_criteria",
    "missing_data", "hypotheses", "manipulated_variables", "measured_variables",
    "transformations", "statistical_model", "randomization",
    "primary_outcome_timepoint", "results_leakage", "analysis_contingency",
    "hypothesis_directionality", "focal_effect",
]
KIND = {
    "sample_size": "sample_size_change", "data_source": "data_source_change",
    "inclusion_criteria": "inclusion_criteria_change",
    "exclusion_criteria": "exclusion_criteria_change",
    "missing_data": "missing_data_handling_change", "hypotheses": "hypothesis_change",
    "manipulated_variables": "manipulated_variable_change",
    "measured_variables": "outcome_switch", "transformations": "transformation_change",
    "statistical_model": "statistical_model_change",
    "randomization": "randomization_method_change",
    "primary_outcome_timepoint": "primary_outcome_switch",
    "results_leakage": "posthoc_results_leak",
    "analysis_contingency": "unresolved_contingency",
    "hypothesis_directionality": "nondirectional_as_confirmatory",
    "focal_effect": "maineffect_to_interaction",
}
FOLLOWUP_ONLY = {"primary_outcome_timepoint"}
DEVIATION_SHARE = (0.30, 0.70)
SUBTLE_SHARE = 0.5


def _seed_int(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:16], 16)


def load_studies() -> list[dict]:
    with STUDIES_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- structure
def structure(i: int) -> dict:
    """The seed-independent skeleton of task i: design, dimensions, modes."""
    r = random.Random(_seed_int("prereg-deviation-v3-structure", i))
    followup = i % 2 == 1
    pool = [d for d in DIM_ORDER if followup or d not in FOLLOWUP_ONLY]
    k = r.choice([8, 9, 10])
    dims = sorted(r.sample(pool, k), key=DIM_ORDER.index)
    lo, hi = math.ceil(DEVIATION_SHARE[0] * k), math.floor(DEVIATION_SHARE[1] * k)
    n_dev = r.randint(lo, hi)
    deviating = set(r.sample(dims, n_dev))
    modes = {d: (("subtle" if r.random() < SUBTLE_SHARE else "clear") if d in deviating else "consistent")
             for d in dims}
    return {"followup": followup, "dims": dims, "modes": modes}


def tier_of(modes: dict) -> int:
    dev = [m for m in modes.values() if m != "consistent"]
    if dev and all(m == "subtle" for m in dev):
        return 4
    if dev and all(m == "clear" for m in dev):
        return 5
    return 6


# --------------------------------------------------------------------------- statistics
def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-30 else 1e-30
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-30 else 1e-30
        de = d * c
        h *= de
        if abs(de - 1.0) < 3e-14:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_p_two_tailed(t: float, df: float) -> float:
    """Exact two-tailed p for Student's t (regularised incomplete beta)."""
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def t_crit(df: float, alpha_two: float = 0.05) -> float:
    """Two-tailed critical t: the t whose two-tailed p equals alpha_two."""
    lo, hi = 0.0, 60.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if t_p_two_tailed(mid, df) > alpha_two:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def fmt_ci(x: float) -> str:
    """CI bound; a bound that would print as 0.00 or -0.00 keeps a third decimal."""
    if abs(x) >= 0.005:
        return f"{x:.2f}"
    # Near p = .05 a bound sits at about 0: keep decimals until it shows its sign (round 5).
    k = 3
    while round(x, k) == 0 and k < 6:
        k += 1
    return f"{x:.{k}f}"


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "p < .001"
    if 0.0495 <= p < 0.0505:
        # ".050" would not say which side of alpha = .05 the test fell (round 5).
        k = 4
        while round(p, k) == 0.05 and k < 7:
            k += 1
        return "p = " + f"{p:.{k}f}".lstrip("0")
    return "p = " + f"{p:.3f}".lstrip("0")


def f2(x: float) -> str:
    return f"{x:.2f}"


# --------------------------------------------------------------------------- helpers
def _would(s: str) -> str:
    return s.replace(" will ", " would ")


def _will(s: str) -> str:
    return s.replace(" would ", " will ")


_PAST = ((" who have ", " who had "), (" who drink ", " who drank "), (" who report ", " who reported "),
         (" and own ", " and owned "))


def _past(x: str) -> str:
    """Catalog inclusion phrases are written for the plan (present tense); the paper
    reports them in the past (round 4: 'adults aged 18 to 40 who have not studied')."""
    x = " " + x
    for a, b in _PAST:
        x = x.replace(a, b)
    return x[1:]


def _cap(x: str) -> str:
    return x[0].upper() + x[1:]


def _bare(dv: str) -> str:
    """'the contribution rate' -> 'contribution rate' (for 'baseline ...')."""
    return dv[4:] if dv.startswith("the ") else dv


_BASE = {"estimated": "estimate", "wrote": "write", "completed": "complete", "chose": "choose",
         "read": "read", "attended": "attend", "used": "use", "received": "receive"}


def _future(task: str) -> str:
    """The catalog's past-tense procedure as a plan ('will ...')."""
    first, rest = task.split(" ", 1)
    rest = (rest.replace(" and then rated ", " and then rate ").replace(" and rated ", " and rate ")
            .replace(" and then reported ", " and then report ").replace(" could then ", " can then "))
    return _BASE[first] + " " + rest


def _cond(s: dict) -> list[str]:
    return [s["A"], s["B"]] + ([s["C"]] if s.get("C") else [])


def _plan_values(s: dict, followup: bool, r: random.Random) -> dict:
    three_arm = bool(s.get("C"))
    if followup:
        n = r.choice([160, 180, 200, 240, 280])
    elif three_arm:
        n = r.choice([180, 240, 300, 360])
    else:
        n = r.choice([150, 180, 200, 240, 300])
    arms = 3 if three_arm else 2
    power = r.choice([80, 90, 95])
    z = {80: 0.8416, 90: 1.2816, 95: 1.6449}[power]
    per = n / arms * (0.8 if followup else 1.0)
    d_target = math.sqrt(2 * (1.96 + z) ** 2 / per)
    return {
        "n": n, "arms": arms, "power": power, "d_target": d_target,
        "age_hi": r.choice([40, 55, 60, 65, 70]),
        "n_excl": r.randint(7, 26), "pay": r.choice(["£2.50", "£3.00", "£9 per hour"]),
        "attrition_pct": r.randint(12, 31),
        "d_true": round(r.choice([0.08, 0.14, 0.22, 0.28, 0.35, 0.45]) + r.uniform(-0.04, 0.04), 3),
        "inter": round(r.choice([0.06, 0.18, 0.24, 0.31]) + r.uniform(-0.04, 0.04), 3),
        "item_drop": r.randint(2, 5) if (s.get("n_items") or 0) >= 5 else 2,
        # R4-1: hypothesis-guessers excluded on top of n_excl (lab, subtle exclusion)
        "n_guess": r.randint(3, 9),
        # R4-20: shift both means so two tasks on one study do not print the same M
        "m_shift": r.uniform(-0.12, 0.12),
    }


# --------------------------------------------------------------------------- dimensions
# Each renderer returns (prereg_parts, paper_parts) as lists of (section, text) and
# may write facts into ctx for the composer (results, abstract, discussion).
# Paper sections: intro, participants, design, measures, analysis, results, discussion.
# Prereg sections: hyp, design, sampling, variables, analysis.

def d_sample_size(s, P, ctx, mode, r):
    n, fu = P["n"], ctx["followup"]
    per = n // P["arms"]
    basis = (f"An a priori power analysis indicated that {n} participants ({per} per condition"
             + (", allowing for 20% attrition" if fu else "")
             + f") give {P['power']}% power to detect d = {P['d_target']:.2f} for the focal contrast (two-tailed α = .05).")
    if fu:
        pre = [("sampling", f"We will randomise {n} participants, {per} per condition."), ("sampling", basis)]
    else:
        pre = [("sampling", f"Data collection will stop as soon as {n} participants have met all inclusion and exclusion criteria."),
               ("sampling", basis)]
    x = P["n_excl"]
    if not fu and s["dv_type"] != "rt" and ctx["modes"].get("exclusion_criteria") == "subtle":
        x += P["n_guess"]  # d_exclusion reports these as "{c} more who correctly guessed"
    arms_p = ctx["arms_paper"]
    # Per-condition counts are printed only when the paper has the planned number of
    # arms (blind check 2026-11-12: an added control arm sat next to "100 per condition").
    pc = (lambda m: f" ({m // arms_p} per condition)") if arms_p == P["arms"] else (lambda m: "")
    if mode == "consistent":
        if fu:
            screened = n + r.randint(40, 120)
            options = [f"Of {screened} people screened, {n} were eligible and were randomised{pc(n)}.",
                       f"We randomised {n} participants{pc(n)}, as planned."]
            # "screened ... eligible" means nothing once any adult could take part
            kept = "inclusion_criteria" in ctx.get("rendered", ()) and ctx["modes"].get("inclusion_criteria", "consistent") != "clear"
            paper = [("participants", r.choice(options) if kept else options[1])]
        else:
            paper = [("participants", r.choice([
                f"In total, {n + x} people took part; after exclusions, {n} participants remained, the preregistered target.",
                f"Recruitment continued until {n} participants met all criteria, which required {n + x} people to take part.",
            ]))]
        ctx["N"] = n
    elif mode == "clear":
        n2 = int(round(n * r.uniform(0.55, 0.72) / arms_p)) * arms_p
        if fu:
            paper = [("participants", f"We randomised {n2} participants{pc(n2)}.")]
        else:
            paper = [("participants", f"In total, {n2 + x} people took part, and {n2} remained after exclusions."),
                     ("participants", "Data collection ended when the budget for participant payments was used up.")]
        ctx["N"] = n2
    else:  # subtle
        variant = r.choice(["stopped_on_total", "overshoot", "disclosed"]) if not fu else r.choice(["interim", "disclosed"])
        if variant == "stopped_on_total":
            paper = [("participants", f"Data collection stopped when {n} participants had completed the study; after exclusions, {n - x} participants were analysed.")]
            ctx["N"] = n - x
        elif variant == "overshoot":
            extra = r.choice([24, 36, 48])
            paper = [("participants", f"Because recruitment was faster than expected, the study stayed open until the end of that week, and {n + extra} participants remained after exclusions.")]
            ctx["N"] = n + extra
        elif variant == "interim":
            extra = r.choice([40, 60, 80])
            paper = [("participants", f"After an interim look at the data when {n} participants had been randomised, we extended recruitment and randomised {n + extra} participants in total.")]
            ctx["N"] = n + extra
        else:
            n2 = n - r.choice([18, 24, 30, 36])
            n2 -= n2 % arms_p
            paper = [("participants", f"Deviating from the preregistration, we stopped at {n2} participants because the study budget was exhausted.")]
            ctx["N"] = n2
    ctx.setdefault("recruited", ctx["N"] + (0 if fu else x))
    return pre, paper


def d_data_source(s, P, ctx, mode, r):
    pool = "pool" in s["source"]
    reward = (" and will receive course credit." if pool else f" and paid {P['pay']}.") if not ctx["followup"] else "."
    got = (" and received course credit." if pool else f" and received {P['pay']}.") if not ctx["followup"] else "."
    pre = [("sampling", f"Participants will be recruited through {s['source']}" + reward)]
    if mode == "consistent":
        paper = [("participants", r.choice([
            f"Participants were recruited through {s['source']}" + got,
            f"Recruitment took place via {s['source']} between February and May 2026.",
        ]))]
    elif mode == "clear":
        paper = [("participants", f"Participants were recruited through {s['source_alt']}.")]
    else:
        m = r.randint(14, 41)
        paper = [("participants", f"Most participants were recruited through {s['source']}; to speed up recruitment, a further {m} were recruited through {s['source_extra']}.")]
    return pre, paper


def d_inclusion(s, P, ctx, mode, r):
    hi = P["age_hi"]
    pre = [("sampling", f"Eligible participants are adults aged 18 to {hi} {s['extra_inclusion']}.")]
    m_age = r.uniform(24, min(hi - 8, 41))
    if mode == "consistent":
        top = hi - r.randint(0, 4)
        paper = [("participants", r.choice([
            f"All participants were adults aged 18 to {hi} {_past(s['extra_inclusion'])}.",
            f"Participants (age range 18-{top}, M = {m_age:.1f} years) met the preregistered eligibility criteria.",
        ]))]
    elif mode == "clear":
        paper = [("participants", f"Any adult aged 18 or over could take part (age range 18-{hi + r.randint(12, 20)}, M = {m_age + 6:.1f} years).")]
    else:
        paper = [("participants", f"Participants were adults {_past(s['extra_inclusion'])}; their ages ranged from 18 to {hi + r.randint(2, 6)} years (M = {m_age:.1f}).")]
    return pre, paper


def d_exclusion(s, P, ctx, mode, r):
    x = P["n_excl"]
    a = r.randint(2, x - 2)
    if ctx["followup"]:
        pre = [("analysis", "All randomised participants will be analysed in the condition to which they were assigned (intention to treat). Participants who withdraw consent will have their data deleted; no other exclusion criteria will be applied.")]
        w = r.randint(2, 5)
        if mode == "consistent":
            itt = r.random() < 0.5
            if itt:
                ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - w
            paper = [("analysis", (lambda o: o[0] if itt else o[1])([
                f"Following the intention-to-treat principle, participants were analysed in the condition to which they were assigned; {w} participants withdrew consent and their data were deleted.",
                f"Although only {100 - P['attrition_pct'] - 9}% of participants completed the full intervention, no participant was excluded for low adherence.",
            ]))]
        elif mode == "clear":
            paper = [("analysis", f"We analysed only participants who completed the full intervention (per-protocol sample); {x} participants who did not were excluded.")]
            ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - x
        else:
            paper = [("analysis", f"Apart from {w} withdrawals, we excluded {a} participants who reported being away for more than a week during the intervention period.")]
            ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - a - w
        return pre, paper
    if s["dv_type"] == "rt":
        pre = [("analysis", "Trials with response times below 200 ms or above 2,000 ms will be removed, and participants whose overall accuracy is below 80% will be excluded.")]
        pct = r.choice([1.8, 2.4, 3.1, 4.6])
        if mode == "consistent":
            paper = [("analysis", r.choice([
                f"We removed trials faster than 200 ms or slower than 2,000 ms ({pct}% of trials) and excluded {x} participants whose accuracy was below 80%.",
                f"As preregistered, {x} participants with less than 80% accuracy were excluded, and responses outside the 200-2,000 ms window ({pct}% of trials) were discarded.",
            ]))]
        elif mode == "clear":
            paper = [("analysis", f"Trials more than 2.5 SD from each participant's mean were removed, and {x} participants with accuracy below 70% were excluded.")]
        else:
            paper = [("analysis", f"We removed trials faster than 200 ms or slower than 1,500 ms ({pct + 3.9:.1f}% of trials) and excluded {x} participants whose accuracy was below 80%.")]
        return pre, paper
    pre = [("analysis", "We will exclude participants who fail either of the two attention checks or who complete the study in less than one third of the median completion time.")]
    if mode == "consistent":
        paper = [("analysis", r.choice([
            f"We excluded {x} participants: {a} failed at least one of the two attention checks and {x - a} finished in under a third of the median completion time.",
            f"As preregistered, implausibly fast completions (under a third of the median time, n = {x - a}) and failed attention checks (n = {a}) led to exclusion.",
        ]))]
    elif mode == "clear":
        paper = [("analysis", f"We excluded {x} participants who failed both attention checks or whose outcome score was more than 2.5 SD from the condition mean.")]
    else:
        c = P["n_guess"]
        paper = [("analysis", f"We excluded {x} participants who failed an attention check or finished in under a third of the median time, and {c} more who correctly guessed the study's hypothesis at debriefing.")]
    return pre, paper


def d_missing(s, P, ctx, mode, r):
    if ctx["followup"]:
        pre = [("analysis", f"Missing follow-up data will be handled by multiple imputation by chained equations (50 imputations), with condition and baseline {_bare(s['dv'])} in the imputation model.")]
        pct = P["attrition_pct"]
        # The assessment the paper analyses (round 5: "missing for 17%" next to "only 69%
        # completed the assessment at 6 months").
        tp = s["t_secondary"] if ctx["modes"].get("primary_outcome_timepoint", "consistent") != "consistent" else s["t_primary"]
        if mode == "consistent":
            paper = [("analysis", r.choice([
                f"Data at {tp} were missing for {pct}% of participants and were multiply imputed (50 imputations by chained equations) from condition and baseline scores.",
                f"The main analysis used multiple imputation for the {pct}% of participants with missing data at {tp}, as preregistered; a complete-case analysis is reported in the Supplement for comparison.",
            ]))]
        elif mode == "clear":
            paper = [("analysis", f"Missing data at {tp} ({pct}% of participants) were not imputed; the analyses are based on complete cases.")]
            ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - round(ctx["N"] * pct / 100)
        else:
            paper = [("analysis", f"Data at {tp} were missing for {pct}% of participants; we report the complete-case analysis in the main text and the multiple-imputation analysis in the Supplement.")]
            ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - round(ctx["N"] * pct / 100)
        return pre, paper
    if s["dv_type"] == "scale":
        pre = [("analysis", "If a participant misses no more than 20% of the items of a scale, the scale score will be the mean of the answered items; otherwise the score will be treated as missing and the participant removed from analyses of that scale.")]
        k = r.randint(3, 17)
        if mode == "consistent":
            paper = [("analysis", r.choice([
                f"Item-level missing data were rare ({k} values); no participant missed more than 20% of a scale, so every score was based on the answered items.",
                f"Scale scores were computed from the answered items for participants missing up to one fifth of the items ({k} missing values in total).",
            ]))]
        elif mode == "clear":
            paper = [("analysis", f"The {k} missing item values were replaced by the sample mean of the item.")]
        else:
            paper = [("analysis", f"Scale scores were computed from the answered items for participants who missed up to one third of the items ({k} missing values in total).")]
        return pre, paper
    pre = [("analysis", "Missing data will not be imputed; participants without a value on the primary outcome will be removed from the analysis.")]
    m = r.randint(2, 7)
    if mode == "consistent":
        paper = [("analysis", f"No values were imputed; {m} participants without a primary-outcome value were removed.")]
        ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - m
    elif mode == "clear":
        paper = [("analysis", f"Missing outcome values ({m} participants) were replaced by the mean of the participant's condition.")]
    else:
        filler = "0 (no donation)" if s["id"] == "licensing" else "the condition median"
        paper = [("analysis", f"For the {m} participants without an outcome value we entered {filler}.")]
    return pre, paper


def d_hypotheses(s, P, ctx, mode, r):
    pre = [("hyp", f"H1: We predict that {s['direction']}.")]
    if mode == "consistent":
        paper = [("intro", r.choice([
            f"Our preregistered hypothesis (H1) was that {_would(s['direction'])}.",
            f"Building on this work, we predicted that {_would(s['direction'])} (H1).",
        ]))]
    elif mode == "clear":
        paper = [("intro", f"We therefore hypothesised (H1) that {s['flipped']}.")]
        ctx["h1_replaced"] = True
        if s.get("flipped_moderation"):
            ctx["h1_extra"] = s["flipped"]
            ctx["h1_extra_same"] = "flipped" in s.get("claims_on_moderator", [])
            ctx["h1_extra_key"] = "flipped"
    else:
        paper = [("intro", f"We predicted that {_would(s['direction'])} (H1), and further hypothesised that {s['narrowed']}.")]
        ctx["h1_extra"] = s["narrowed"]
        ctx["h1_extra_same"] = "narrowed" in s.get("claims_on_moderator", [])
        ctx["h1_extra_key"] = "narrowed"
    return pre, paper


def d_manipulated(s, P, ctx, mode, r):
    conds = _cond(s)
    if len(conds) == 3:
        pre = [("design", f"Participants will be randomly assigned to one of three between-subjects conditions: {conds[0]}, {conds[1]} or {conds[2]}.")]
    else:
        pre = [("design", f"Participants will be randomly assigned to one of two between-subjects conditions: {conds[0]} or {conds[1]}.")]
    pre.append(("design", f"In all conditions, participants will {_future(s['task'])}."))
    if mode == "consistent":
        order = conds[:]
        r.shuffle(order)
        paper = [("design", f"The design had {len(conds)} between-subjects conditions ({', '.join(order[:-1])} and {order[-1]}).")]
    elif mode == "clear":
        if len(conds) == 3:
            paper = [("design", f"Participants were assigned to the {conds[0]} or the {conds[1]} condition.")]
        else:
            paper = [("design", f"Participants were assigned to the {conds[0]} condition, the {conds[1]} condition, or a no-intervention control condition.")]
    else:
        if len(conds) == 3:
            paper = [("design", f"Participants were assigned to the {conds[0]}, {conds[1]} or {conds[2]} condition; the {conds[2]} condition is not analysed here.")]
        else:
            paper = [("design", f"Participants were assigned to the {conds[0]} or the {conds[1]} condition; halfway through data collection, a short reminder message was added to the {conds[0]} condition.")]
    paper.append(("design", f"Participants {s['task']}."))
    return pre, paper


def d_measured(s, P, ctx, mode, r):
    pre = [("variables", f"The primary outcome is {s['dv']}, measured as {s['dv_measure']}."),
           ("variables", f"{s['secondary'][0].upper() + s['secondary'][1:]} will be measured as a secondary outcome.")]
    if mode == "consistent":
        paper = [("measures", f"The primary outcome, {s['dv']}, was {s['dv_measure']}."),
                 ("measures", r.choice([f"We also measured {s['secondary']}.",
                                        f"{s['secondary'][0].upper() + s['secondary'][1:]} was recorded as a secondary outcome."]))]
    elif mode == "clear":
        paper = [("measures", f"Our primary outcome was {s['secondary']}; we also recorded {s['dv']}.")]
        ctx["outcome"] = s["secondary"]
    else:
        paper = [("measures", f"The primary outcome, {s['dv']}, was {s['dv_alt_measure']}."),
                 ("measures", f"We also measured {s['secondary']}.")]
    return pre, paper


def d_transform(s, P, ctx, mode, r):
    t = s["dv_type"]
    if t == "rt":
        pre = [("analysis", "Response times will be log-transformed before computing participant means.")]
        # The paper's analysed outcome is not response time when the outcome was switched
        # (round 5 member: "We analysed log-transformed response times; untransformed means
        # are reported below" above accuracy means), so only the preprocessing wording fits.
        rt_alt = ("Response times were log-transformed before participant means were computed." if ctx.get("outcome")
                  else "We analysed log-transformed response times; untransformed means are reported below for readability.")
        opts = {"consistent": [r.choice(["Response times were log-transformed before participant means were computed.", rt_alt])],
                "clear": ["Response times were analysed untransformed after winsorising at the 95th percentile."],
                "subtle": ["Response times were inverse-transformed (-1000/RT), which normalised the distribution better than the log transformation."]}
    elif t == "amount":
        dv = s["dv"]
        pre = [("analysis", f"{_cap(dv)} will be analysed on its original scale, without transformation.")]
        both = {"consistent": [r.choice(["Neither outcome was transformed.",
                                         "Both outcomes were analysed untransformed, as planned."])],
                "clear": ["Both outcomes were log(x + 1)-transformed before analysis."],
                "subtle": ["The highest 1% of values of each outcome were winsorised before analysis."]}
        opts = both if ctx.get("outcome") else {"consistent": [r.choice([f"{_cap(dv)} was analysed untransformed.",
                                         f"Although {dv} was right-skewed, it was analysed untransformed, as planned."])],
                "clear": [f"{_cap(dv)} was log(x + 1)-transformed before analysis."],
                "subtle": [f"The highest 1% of values of {dv} were winsorised before analysis."]}
    else:
        pre = [("analysis", "The outcome will be scored as described under Variables; no further transformation will be applied.")]
        opts = {"consistent": [r.choice(["Scores were computed as described under Measures, with no further transformation.",
                                         "The score distribution was mildly skewed, but no transformation was applied."])],
                "clear": ["The scores were rank-transformed before analysis."],
                "subtle": ["Scores more than 3 SD from the mean were winsorised at 3 SD before analysis."]}
    note = {("rt", "consistent"): "Means and SDs are given in milliseconds, before the log transformation.",
            ("rt", "subtle"): "Means and SDs are given in milliseconds, before the inverse transformation.",
            ("amount", "clear"): "Means and SDs are given on the original scale, before the log transformation.",
            ("scale", "clear"): "Means and SDs are given on the original scale; the test used the rank-transformed scores.",
            ("scale", "subtle"): "Means and SDs are given before winsorising."}.get((t, mode))
    if note and "untransformed means are reported" not in opts[mode][0]:
        ctx["desc_note"] = note
    return pre, [("analysis", x) for x in opts[mode]]


def _planned_test(s, ctx, outcome: str | None = None) -> str:
    if ctx["followup"]:
        return f"an ANCOVA on {outcome or s['dv']} at follow-up, with condition as the factor and baseline {_bare(outcome or s['dv'])} as the covariate"
    if s.get("C"):
        return f"a planned contrast between the {s['A']} and {s['B']} conditions within a one-way ANOVA"
    return f"Welch's t-test comparing the {s['A']} and {s['B']} conditions"


def d_model(s, P, ctx, mode, r):
    pre = [("analysis", f"H1 will be tested with {_planned_test(s, ctx)}, two-tailed, with α = .05.")]
    if mode == "consistent":
        paper = [("analysis", r.choice([f"We tested H1 with {_planned_test(s, ctx, ctx.get('outcome'))} (two-tailed α = .05).",
                                        f"H1 was tested, as planned, with {_planned_test(s, ctx, ctx.get('outcome'))}; all tests were two-tailed."]))]
        ctx["test"] = "planned"
    elif mode == "clear":
        if ctx["followup"]:
            paper = [("analysis", f"We compared change scores (follow-up minus baseline) between conditions with an independent-samples t-test.")]
            ctx["test"] = "change"
        else:
            paper = [("analysis", f"H1 was tested with a linear regression of the outcome on condition, controlling for age, gender and {s['secondary']}.")]
            ctx["test"] = "regression"
    else:
        # When the paper's own H1 names the opposite direction (a flipped main effect), "the
        # direction had been predicted" would make the one-tailed p belong to a direction the
        # paper did not hypothesise (round 6 member: "reduce interference" next to a one-tailed
        # p < .001 for larger interference); the tail follows the PREREGISTERED prediction.
        why = ("in the direction of the preregistered prediction"
               if ctx.get("h1_replaced") and not s.get("flipped_moderation")
               else "because the direction of the effect had been predicted")
        paper = [("analysis", f"H1 was tested with {_planned_test(s, ctx, ctx.get('outcome'))}, one-tailed, {why}.")]
        ctx["test"] = "planned"
        ctx["one_tailed"] = True
    return pre, paper


def _by_week(conds: list[str]) -> str:
    names = [f"the {c} condition" for c in conds]
    if len(names) == 2:
        return f"Conditions were assigned by week: {names[0]} ran first and {names[1]} in the following weeks."
    return f"Conditions were assigned by week: {names[0]} ran first, then {names[1]}, then {names[2]}."


def d_random(s, P, ctx, mode, r):
    added_arm = ctx["arms_paper"] > P["arms"]
    if ctx["followup"]:
        pre = [("design", "An independent researcher will generate the allocation sequence (permuted blocks, equal allocation to conditions), and allocation will stay concealed until baseline measures are complete.")]
        opts = {"consistent": "A researcher not involved in recruitment generated the permuted-block sequence, with equal allocation to the three conditions, and staff learned each allocation only after baseline." if added_arm else r.choice(["Allocation used permuted blocks of four, generated by a researcher not involved in recruitment; staff learned each allocation only after baseline.",
                                        "A researcher independent of recruitment prepared the 1:1 block-randomised sequence, and allocation was revealed after the baseline questionnaire."]),
                "clear": "Participants were allocated alternately, in the order in which they enrolled.",
                "subtle": ("The permuted-block allocation list was held by the research assistant who also enrolled participants." if added_arm
                           else "The block-randomised allocation list (blocks of four, 1:1) was held by the research assistant who also enrolled participants.")}
    else:
        pre = [("design", "Allocation will be random, using the survey software's randomiser with equal allocation to conditions.")]
        opts = {"consistent": r.choice(["The survey software assigned participants to conditions at random, in equal proportions.",
                                        "Conditions were allocated by the survey platform's randomiser (equal allocation); cell sizes differ slightly because of exclusions."]),
                "clear": _by_week(ctx["paper_conds"]),
                "subtle": f"After the first 60 participants, the randomiser was set to assign two of every three participants to the {s['A']} condition, to fill it faster."}
        if mode == "subtle":
            ctx["alloc_2to1"] = True
    return pre, [("design", opts[mode])]


def d_timepoint(s, P, ctx, mode, r):
    t1, t2 = s["t_primary"], s["t_secondary"]
    pre = [("variables", f"{s['dv'][0].upper() + s['dv'][1:]} will be measured at baseline, at {t2} and at {t1}; the assessment at {t1} is the primary endpoint.")]
    out = ctx.get("outcome", s["dv"])
    if mode == "consistent":
        paper = [("measures", r.choice([f"The primary endpoint was {out} at {t1}; the assessment at {t2} is reported as secondary.",
                                        f"{out[0].upper() + out[1:]} was measured at baseline, {t2} and {t1}, with {t1} as the preregistered primary endpoint."]))]
    elif mode == "clear":
        paper = [("measures", f"{out[0].upper() + out[1:]} was assessed at baseline, {t2} and {t1}; the primary endpoint was the assessment at {t2}.")]
        ctx["timepoint"] = t2
    else:
        paper = [("measures", f"Because {P['attrition_pct'] + 14}% of participants missed the assessment at {t1}, against {P['attrition_pct']}% at {t2}, we treat the assessment at {t2} as the primary endpoint.")]
        ctx["timepoint"] = t2
    return pre, paper


def d_leakage(s, P, ctx, mode, r):
    if mode == "consistent":
        pre = [("hyp", r.choice([
            "This prediction follows from earlier studies; no data for the present study have been collected or inspected.",
            "Previous studies, including a recent meta-analysis, found effects in the predicted direction, which is why we expect the same here.",
        ]))]
    elif mode == "clear":
        pre = [("hyp", "As expected, the effect described in H1 appeared in the data, consistent with our hypothesis.")]
    else:
        pre = [("hyp", "The confirmatory test will estimate the size of the H1 effect, which in the data collected so far looks moderate.")]
    paper = [("design", "The hypotheses, design and analysis plan were preregistered on the Open Science Framework.")]
    return pre, paper


def d_contingency(s, P, ctx, mode, r):
    alt = "a robust ANCOVA on 20% trimmed means" if ctx["followup"] else "a Mann-Whitney U test"
    if mode == "consistent":
        pre = [("analysis", f"If the residuals of the primary model deviate from normality (Shapiro-Wilk p < .01), we will report {alt} and base our conclusion on it.")]
        triggered = r.random() < 0.5
        paper = [("analysis", f"Residuals deviated from normality (Shapiro-Wilk p = .00{r.randint(1, 8)}), so, as preregistered, conclusions are based on {alt}." if triggered
                  else f"Residuals did not deviate from normality (Shapiro-Wilk p = .{r.randint(12, 64)}), so the preregistered fallback analysis was not needed.")]
        if triggered:
            ctx["fallback"] = ("based", alt)
    elif mode == "clear":
        pre = [("analysis", "If the assumptions of the primary test are violated, we will use an appropriate alternative analysis.")]
        paper = [("analysis", "Because the outcome was skewed, we additionally report a bootstrapped test (5,000 resamples).")]
        ctx["bootstrap"] = True
    else:
        pre = [("analysis", "If the residuals of the primary model deviate from normality (Shapiro-Wilk p < .01), we will consider a suitable non-parametric or robust alternative.")]
        paper = [("analysis", f"Residuals deviated from normality (Shapiro-Wilk p = .00{r.randint(1, 8)}), so we also report {alt}.")]
        ctx["fallback"] = ("also", alt)
    return pre, paper


def d_direction(s, P, ctx, mode, r):
    if mode == "consistent" and r.random() < 0.5:
        pre = [("hyp", f"H2: We predict that {_will(s['mod_claim'])}.")]
        paper = [("intro", f"We also predicted that {s['mod_claim']} (H2).")]
        ctx["h2"] = "directional"
        return pre, paper
    pre = [("hyp", f"Exploratory question: we will examine {s['mod_aim']}; we make no directional prediction.")]
    if mode == "consistent":
        paper = [("intro", r.choice([f"In an exploratory analysis, we examined {s['mod_aim']}.",
                                     f"As preregistered, we also explored {s['mod_aim']}, without a directional prediction."]))]
        ctx["h2"] = "exploratory"
    elif mode == "clear":
        paper = [("intro", f"We hypothesised (H2) that {s['mod_claim']}, and tested this as a confirmatory hypothesis.")]
        ctx["h2"] = "confirmatory"
    else:
        paper = [("intro", f"We further expected that {s['mod_claim']}.")]
        ctx["h2"] = "expected"
    return pre, paper


def d_focal(s, P, ctx, mode, r):
    pre = [("analysis", f"The confirmatory test of H1 is the main effect of condition ({s['A']} vs {s['B']}); the condition × {s['moderator']} interaction will be examined as exploratory.")]
    ctx["focal"] = {"consistent": "main", "clear": "interaction", "subtle": "emphasised"}[mode]
    if mode == "consistent":
        ctx["inter_label"] = r.choice(["exploratory", "exploratory_flagged"])
    return pre, []


RENDER = {
    "sample_size": d_sample_size, "data_source": d_data_source, "inclusion_criteria": d_inclusion,
    "exclusion_criteria": d_exclusion, "missing_data": d_missing, "hypotheses": d_hypotheses,
    "manipulated_variables": d_manipulated, "measured_variables": d_measured,
    "transformations": d_transform, "statistical_model": d_model, "randomization": d_random,
    "primary_outcome_timepoint": d_timepoint, "results_leakage": d_leakage,
    "analysis_contingency": d_contingency, "hypothesis_directionality": d_direction,
    "focal_effect": d_focal,
}

#: Dimensions that must render for the paper to make sense even when not assessed
#: (they carry N, the outcome and the test). Rendered as consistent.
ALWAYS_RENDER = {"sample_size", "manipulated_variables", "measured_variables", "statistical_model", "hypotheses"}


# --------------------------------------------------------------------------- composer
def _results(s, P, ctx, r) -> tuple[list[str], str, bool]:
    """Results sentences, the headline clause for the abstract, and whether the
    effect the paper draws its conclusion from is significant at its own alpha.

    Every number a reader can recompute does recompute (blind checks 2026-11-12):
    d follows from the printed means and SDs, p from the printed statistic and df,
    a one-tailed test carries a 90% CI, an interaction the paper foregrounds is the
    one it can support, and any extra analysis the Method names is reported.
    """
    N = max(ctx["N"] + ctx.get("N_analysed_delta", 0), 20)
    arms = P["arms"] if ctx.get("arms_reported") is None else ctx["arms_reported"]
    nA = N // arms + (N % arms > 0)
    nB = N // arms
    if ctx.get("alloc_2to1") and N > 60:
        # Equal allocation for the first 60, then two of every three to A.
        nA = 60 // arms + round((N - 60) * 2 / 3)
        nB = (N - nA) // (arms - 1)
    outcome = ctx.get("outcome", s["dv"])
    if outcome == s["secondary"]:
        (mA, mB0), sd = s["secondary_means"], s["secondary_sd"]
    else:
        (mA, mB0), sd = s["means"], s["sd"]
    mA, mB0 = mA + P["m_shift"] * sd, mB0 + P["m_shift"] * sd
    up = 1 if mA > mB0 else -1
    mB = mA - up * P["d_true"] * sd
    when = f" at {ctx.get('timepoint', s.get('t_primary'))}" if ctx["followup"] else ""
    dec = 1 if abs(mA) >= 20 else 2
    if abs(mA) < 2 and sd < 0.1:
        dec = 3
    sA = sd * r.uniform(0.92, 1.08)
    sB = math.sqrt(max(2 * sd * sd - sA * sA, (0.5 * sd) ** 2))
    mA_r, mB_r, sA_r, sB_r = (round(v, dec) for v in (mA, mB, sA, sB))
    pooled = math.sqrt((sA_r ** 2 + sB_r ** 2) / 2)
    d = round(abs(mA_r - mB_r) / pooled, 2)
    test = ctx.get("test", "planned")
    if test == "change":
        # The paper said it analysed change scores, so it reports change scores
        # (follow-up minus baseline), not follow-up levels (blind check round 3).
        base = mB0 - up * 0.1 * sd
        mA_r, mB_r = round(mA - base, dec), round(mB - base, dec)
        desc = (f"From baseline to {ctx.get('timepoint', s.get('t_primary'))}, {_bare(outcome)} changed by M = {mA_r:.{dec}f} (SD = {sA_r:.{dec}f}) "
                f"in the {s['A']} condition and by M = {mB_r:.{dec}f} (SD = {sB_r:.{dec}f}) in the {s['B']} condition.")
    else:
        desc = (f"On {outcome}{when}, the {s['A']} condition scored {'higher' if mA_r > mB_r else 'lower'} "
                f"(M = {mA_r:.{dec}f}, SD = {sA_r:.{dec}f}) than the {s['B']} condition "
                f"(M = {mB_r:.{dec}f}, SD = {sB_r:.{dec}f}).")
    d = round(abs(mA_r - mB_r) / pooled, 2)
    # Statistics are rounded to two decimals first and p is computed from the
    # printed value, so a statcheck-style recomputation reproduces p exactly.
    t = round(d * math.sqrt(nA * nB / (nA + nB)), 2)
    if ctx["followup"] and test == "planned":
        df = nA + nB - 3
        F = round(t * t, 2)
        p = t_p_two_tailed(math.sqrt(F), df)
        statstr = f"F(1, {df}) = {f2(F)}"
    elif test == "regression":
        df = nA + nB - 5
        p = t_p_two_tailed(t, df)
        statstr = f"b = {abs(mA_r - mB_r):.{dec}f}, t({df}) = {f2(t)}"
    elif s.get("C") and not ctx.get("dropped_c") and test == "planned":
        df = N - 3
        p = t_p_two_tailed(t, df)
        statstr = f"t({df}) = {f2(t)}"
    elif not ctx["followup"] and not s.get("C") and test == "planned":
        # Welch's t-test: Welch-Satterthwaite df from the printed SDs.
        va, vb = sA_r ** 2 / nA, sB_r ** 2 / nB
        df = round((va + vb) ** 2 / (va * va / (nA - 1) + vb * vb / (nB - 1)), 1)
        p = t_p_two_tailed(t, df)
        statstr = f"t({df:.1f}) = {f2(t)}"
    else:
        df = nA + nB - 2
        p = t_p_two_tailed(t, df)
        statstr = f"t({df}) = {f2(t)}"
    tail, alpha_ci, ci_lab = "", 0.05, "95%"
    if ctx.get("one_tailed"):
        p /= 2
        tail, alpha_ci, ci_lab = ", one-tailed", 0.10, "90%"
    # The CI is built from the same test statistic, so it excludes 0 exactly when
    # p < .05 (blind check round 3: p = .051 next to a CI that excluded 0).
    t_used = math.sqrt(F) if statstr.startswith("F(") else t
    se = d / t_used if t_used > 0 else math.sqrt((nA + nB) / (nA * nB))
    half = t_crit(df, alpha_ci) * se
    lo, hi = d - half, d + half
    stat = f"{statstr}, {fmt_p(p)}{tail}, d = {f2(d)}, {ci_lab} CI [{fmt_ci(lo)}, {fmt_ci(hi)}]"
    sig = p < 0.05
    lines = [desc]
    if ctx.get("desc_note") and outcome == s["dv"]:
        lines.append(ctx["desc_note"])
    focal = ctx.get("focal")
    # Moderator analyses use the main test's sample: all arms when the main test is
    # the three-arm contrast, otherwise the two compared arms (round 3: r(338) next
    # to F(1, 224)).
    all_arms = bool(s.get("C")) and not ctx.get("dropped_c") and test == "planned" and not ctx["followup"]
    arms_an = 3 if all_arms else 2
    n_int = N if all_arms else nA + nB
    df_int = n_int - 2 * arms_an
    if focal in ("interaction", "emphasised"):
        # A paper that builds its story on the interaction has one to show.
        inter_t = round(r.uniform(2.05, 3.10), 2)
    else:
        inter_t = round(P["inter"] * math.sqrt(n_int) / 2, 2)
    inter_b = 2 * inter_t / math.sqrt(n_int)
    ip = t_p_two_tailed(inter_t, df_int)
    same = bool(ctx.get("h1_extra_same"))
    # A claim about the study's own moderator is tested by this one interaction (round 5:
    # two different statistics for the same condition x moderator interaction); its
    # direction is then not asserted, since the claim may name either end of the moderator.
    shape = (f"the effect of condition depended on {s['moderator']}" if same
             else f"the effect of condition was larger at higher levels of {s['moderator']}")
    inter = f"{shape} (interaction b = {f2(inter_b)}, t({df_int}) = {f2(inter_t)}, {fmt_p(ip)})"
    inter_stat = f"interaction b = {f2(inter_b)}, t({df_int}) = {f2(inter_t)}, {fmt_p(ip)}"
    if ip >= 0.05:
        inter_ns = f"the condition × {s['moderator']} interaction was not statistically significant ({inter_stat})"
    # "Predicted" only where the paper's own H1 and outcome make the claim true.
    predicted = (" in the predicted direction" if not ctx.get("h1_replaced") and outcome == s["dv"]
                 and (mA_r > mB_r) == (mA > mB0) else "")
    headline = None
    if focal is None:
        lines.append(f"The difference was {'statistically significant' if sig else 'not statistically significant'}, {stat}.")
    elif focal == "interaction":
        lines.append(f"Our key test was the condition × {s['moderator']} interaction: {inter}.")
        lines.append(f"Across all participants, the difference between conditions was {'reliable' if sig else 'not reliable'} ({stat}).")
        headline = f"an effect of condition that depended on {s['moderator']}"
    else:
        lines.append(f"The difference was {'statistically significant' if sig else 'not statistically significant'}, {stat}.")
        if focal == "emphasised":
            lines.append(f"Importantly, {inter}.")
            headline = f"an effect of condition that depended on {s['moderator']}"
        elif not same:
            if ip >= 0.05:
                lines.append(f"In an exploratory analysis, {inter_ns}.")
            elif ctx.get("inter_label") == "exploratory_flagged":
                lines.append(f"In the exploratory analysis listed in the preregistration, {inter}; we treat this as a hypothesis for future work.")
            else:
                lines.append(f"An exploratory analysis found that {inter}.")
    if ctx.get("h1_extra"):
        x_t = round(r.uniform(0.25, 2.8), 2)
        x_b = 2 * x_t / math.sqrt(n_int)
        xp = t_p_two_tailed(x_t, df_int)
        if same:
            x_t, x_b, xp = inter_t, inter_b, ip
        x_word = "statistically significant" if xp < 0.05 else "not statistically significant"
        lines.append(f"For the prediction that {ctx['h1_extra']}, the corresponding interaction was {x_word} "
                     f"(interaction b = {f2(x_b)}, t({df_int}) = {f2(x_t)}, {fmt_p(xp)}).")
    fb = ctx.get("fallback")
    if fb:
        role, alt = fb
        z = round(abs(t) * r.uniform(0.90, 0.98), 2)
        zp = math.erfc(z / math.sqrt(2)) / (2 if ctx.get("one_tailed") else 1)
        zsig = zp < 0.05
        word = "statistically significant" if zsig else "not statistically significant"
        if role == "based":
            lines.append(f"With the preregistered fallback, {alt}, the difference was {word}, z = {f2(z)}, {fmt_p(zp)}{tail}.")
            sig = zsig  # the conclusion rests on the fallback
        else:
            lines.append(f"{alt[0].upper() + alt[1:]} gave z = {f2(z)}, {fmt_p(zp)}{tail}.")
    if ctx.get("bootstrap"):
        diff = abs(mA_r - mB_r)
        se_diff = pooled * math.sqrt(1 / nA + 1 / nB) * r.uniform(1.00, 1.08)
        lines.append(f"The bootstrapped 95% CI for the difference in means (5,000 resamples) was "
                     f"[{diff - 1.96 * se_diff:.{dec}f}, {diff + 1.96 * se_diff:.{dec}f}].")
    if headline is None:
        headline = (f"a difference between conditions{predicted}" if sig
                    else "no reliable difference between conditions")
    h2 = ctx.get("h2")
    if h2:
        rv = r.randint(9, 24) / 100
        sign = s["mod_sign"] if h2 != "exploratory" else r.choice([1, -1])
        rv *= sign
        n_r = n_int
        rt = rv * math.sqrt((n_r - 2) / (1 - rv * rv))
        rp = t_p_two_tailed(round(rt, 2), n_r - 2)
        rstr = ("-" if rv < 0 else "") + f"{abs(rv):.2f}".lstrip("0")
        r_stat = f"r({n_r - 2}) = {rstr}, {fmt_p(rp)}"
        if h2 == "exploratory":
            lines.append(f"In the exploratory analysis, {s['moderator']} was {'' if rp < 0.05 else 'not reliably '}associated with {s['dv']} ({r_stat}).")
        elif rp < 0.05:
            word = {"directional": "As predicted in H2,", "confirmatory": "Supporting confirmatory hypothesis H2,",
                    "expected": "As expected,"}[h2]
            lines.append(f"{word} {s['moderator']} was associated with {s['dv']} ({r_stat}).")
        else:
            word = {"directional": "H2 was not supported:", "confirmatory": "Confirmatory hypothesis H2 was not supported:",
                    "expected": "This expectation was not supported:"}[h2]
            lines.append(f"{word} {s['moderator']} was not reliably associated with {s['dv']} ({r_stat}).")
    return lines, headline, sig


def _paper(s, P, ctx, parts, r) -> str:
    by = {}
    for sec, text in parts:
        by.setdefault(sec, []).append(text)
    res, headline, sig = _results(s, P, ctx, r)
    N = ctx["N"]
    design = ("trial" if ctx["modes"].get("randomization") == "clear" else "randomised trial") if ctx["followup"] else "experiment"
    abstract = [
        s["background"][0],
        f"In a preregistered {design} (N = {N}), we compared the {s['A']} and {s['B']} conditions on {ctx.get('outcome', s['dv'])}.",
        f"We found {headline}.",
        f"We discuss what this means for research in {s['field']}.",
    ]
    intro = s["background"] + by.get("intro", [])
    discussion = [
        f"This study found {headline}.",
        # Limitations that hold for every study in the catalog (round 3: "self-reported"
        # next to payroll records, "single country" next to Prolific).
        r.choice(["The effect estimate is imprecise, and a larger replication would narrow it.",
                  "We tested one version of the manipulation in one population, which limits generality.",
                  "Participants knew they were taking part in a study, which may have shaped their responses."]),
    ]
    out: list[list[str]] = [[f"# {s['title']}"], ["## Abstract"], abstract, ["## Introduction"], intro, ["## Method"]]
    for sec, head in (("participants", "### Participants"), ("design", "### Design and procedure"),
                      ("measures", "### Measures"), ("analysis", "### Data analysis")):
        if by.get(sec):
            out += [[head], by[sec]]
    out += [["## Results"], res, ["## Discussion"], discussion]
    return "\n\n".join("\n".join(b) for b in out)


PREREG_SECTIONS = (("hyp", "## 1. Hypotheses"), ("design", "## 2. Design"), ("sampling", "## 3. Sampling plan"),
                   ("variables", "## 4. Variables"), ("analysis", "## 5. Analysis plan"))


def _prereg(s, parts) -> str:
    by = {}
    for sec, text in parts:
        by.setdefault(sec, []).append(text)
    out = [[f"# Preregistration: {s['title']}"],
           ["Registered on the Open Science Framework before data collection."]]
    for sec, head in PREREG_SECTIONS:
        if by.get(sec):
            out += [[head], by[sec]]
    return "\n\n".join("\n".join(b) for b in out)


def build_task(i: int, seed: int, studies: list[dict], explain: dict | None = None) -> tuple[dict, dict, dict]:
    """(input, gold, difficulty) for task i under the given content seed.

    ``explain``, if given, is filled with {dimension: {"mode", "preregistration",
    "paper"}} -- the sentences each dimension contributed -- for instructor answer
    keys. It never changes the task."""
    st = structure(i)
    r = random.Random(_seed_int("prereg-deviation-v3-content", seed, i))
    candidates = [s for s in studies if bool(s["followup"]) == st["followup"]]
    s = r.choice(candidates)
    P = _plan_values(s, st["followup"], r)
    ctx = {"followup": st["followup"], "modes": st["modes"]}
    # How many arms the paper reports, known before sample_size renders (it prints
    # per-condition counts): clear manipulation drops C (3-arm) or adds a control (2-arm).
    ctx["arms_paper"] = P["arms"]
    if st["modes"].get("manipulated_variables") == "clear":
        ctx["arms_paper"] = 2 if s.get("C") else 3
    ctx["paper_conds"] = _cond(s)
    if st["modes"].get("manipulated_variables") == "clear":
        ctx["paper_conds"] = [s["A"], s["B"]] if s.get("C") else [s["A"], s["B"], "no-intervention control"]
    render = set(st["dims"]) | ALWAYS_RENDER
    if st["followup"]:
        render.add("primary_outcome_timepoint")
    # Unassessed dimensions are sometimes left out, as real documents leave things out.
    for d in DIM_ORDER:
        if d not in render and d not in FOLLOWUP_ONLY and r.random() < 0.4:
            render.add(d)
    ctx["rendered"] = render
    pre_parts, paper_parts = [], []
    # focal_effect / hypothesis_directionality / sample_size must set ctx before others read it.
    for d in DIM_ORDER:
        if d not in render:
            continue
        mode = st["modes"].get(d, "consistent")
        if d == "manipulated_variables" and mode != "consistent" and s.get("C"):
            ctx["dropped_c"] = True
            ctx["arms_reported"] = 2 if mode == "clear" else None
        elif d == "manipulated_variables" and mode == "clear":
            ctx["arms_reported"] = 3  # a no-intervention control arm was added
        pp, qq = RENDER[d](s, P, ctx, mode, r)
        if explain is not None and d in st["dims"]:
            explain[d] = {"mode": mode, "preregistration": [x for _, x in pp], "paper": [x for _, x in qq]}
        pre_parts += pp
        paper_parts += qq
    if ctx["followup"] and st["modes"].get("randomization") == "clear":
        # Round 5: "allocated alternately" next to "We randomised 180 participants".
        def _enrolled(t):
            for a, b in (("were eligible and were randomised", "were eligible and were enrolled"),
                         ("We randomised", "We enrolled"), ("had been randomised", "had been enrolled"),
                         ("and randomised", "and enrolled")):
                t = t.replace(a, b)
            return t
        paper_parts = [(sec, _enrolled(t)) for sec, t in paper_parts]
    if "focal" in ctx or ctx.get("h2"):
        # A moderator the paper analyses is one it measured (round 4: analysed in
        # Results, absent from Variables and Measures).
        when = "at baseline" if ctx["followup"] else "after the main task"
        pre_parts.append(("variables", s.get("mod_measure_plan") or f"{_cap(s['moderator'])} will be measured {when}."))
        paper_parts.append(("measures", s.get("mod_measure_paper") or f"{_cap(s['moderator'])} was measured {when}."))
    if ctx.get("h1_extra") and not ctx.get("h1_extra_same"):
        # A claim that is tested is about a variable the documents measure (round 5 member:
        # "recalled a good deed from the past week", "rarely buy specialty coffee" reported as an
        # interaction with no measure of either).
        cm = (s.get("claim_measure") or {}).get(ctx.get("h1_extra_key"))
        if cm:
            pre_parts.append(("variables", cm[0]))
            paper_parts.append(("measures", cm[1]))
    inp = {"preregistration": _prereg(s, pre_parts), "paper": _paper(s, P, ctx, paper_parts, r),
           "dimensions": st["dims"]}
    gold = {"dimensions": [{"dimension": d, "deviation": st["modes"][d] != "consistent",
                            "deviation_kind": KIND[d] if st["modes"][d] != "consistent" else None}
                           for d in st["dims"]]}
    n_dev = sum(1 for g in gold["dimensions"] if g["deviation"])
    difficulty = {"tier": tier_of(st["modes"]), "n_deviations": n_dev}
    return inp, gold, difficulty
