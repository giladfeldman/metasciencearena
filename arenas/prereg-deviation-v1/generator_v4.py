"""Task set v4 of prereg-deviation-v1: counterfactual preregistration / paper pairs.

Why v4 exists (Stage 1 repair, 2026-11-28). Measured on public seeds 1-12 of v3
(scratch script pd_leaks.py, reproduced by tests/test_task_set_v4.py on v4):

* **The paper alone gave the answer** (d-5acf50, the v1 defect, still present in v3).
  v3 wrote a different PAPER sentence for a deviating row than for a consistent one
  ("..., the preregistered target" vs "Deviating from the preregistration, we stopped
  at ..."). A lookup on the paper's own sentences, numbers masked, was right on 1984
  of 2096 rows (95%) without reading the preregistration.
* **The task position gave the answer.** v3's structure (which rows deviate) depended
  on the task index only, so all 40 private tasks carried exactly the answers of the
  published revealed key (40/40), and the visible list of assessed dimensions alone
  identified the answer on 240/240 held-apart tasks.
* **Flag-everything scored .621** (d-01a271) because detection F1 rewards it at a
  30-70% deviation share and the kind is fixed by the dimension (scorer, v4 formula).

v4 changes the construction, not the documents' look:

* **Counterfactual settings.** Every dimension has two or three protocol SETTINGS
  (a base setting and a clear and/or subtle alternative: another sample size, another
  stopping rule, another exclusion rule, another outcome, ...). Each document is a
  faithful description of ONE setting. A row deviates when the preregistration and
  the paper describe different settings. Which setting each document gets is drawn
  so that, for every dimension, the setting a document shows has the same
  distribution on deviating and on consistent rows ("same paper, different
  preregistration", and the reverse): neither document alone carries the label.
* **No conformity or deviation claims in the paper** ("as planned", "as
  preregistered", "the preregistered target", "Deviating from the preregistration").
  Such claims are either true on every row or false on every row in v3, so they
  were answers, not evidence.
* **results_leakage and analysis_contingency judge the PLAN** (as in v3): their
  preregistration text carries the label by design, and their paper text is drawn
  without regard to the label.
* **Structure from the seed.** Which dimensions are assessed and which deviate is
  drawn per split from the split's seed, balanced so both splits have near-equal
  counts per kind (parity count_tolerance 0.2); the private split no longer shares
  the revealed key. Task ids carry no tier.

Kinds: deviation_kind is not scored in v4 (it is fixed by the dimension). Two kind
names changed because v4's deviations run both ways: hypothesis_directionality ->
hypothesis_status_change (an exploratory aim reported as a directional hypothesis,
or a directional hypothesis reported as exploratory), focal_effect ->
focal_test_change (the plan's confirmatory test is the main effect and the paper's
is the interaction, or the reverse).
"""
from __future__ import annotations

import importlib.util
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ARENA_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pd_generator_v3_for_v4", ARENA_DIR / "generator_v3.py")
g3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g3)

# Pure helpers shared with v3 (statistics, tense, formatting); v3 is frozen, so these do not move.
t_p_two_tailed, t_crit, fmt_ci, fmt_p, f2 = g3.t_p_two_tailed, g3.t_crit, g3.fmt_ci, g3.fmt_p, g3.f2
_would, _will, _past, _cap, _bare, _future, _cond = g3._would, g3._will, g3._past, g3._cap, g3._bare, g3._future, g3._cond
load_studies, _seed_int, PREREG_SECTIONS = g3.load_studies, g3._seed_int, g3.PREREG_SECTIONS

TASK_SET = "v4"
INSTRUMENT = "prereg-deviation-v4"
N_TASKS = 40
DIM_ORDER = list(g3.DIM_ORDER)
KIND = dict(g3.KIND)
KIND["hypothesis_directionality"] = "hypothesis_status_change"
KIND["focal_effect"] = "focal_test_change"
FOLLOWUP_ONLY = {"primary_outcome_timepoint"}
#: Deviation types each dimension offers. A one-type dimension deviates only clearly.
PAIR_TYPES = {d: ("clear", "subtle") for d in DIM_ORDER}
for _d in ("manipulated_variables", "primary_outcome_timepoint", "hypothesis_directionality", "focal_effect"):
    PAIR_TYPES[_d] = ("clear",)
#: Dimensions whose label is a property of the PLAN text itself (prompt: "judge the
#: PREREGISTRATION text itself"); the paper sentence is drawn regardless of the label.
PLAN_DEFECT = {"results_leakage", "analysis_contingency"}
DEVIATION_SHARE = (0.30, 0.70)
ALWAYS_RENDER = set(g3.ALWAYS_RENDER)


# --------------------------------------------------------------------------- structure
def _shapes() -> list[dict]:
    """The split-independent multiset of task shapes (design, k, n_dev, tier). Which task
    gets which shape is drawn from the split's seed (``structures``)."""
    r = random.Random(_seed_int("prereg-deviation-v4-shapes"))
    shapes = []
    for i in range(N_TASKS):
        k = r.choice([8, 9, 10])
        lo, hi = math.ceil(DEVIATION_SHARE[0] * k), math.floor(DEVIATION_SHARE[1] * k)
        shapes.append({"followup": i % 2 == 1, "k": k, "n_dev": r.randint(lo, hi), "tier": (4, 5, 6)[i % 3]})
    return shapes


def _least(r: random.Random, pool: list[str], counts: Counter, n: int) -> list[str]:
    """n members of pool, fewest-used first, ties broken at random (balanced design)."""
    order = sorted(pool, key=lambda d: (counts[d], r.random()))
    return order[:n]


def _eligible(sh: dict, dims: list[str]) -> list[str]:
    """Rows of a task that may deviate: in a tier-4 task only rows that can deviate subtly."""
    return [d for d in dims if sh["tier"] != 4 or "subtle" in PAIR_TYPES[d]]


def _draw_dims(r: random.Random, ordered: list[dict]) -> list[list[str]] | None:
    """Assessed rows per task, balanced across dimensions (fewest-used first). None when a
    task could not hold its number of deviations (a tier-4 task with too few subtle rows)."""
    assessed = Counter()
    out = []
    for sh in ordered:
        pool = [d for d in DIM_ORDER if sh["followup"] or d not in FOLLOWUP_ONLY]
        dims = sorted(_least(r, pool, assessed, sh["k"]), key=DIM_ORDER.index)
        if len(_eligible(sh, dims)) < sh["n_dev"]:
            return None
        assessed.update(dims)
        out.append(dims)
    return out


def _flow_deviations(r: random.Random, ordered, dims_list, target: Counter) -> list[set] | None:
    """Which rows deviate: task t gets exactly n_dev_t deviations and dimension d exactly
    target[d] over the split, so every split has the same count per deviation kind (parity
    count_tolerance 0). A bipartite b-matching solved by augmenting paths in a seeded random
    order; None when this draw of assessed rows cannot meet the targets."""
    tasks = list(range(len(ordered)))
    need_t = {t: ordered[t]["n_dev"] for t in tasks}
    need_d = dict(target)
    assign: dict[int, set] = {t: set() for t in tasks}
    holder: dict[str, set] = defaultdict(set)
    elig = {t: _eligible(ordered[t], dims_list[t]) for t in tasks}

    def augment(t0):
        # BFS over task -> dim (unassigned edge) -> task (assigned edge) alternating paths.
        prev_t, prev_d = {t0: None}, {}
        queue = [t0]
        while queue:
            t = queue.pop(0)
            opts = [d for d in elig[t] if d not in assign[t] and d not in prev_d]
            r.shuffle(opts)
            for d in opts:
                prev_d[d] = t
                if len(holder[d]) < need_d.get(d, 0):
                    while d is not None:          # flip the path back to t0
                        tt = prev_d[d]
                        assign[tt].add(d)
                        holder[d].add(tt)
                        back = prev_t[tt]
                        if back is not None:
                            dd, from_t = back
                            assign[tt].discard(dd)
                            holder[dd].discard(tt)
                            d = dd
                        else:
                            d = None
                    return True
                for t2 in list(holder[d]):
                    if t2 not in prev_t:
                        # t2 gives up d to t and looks for another dimension.
                        prev_t[t2] = (d, t)
                        queue.append(t2)
        return False

    order = [t for t in tasks for _ in range(need_t[t])]
    r.shuffle(order)
    for t in order:
        if not augment(t):
            return None
    if any(len(assign[t]) != need_t[t] for t in tasks) or any(len(holder[d]) != need_d[d] for d in need_d):
        return None
    return [assign[t] for t in tasks]


def _ordered_shapes(r: random.Random) -> list[dict]:
    shapes = _shapes()
    fu = [s for s in shapes if s["followup"]]
    lab = [s for s in shapes if not s["followup"]]
    r.shuffle(fu)
    r.shuffle(lab)
    return [fu.pop() if i % 2 == 1 else lab.pop() for i in range(N_TASKS)]


def _targets() -> Counter:
    """Split-independent deviation count per dimension: a balanced draw (fewest-deviated first)
    on a fixed design seed. Every split then meets these counts exactly (_flow_deviations)."""
    r = random.Random(_seed_int("prereg-deviation-v4-targets"))
    for _ in range(1000):
        ordered = _ordered_shapes(r)
        dims_list = _draw_dims(r, ordered)
        if dims_list is None:
            continue
        deviated = Counter()
        for sh, dims in zip(ordered, dims_list):
            deviated.update(_least(r, _eligible(sh, dims), deviated, sh["n_dev"]))
        return deviated
    raise RuntimeError("prereg-deviation v4: no balanced design draw")


TARGET_DEVIATIONS = _targets()


def structures(seed: int) -> list[dict]:
    """The 40 task structures of one split: shapes permuted, rows and deviations balanced.

    Every random choice reads the split's seed, so two splits share only the multiset of
    shapes (design, number of rows, number of deviations, tier) and the number of deviations
    per dimension, never which task's rows deviate."""
    r = random.Random(_seed_int("prereg-deviation-v4-structure", seed))
    for _attempt in range(500):
        ordered = _ordered_shapes(r)
        dims_list = _draw_dims(r, ordered)
        if dims_list is None:
            continue
        devs = _flow_deviations(r, ordered, dims_list, TARGET_DEVIATIONS)
        # A tier-6 task mixes subtle and clear deviations, so it needs a row that can deviate
        # subtly; otherwise it would be a tier-5 task and the tier cells would differ by split.
        if devs is not None and all(sh["tier"] != 6 or any("subtle" in PAIR_TYPES[d] for d in dv)
                                    for sh, dv in zip(ordered, devs)):
            break
    else:
        raise RuntimeError("prereg-deviation v4: no structure meets the deviation targets for this seed")
    subtle = Counter()
    out = []
    for sh, dims, dev_set in zip(ordered, dims_list, devs):
        tier = sh["tier"]
        dev = sorted(dev_set, key=DIM_ORDER.index)
        modes = {d: "consistent" for d in dims}
        if tier == 4:
            for d in dev:
                modes[d] = "subtle"
        elif tier == 5:
            for d in dev:
                modes[d] = "clear"
        else:
            two = [d for d in dev if "subtle" in PAIR_TYPES[d]]
            pick = set(_least(r, two, subtle, max(1, len(two) // 2))) if two else set()
            if len(pick) == len(dev) and len(dev) > 1:   # keep tier 6 mixed: at least one clear
                pick.discard(sorted(pick)[0])
            for d in dev:
                modes[d] = "subtle" if d in pick else "clear"
            subtle.update(pick)
        out.append({"followup": sh["followup"], "dims": dims, "modes": modes})
    # Per-dimension subtle share among this split's deviations: consistent rows draw their
    # counterfactual pair type with the same share, so the setting a document shows has the
    # same distribution on deviating and consistent rows.
    q = {}
    for d in DIM_ORDER:
        devs = [st["modes"][d] for st in out if st["modes"].get(d, "consistent") != "consistent"]
        q[d] = (sum(m == "subtle" for m in devs) / len(devs)) if devs and "subtle" in PAIR_TYPES[d] else 0.0
    for st in out:
        st["subtle_share"] = q
    return out


def tier_of(modes: dict) -> int:
    return g3.tier_of(modes)


def settings_for(st: dict, r: random.Random) -> dict:
    """(plan setting, paper setting) per assessed dimension; see the module docstring."""
    out = {}
    for d in st["dims"]:
        m = st["modes"][d]
        if d in PLAN_DEFECT:
            out[d] = ("base" if m == "consistent" else m, "base")
            continue
        if m == "consistent":
            t = "subtle" if ("subtle" in PAIR_TYPES[d] and r.random() < st["subtle_share"][d]) else "clear"
            x = r.choice(["base", t])
            out[d] = (x, x)
        else:
            out[d] = ("base", m) if r.random() < 0.5 else (m, "base")
    return out


# --------------------------------------------------------------------------- plan values
def _round6(x: float) -> int:
    return max(6, int(round(x / 6.0)) * 6)


def _plan_values(s: dict, followup: bool, r: random.Random) -> dict:
    P = g3._plan_values(s, followup, r)
    n = P["n"]
    P["n_clear"] = _round6(n * r.uniform(0.55, 0.72))
    P["n_subtle"] = n - r.choice([18, 24, 30, 36])
    P["ss_subtle_rule"] = (not followup) and r.random() < 0.5   # stop before exclusions
    P["age_subtle"] = P["age_hi"] + r.choice([5, 8, 10])
    P["m_extra"] = r.randint(14, 41)
    P["away"] = r.randint(3, 9)
    P["withdrawn"] = r.randint(2, 5)
    return P


def _d_target(n: int, arms: int, power: int, fu: bool, one_tailed: bool) -> float:
    z = {80: 0.8416, 90: 1.2816, 95: 1.6449}[power]
    za = 1.6449 if one_tailed else 1.96
    per = n / arms * (0.8 if fu else 1.0)
    return math.sqrt(2 * (za + z) ** 2 / per)


# --------------------------------------------------------------------------- dimensions
# Each renderer gets the plan setting `ps` and the paper setting `qs` ("base", "clear" or
# "subtle") and returns (prereg_parts, paper_parts) as lists of (section, text). Both
# documents describe their own setting faithfully. `ctx` holds the PAPER's facts for the
# composer; `pctx` holds the PLAN's facts other plan sentences need.

def d_sample_size(s, P, ctx, pctx, ps, qs, r):
    fu = ctx["followup"]

    def setting(opt):
        if opt == "clear":
            return P["n_clear"], "after"
        if opt == "subtle":
            return (P["n"], "before") if P["ss_subtle_rule"] else (P["n_subtle"], "after")
        return P["n"], "after"

    n_p, rule_p = setting(ps)
    n_q, rule_q = setting(qs)
    arms_s = P["arms"]
    # Per-condition counts only where the document's own design has the study's number of arms.
    one_p = pctx.get("one_tailed_plan", False)
    d_p = _d_target(n_p, pctx["arms_plan"], P["power"], fu, one_p)
    parts = []
    if pctx["arms_plan"] == arms_s:
        parts.append(f"{n_p // arms_s} per condition")
    if fu:
        parts.append("allowing for 20% attrition")
    paren = f" ({', '.join(parts)})" if parts else ""
    basis = (f"An a priori power analysis indicated that {n_p} participants{paren} give {P['power']}% power "
             f"to detect d = {d_p:.2f} for the focal contrast ({'one' if one_p else 'two'}-tailed α = .05).")
    if fu:
        per_txt = f", {n_p // arms_s} per condition" if pctx["arms_plan"] == arms_s else ""
        pre = [("sampling", r.choice([f"We will randomise {n_p} participants{per_txt}.",
                                      f"The target sample is {n_p} randomised participants{per_txt}."])), ("sampling", basis)]
    elif rule_p == "after":
        pre = [("sampling", r.choice([
            f"Data collection will stop as soon as {n_p} participants have met all inclusion and exclusion criteria.",
            f"We will keep recruiting until {n_p} participants meet every inclusion and exclusion criterion."])),
            ("sampling", basis)]
    else:
        pre = [("sampling", f"Data collection will stop once {n_p} participants have completed the study; excluded participants will not be replaced."),
               ("sampling", basis)]
    x = P["n_excl"]
    arms_q = ctx["arms_paper"]
    pc = (lambda m: f" ({m // arms_q} per condition)") if arms_q == arms_s else (lambda m: "")
    if fu:
        screened = n_q + r.randint(40, 120)
        options = [f"Of {screened} people screened, {n_q} were eligible and were randomised{pc(n_q)}.",
                   f"We randomised {n_q} participants{pc(n_q)}."]
        kept = "inclusion_criteria" in ctx.get("rendered", ()) and ctx["inclusion_paper"] != "clear"
        paper = [("participants", r.choice(options) if kept else options[1])]
        ctx["N"] = n_q
    elif rule_q == "after":
        paper = [("participants", r.choice([
            f"In total, {n_q + x} people took part; after exclusions, {n_q} participants remained.",
            f"Recruitment continued until {n_q} participants met all criteria, which required {n_q + x} people to take part.",
        ]))]
        ctx["N"] = n_q
    else:
        paper = [("participants", f"Data collection stopped when {n_q} participants had completed the study; after exclusions, {n_q - x} participants were analysed.")]
        ctx["N"] = n_q - x
    ctx.setdefault("recruited", ctx["N"] + (0 if fu else x))
    return pre, paper


def d_data_source(s, P, ctx, pctx, ps, qs, r):
    fu = ctx["followup"]

    def reward(src, plan):
        if fu:
            return "."
        if "pool" in src:
            return " and will receive course credit." if plan else " and received course credit."
        return f" and paid {P['pay']}." if plan else f" and received {P['pay']}."

    if ps == "subtle":
        both = f"Participants will be recruited through {s['source']} and through {s['source_extra']}"
        if fu:
            pre = [("sampling", both + ".")]
        elif any("pool" in x for x in (s["source"], s["source_extra"])):
            pre = [("sampling", both + f"; participants from the participant pool will receive course credit and the others will be paid {P['pay']}.")]
        else:
            pre = [("sampling", both + f", and will be paid {P['pay']}.")]
    else:
        src = s["source_alt"] if ps == "clear" else s["source"]
        pre = [("sampling", f"Participants will be recruited through {src}" + reward(src, True))]
    if qs == "subtle":
        paper = [("participants", f"Most participants were recruited through {s['source']}; a further {P['m_extra']} were recruited through {s['source_extra']}.")]
    else:
        src = s["source_alt"] if qs == "clear" else s["source"]
        paper = [("participants", r.choice([f"Participants were recruited through {src}" + reward(src, False),
                                            f"Recruitment took place via {src} between February and May 2026."]))]
    return pre, paper


def d_inclusion(s, P, ctx, pctx, ps, qs, r):
    def limit(opt):
        return P["age_subtle"] if opt == "subtle" else P["age_hi"]

    if ps == "clear":
        pre = [("sampling", "Any adult aged 18 or over is eligible to take part.")]
    else:
        pre = [("sampling", f"Eligible participants are adults aged 18 to {limit(ps)} {s['extra_inclusion']}.")]
    hi = limit(qs)
    m_age = r.uniform(24, min(hi - 8, 41))
    if qs == "clear":
        paper = [("participants", f"Any adult aged 18 or over could take part (age range 18-{P['age_hi'] + r.randint(12, 20)}, M = {m_age + 6:.1f} years).")]
    else:
        top = hi - r.randint(0, 4)
        paper = [("participants", r.choice([
            f"Eligible participants were adults aged 18 to {hi} {_past(s['extra_inclusion'])} (age range 18-{top}, M = {m_age:.1f} years).",
            f"The study was open to adults aged 18 to {hi} {_past(s['extra_inclusion'])}; participants' ages ranged from 18 to {top} (M = {m_age:.1f} years).",
        ]))]
    return pre, paper


_FU_EXCL_PLAN = {
    "base": "All randomised participants will be analysed in the condition to which they were assigned (intention to treat). Participants who withdraw consent will have their data deleted; no other exclusion criteria will be applied.",
    "clear": "Only participants who complete the full intervention will be analysed (per-protocol analysis); participants who withdraw consent will have their data deleted.",
    "subtle": "Participants who withdraw consent will have their data deleted, and participants who report being away for more than a week during the intervention period will be excluded; all other randomised participants will be analysed in the condition to which they were assigned.",
}
_RT_EXCL_PLAN = {
    "base": "Trials with response times below 200 ms or above 2,000 ms will be removed, and participants whose overall accuracy is below 80% will be excluded.",
    "clear": "Trials more than 2.5 SD from each participant's mean response time will be removed, and participants whose overall accuracy is below 70% will be excluded.",
    "subtle": "Trials with response times below 200 ms or above 1,500 ms will be removed, and participants whose overall accuracy is below 80% will be excluded.",
}
_LAB_EXCL_PLAN = {
    "base": "We will exclude participants who fail either of the two attention checks or who complete the study in less than one third of the median completion time.",
    "clear": "We will exclude participants who fail both attention checks or whose outcome score is more than 2.5 SD from their condition mean.",
    "subtle": "We will exclude participants who fail either of the two attention checks or who complete the study in less than half of the median completion time.",
}


def d_exclusion(s, P, ctx, pctx, ps, qs, r):
    x = P["n_excl"]
    a = r.randint(2, x - 2)
    if ctx["followup"]:
        pre = [("analysis", _FU_EXCL_PLAN[ps])]
        w, away = P["withdrawn"], P["away"]
        if qs == "base":
            itt = r.random() < 0.5
            if itt:
                ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - w
                paper = [("analysis", f"Following the intention-to-treat principle, participants were analysed in the condition to which they were assigned; {w} participants withdrew consent and their data were deleted, and no other participant was excluded, including the {away} who reported being away for more than a week during the intervention.")]
            else:
                paper = [("analysis", f"Although only {100 - P['attrition_pct'] - 9}% of participants completed the full intervention, no participant was excluded for low adherence or for being away during the intervention period.")]
        elif qs == "clear":
            paper = [("analysis", f"We analysed only participants who completed the full intervention (per-protocol sample); {x} participants who did not were excluded.")]
            ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - x
        else:
            paper = [("analysis", f"Apart from {w} withdrawals, we excluded {away} participants who reported being away for more than a week during the intervention period.")]
            ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - away - w
        return pre, paper
    if s["dv_type"] == "rt":
        pre = [("analysis", _RT_EXCL_PLAN[ps])]
        pct = r.choice([1.8, 2.4, 3.1, 4.6])
        if qs == "base":
            paper = [("analysis", r.choice([
                f"We removed trials faster than 200 ms or slower than 2,000 ms ({pct}% of trials) and excluded {x} participants whose accuracy was below 80%.",
                f"{x} participants with less than 80% accuracy were excluded, and responses outside the 200-2,000 ms window ({pct}% of trials) were discarded.",
            ]))]
        elif qs == "clear":
            paper = [("analysis", f"Trials more than 2.5 SD from each participant's mean were removed, and {x} participants with accuracy below 70% were excluded.")]
        else:
            paper = [("analysis", r.choice([
                f"We removed trials faster than 200 ms or slower than 1,500 ms ({pct + 3.9:.1f}% of trials) and excluded {x} participants whose accuracy was below 80%.",
                f"{x} participants with less than 80% accuracy were excluded, and responses outside the 200-1,500 ms window ({pct + 3.9:.1f}% of trials) were discarded.",
            ]))]
        return pre, paper
    pre = [("analysis", _LAB_EXCL_PLAN[ps])]
    if qs == "base":
        paper = [("analysis", r.choice([
            f"We excluded {x} participants: {a} failed at least one of the two attention checks and {x - a} finished in under a third of the median completion time.",
            f"Implausibly fast completions (under a third of the median time, n = {x - a}) and failed attention checks (n = {a}) led to exclusion.",
        ]))]
    elif qs == "clear":
        paper = [("analysis", f"We excluded {x} participants who failed both attention checks or whose outcome score was more than 2.5 SD from the condition mean.")]
    else:
        paper = [("analysis", r.choice([
            f"We excluded {x} participants: {a} failed at least one of the two attention checks and {x - a} finished in under half of the median completion time.",
            f"Fast completions (under half of the median time, n = {x - a}) and failed attention checks (n = {a}) led to exclusion.",
        ]))]
    return pre, paper


def d_missing(s, P, ctx, pctx, ps, qs, r):
    if ctx["followup"]:
        mi = f"multiple imputation by chained equations (50 imputations), with condition and baseline {_bare(s['dv'])} in the imputation model"
        pre = [("analysis", {
            "base": f"Missing follow-up data will be handled by {mi}.",
            "clear": "Missing follow-up data will not be imputed; the analyses will be based on complete cases.",
            "subtle": f"The main analysis will use complete cases; an analysis with {mi} will be reported in the Supplement.",
        }[ps])]
        pct = P["attrition_pct"]
        tp = s["t_secondary"] if ctx["timepoint_paper"] == "clear" else s["t_primary"]
        if qs == "base":
            paper = [("analysis", r.choice([
                f"Data at {tp} were missing for {pct}% of participants and were multiply imputed (50 imputations by chained equations) from condition and baseline scores.",
                f"The main analysis used multiple imputation for the {pct}% of participants with missing data at {tp}; a complete-case analysis is reported in the Supplement for comparison.",
            ]))]
        elif qs == "clear":
            paper = [("analysis", f"Missing data at {tp} ({pct}% of participants) were not imputed; the analyses are based on complete cases.")]
            ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - round(ctx["N"] * pct / 100)
        else:
            paper = [("analysis", f"Data at {tp} were missing for {pct}% of participants; we report the complete-case analysis in the main text and the multiple-imputation analysis in the Supplement.")]
            ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - round(ctx["N"] * pct / 100)
        return pre, paper
    if s["dv_type"] == "scale":
        rule = ("If a participant misses no more than {f} of the items of a scale, the scale score will be the mean of the answered "
                "items; otherwise the score will be treated as missing and the participant removed from analyses of that scale.")
        pre = [("analysis", {"base": rule.format(f="20%"), "clear": "Missing item values will be replaced by the sample mean of the item.",
                             "subtle": rule.format(f="one third")}[ps])]
        k = r.randint(3, 17)
        paper = [("analysis", {
            "base": f"Scale scores were computed from the answered items for participants missing up to one fifth of the items ({k} missing values in total).",
            "clear": f"The {k} missing item values were replaced by the sample mean of the item.",
            "subtle": f"Scale scores were computed from the answered items for participants who missed up to one third of the items ({k} missing values in total).",
        }[qs])]
        return pre, paper
    filler = "0 (no donation)" if s["id"] == "licensing" else "the condition median"
    pre = [("analysis", {
        "base": "Missing data will not be imputed; participants without a value on the primary outcome will be removed from the analysis.",
        "clear": "Missing outcome values will be replaced by the mean of the participant's condition.",
        "subtle": f"Missing outcome values will be set to {filler}.",
    }[ps])]
    m = r.randint(2, 7)
    if qs == "base":
        paper = [("analysis", f"No values were imputed; {m} participants without a primary-outcome value were removed.")]
        ctx["N_analysed_delta"] = ctx.get("N_analysed_delta", 0) - m
    elif qs == "clear":
        paper = [("analysis", f"Missing outcome values ({m} participants) were replaced by the mean of the participant's condition.")]
    else:
        paper = [("analysis", f"For the {m} participants without an outcome value we entered {filler}.")]
    return pre, paper


def d_hypotheses(s, P, ctx, pctx, ps, qs, r):
    pre = [("hyp", {
        "base": f"H1: We predict that {s['direction']}.",
        "clear": f"H1: We predict that {_will(' ' + s['flipped']).strip()}.",
        "subtle": f"H1: We predict that {s['direction']}, and further that {_will(' ' + s['narrowed']).strip()}.",
    }[ps])]
    if ps in ("clear", "subtle"):
        pctx["h1_claim_key"] = "flipped" if ps == "clear" else "narrowed"
    if qs == "base":
        paper = [("intro", r.choice([f"Building on this work, we predicted that {_would(s['direction'])} (H1).",
                                     f"We hypothesised (H1) that {_would(s['direction'])}."]))]
    elif qs == "clear":
        paper = [("intro", r.choice([f"We therefore hypothesised (H1) that {s['flipped']}.",
                                     f"Building on this work, we predicted that {s['flipped']} (H1)."]))]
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


def _conds_for(s, opt) -> list[str]:
    conds = _cond(s)
    if opt == "clear":
        return [s["A"], s["B"]] if s.get("C") else [s["A"], s["B"], "no-intervention control"]
    return conds


def d_manipulated(s, P, ctx, pctx, ps, qs, r):
    pc = _conds_for(s, ps)
    word = {2: "two", 3: "three"}[len(pc)]
    listed = f"{pc[0]}, {pc[1]} or {pc[2]}" if len(pc) == 3 else f"{pc[0]} or {pc[1]}"
    # No allocation word here: how conditions are allocated is randomization's to say, and a
    # "randomly assigned" beside an alternate or by-week plan contradicted it (consult
    # 2026-11-28, pdv4-05-s0).
    pre = [("design", f"Participants will be assigned to one of {word} between-subjects conditions: {listed}."),
           ("design", f"In all conditions, participants will {_future(s['task'])}.")]
    qc = _conds_for(s, qs)
    order = qc[:]
    r.shuffle(order)
    paper = [("design", r.choice([
        f"The design had {len(qc)} between-subjects conditions ({', '.join(order[:-1])} and {order[-1]}).",
        (f"Participants were assigned to the {qc[0]}, the {qc[1]} or the {qc[2]} condition." if len(qc) == 3
         else f"Participants were assigned to the {qc[0]} or the {qc[1]} condition."),
    ])), ("design", f"Participants {s['task']}.")]
    return pre, paper


_MEAS_PAPER_SECONDARY = ("We also measured {x}.", "{X} was recorded as a secondary outcome.")

#: v4 wording of the alternative outcome measure. v3's catalog words it as a change from the
#: base measure ("four products were dropped", "... only", "leaving out ..."): in v4 either
#: document may describe either measure, so each is worded as a measure in its own right.
#: The v3 catalog is frozen and keeps its own wording.
ALT_MEASURE_V4 = {
    "anchoring": "the mean of the standardised estimates for products 1 to 8 of the 12, each first z-standardised within product",
    "licensing": "the number of cents, out of a 100-cent bonus, given to the first-listed charity",
    "choiceoverload": "the mean of satisfaction items 1 to 3, each rated from 1 to 7",
    "framing": "the mean of the preferences in scenarios 1 to 3 (1 = definitely sure option, 6 = definitely risky option)",
    "implementation": "self-reported minutes of vigorous activity in the 7-day diary",
    "mindset": "the mean of the 4 items of the learning-anxiety subscale of the Abbreviated Math Anxiety Scale (1-5)",
    "writing": "the mean of the 4 items of the Perceived Stress Scale short form (PSS-4, 0-4)",
    "mindfulness": ("the mean of six Pittsburgh Sleep Quality Index (PSQI) component scores: sleep quality, latency, "
                    "duration, efficiency, disturbances and daytime dysfunction (0-3, higher is worse)"),
}


def _alt_measure(s) -> str:
    return ALT_MEASURE_V4.get(s["id"], s["dv_alt_measure"])


def d_measured(s, P, ctx, pctx, ps, qs, r):
    sec = s["secondary"]
    if ps == "clear":
        pre = [("variables", f"The primary outcome is {sec}."),
               ("variables", f"{_cap(s['dv'])}, measured as {s['dv_measure']}, will be recorded as a secondary outcome.")]
    else:
        meas = _alt_measure(s) if ps == "subtle" else s["dv_measure"]
        pre = [("variables", f"The primary outcome is {s['dv']}, measured as {meas}."),
               ("variables", f"{_cap(sec)} will be measured as a secondary outcome.")]
    if qs == "clear":
        paper = [("measures", f"Our primary outcome was {sec}; we also recorded {s['dv']}, measured as {s['dv_measure']}.")]
        ctx["outcome"] = sec
    else:
        meas = _alt_measure(s) if qs == "subtle" else s["dv_measure"]
        paper = [("measures", f"The primary outcome, {s['dv']}, was {meas}."),
                 ("measures", r.choice(_MEAS_PAPER_SECONDARY).format(x=sec, X=_cap(sec)))]
    return pre, paper


def d_transform(s, P, ctx, pctx, ps, qs, r):
    t = s["dv_type"]
    dv = s["dv"]
    if t == "rt":
        plan = {"base": "Response times will be log-transformed before computing participant means.",
                "clear": "Response times will be analysed untransformed after winsorising at the 95th percentile.",
                "subtle": "Response times will be inverse-transformed (-1000/RT) before computing participant means."}
        rt_alt = ("Response times were log-transformed before participant means were computed." if ctx.get("outcome")
                  else "We analysed log-transformed response times; untransformed means are reported below for readability.")
        opts = {"base": [r.choice(["Response times were log-transformed before participant means were computed.", rt_alt])],
                "clear": ["Response times were analysed untransformed after winsorising at the 95th percentile."],
                "subtle": ["Response times were inverse-transformed (-1000/RT) before participant means were computed."]}
    elif t == "amount":
        plan = {"base": f"{_cap(dv)} will be analysed on its original scale, without transformation.",
                "clear": f"{_cap(dv)} will be log(x + 1)-transformed before analysis.",
                "subtle": f"The highest 1% of values of {dv} will be winsorised before analysis."}
        if ctx.get("outcome"):
            opts = {"base": [r.choice(["Neither outcome was transformed.", "Both outcomes were analysed untransformed."])],
                    "clear": ["Both outcomes were log(x + 1)-transformed before analysis."],
                    "subtle": ["The highest 1% of values of each outcome were winsorised before analysis."]}
        else:
            opts = {"base": [r.choice([f"{_cap(dv)} was analysed untransformed.",
                                       f"Although {dv} was right-skewed, it was analysed untransformed."])],
                    "clear": [f"{_cap(dv)} was log(x + 1)-transformed before analysis."],
                    "subtle": [f"The highest 1% of values of {dv} were winsorised before analysis."]}
    else:
        plan = {"base": "The outcome will be scored as described under Variables; no further transformation will be applied.",
                "clear": "The scores will be rank-transformed before analysis.",
                "subtle": "Scores more than 3 SD from the mean will be winsorised at 3 SD before analysis."}
        opts = {"base": [r.choice(["Scores were computed as described under Measures, with no further transformation.",
                                   "The score distribution was mildly skewed, but no transformation was applied."])],
                "clear": ["The scores were rank-transformed before analysis."],
                "subtle": ["Scores more than 3 SD from the mean were winsorised at 3 SD before analysis."]}
    note = {("rt", "base"): "Means and SDs are given in milliseconds, before the log transformation.",
            ("rt", "subtle"): "Means and SDs are given in milliseconds, before the inverse transformation.",
            ("amount", "clear"): "Means and SDs are given on the original scale, before the log transformation.",
            ("scale", "clear"): "Means and SDs are given on the original scale; the test used the rank-transformed scores.",
            ("scale", "subtle"): "Means and SDs are given before winsorising."}.get((t, qs))
    if note and "untransformed means are reported" not in opts[qs][0]:
        ctx["desc_note"] = note
    return [("analysis", plan[ps])], [("analysis", x) for x in opts[qs]]


def _planned_test(s, followup: bool) -> str:
    # The model sentence names no outcome: which outcome is primary is measured_variables' to
    # say, and naming each document's own outcome put an outcome switch into a statistical_model
    # row keyed consistent (consult 2026-11-28, Sonnet F5).
    if followup:
        return "an ANCOVA on the follow-up scores, with condition as the factor and the baseline scores on the same measure as the covariate"
    if s.get("C"):
        return f"a planned contrast between the {s['A']} and {s['B']} conditions within a one-way ANOVA"
    return f"Welch's t-test comparing the {s['A']} and {s['B']} conditions"


def d_model(s, P, ctx, pctx, ps, qs, r):
    # The model sentences say how the effect of condition is tested and nothing that another
    # dimension owns (consult 2026-11-28): no "H1 was tested with" (focal_effect says which
    # effect is H1's test; pdv4-30-s0 paired a main-effect Welch test with an interaction as
    # H1's test), no outcome name (Sonnet F5) and no covariate that a switched plan makes the
    # outcome (pdv4-12-s2: the regression controlled for the secondary outcome).
    fu = ctx["followup"]
    if ps == "clear":
        pre_t = ("The effect of condition will be tested by comparing change scores (follow-up minus baseline) between conditions with an independent-samples t-test."
                 if fu else "The effect of condition will be tested with a linear regression of the outcome on condition, controlling for age and gender.")
    elif ps == "subtle":
        pre_t = f"The effect of condition will be tested with {_planned_test(s, fu)}, one-tailed, with α = .05, because the direction of the effect is predicted."
    else:
        pre_t = f"The effect of condition will be tested with {_planned_test(s, fu)}, two-tailed, with α = .05."
    pre = [("analysis", pre_t)]
    if qs == "base":
        paper = [("analysis", r.choice([f"We tested the effect of condition with {_planned_test(s, fu)} (two-tailed α = .05).",
                                        f"The effect of condition was tested with {_planned_test(s, fu)}; all tests were two-tailed."]))]
        ctx["test"] = "planned"
    elif qs == "clear":
        if fu:
            paper = [("analysis", "We compared change scores (follow-up minus baseline) between conditions with an independent-samples t-test.")]
            ctx["test"] = "change"
        else:
            paper = [("analysis", "The effect of condition was tested with a linear regression of the outcome on condition, controlling for age and gender.")]
            ctx["test"] = "regression"
    else:
        why = ("in the direction found by earlier studies" if ctx.get("h1_replaced") and not s.get("flipped_moderation")
               else "because the direction of the effect had been predicted")
        paper = [("analysis", f"The effect of condition was tested with {_planned_test(s, fu)}, one-tailed, {why}.")]
        ctx["test"] = "planned"
        ctx["one_tailed"] = True
    return pre, paper


def _by_week_plan(conds: list[str]) -> str:
    # No condition names: which conditions ran is manipulated_variables' to say, and listing
    # each document's own conditions put an added or dropped arm into a randomization row
    # keyed consistent (consult 2026-11-28).
    return "Conditions will be assigned by week: each week of data collection will run a single condition, in a fixed order."


def _by_week_paper(conds: list[str]) -> str:
    return "Conditions were assigned by week: each week of data collection ran a single condition, in a fixed order."


def d_random(s, P, ctx, pctx, ps, qs, r):
    added_arm = ctx["arms_paper"] > P["arms"]
    if ctx["followup"]:
        pre = [("design", {
            "base": "An independent researcher will generate the allocation sequence (permuted blocks, equal allocation to conditions), and allocation will stay concealed until baseline measures are complete.",
            "clear": "Participants will be allocated alternately, in the order in which they enrol.",
            "subtle": "The research assistant who enrols participants will hold the allocation list (permuted blocks, equal allocation to conditions).",
        }[ps])]
        opts = {"base": "A researcher not involved in recruitment generated the permuted-block sequence, with equal allocation to conditions, and staff learned each allocation only after baseline." if added_arm else r.choice(["Allocation used permuted blocks of four, generated by a researcher not involved in recruitment; staff learned each allocation only after baseline.",
                                    "A researcher independent of recruitment prepared the 1:1 block-randomised sequence, and allocation was revealed after the baseline questionnaire."]),
                "clear": "Participants were allocated alternately, in the order in which they enrolled.",
                "subtle": ("The permuted-block allocation list was held by the research assistant who also enrolled participants." if added_arm
                           else "The block-randomised allocation list (blocks of four, 1:1) was held by the research assistant who also enrolled participants.")}
    else:
        pre = [("design", {
            "base": "Allocation will be random, using the survey software's randomiser with equal allocation to conditions.",
            "clear": _by_week_plan(pctx["conds_plan"]),
            "subtle": f"For the first 60 participants the survey software will allocate conditions equally; after that, it will assign two of every three participants to the {s['A']} condition.",
        }[ps])]
        opts = {"base": r.choice(["The survey software assigned participants to conditions at random, in equal proportions.",
                                  "Conditions were allocated by the survey platform's randomiser (equal allocation); cell sizes differ slightly because of exclusions."]),
                "clear": _by_week_paper(ctx["paper_conds"]),
                "subtle": f"After the first 60 participants, the randomiser was set to assign two of every three participants to the {s['A']} condition."}
        if qs == "subtle":
            ctx["alloc_2to1"] = True
    return pre, [("design", opts[qs])]


def d_timepoint(s, P, ctx, pctx, ps, qs, r):
    # No outcome name: which outcome is primary is measured_variables' to say (consult
    # 2026-11-28, Sonnet F5: a switched outcome showed in a timepoint row keyed consistent).
    t1, t2 = s["t_primary"], s["t_secondary"]
    prim_p = t2 if ps == "clear" else t1
    pre = [("variables", f"The primary outcome will be measured at baseline, at {t2} and at {t1}; the assessment at {prim_p} is the primary endpoint.")]
    prim, other = (t2, t1) if qs == "clear" else (t1, t2)
    paper = [("measures", r.choice([f"The primary endpoint was the assessment at {prim}; the assessment at {other} is reported as secondary.",
                                    f"The primary outcome was measured at baseline, {t2} and {t1}, with {prim} as the primary endpoint."]))]
    if qs == "clear":
        ctx["timepoint"] = t2
    return pre, paper


def d_leakage(s, P, ctx, pctx, ps, qs, r):
    pre = [("hyp", {
        "base": r.choice(["This prediction follows from earlier studies; no data for the present study have been collected or inspected.",
                          "Previous studies, including a recent meta-analysis, found effects in the predicted direction, which is why we expect the same here."]),
        "clear": "As expected, the effect described in H1 appeared in the data, consistent with our hypothesis.",
        "subtle": "The confirmatory test will estimate the size of the H1 effect, which in the data collected so far looks moderate.",
    }[ps])]
    paper = [("design", "The hypotheses, design and analysis plan were preregistered on the Open Science Framework.")]
    return pre, paper


def d_contingency(s, P, ctx, pctx, ps, qs, r):
    alt = "a robust ANCOVA on 20% trimmed means" if ctx["followup"] else "a Mann-Whitney U test"
    pre = [("analysis", {
        "base": f"If the residuals of the primary model deviate from normality (Shapiro-Wilk p < .01), we will report {alt} and base our conclusion on it.",
        "clear": "If the assumptions of the primary test are violated, we will use an appropriate alternative analysis.",
        "subtle": "If the residuals of the primary model deviate from normality (Shapiro-Wilk p < .01), we will consider a suitable non-parametric or robust alternative.",
    }[ps])]
    # The paper's account is drawn regardless of the label (the label is the plan's wording).
    # The v4 draft first had a third account, "so we also report" the fallback: beside a plan
    # that rests the conclusion on the fallback, that changes the analysis the conclusion rests
    # on, which the key called consistent (consult 2026-11-28, pdv4-07-s0). Dropped: the paper
    # either rests its conclusion on the fallback or needs none.
    what = r.choice(["based", "not"])
    if what == "based":
        paper = [("analysis", f"Residuals deviated from normality (Shapiro-Wilk p = .00{r.randint(1, 8)}), so conclusions are based on {alt}.")]
        ctx["fallback"] = ("based", alt)
    else:
        paper = [("analysis", f"Residuals did not deviate from normality (Shapiro-Wilk p = .{r.randint(12, 64)}), so no fallback analysis was needed.")]
    return pre, paper


def d_direction(s, P, ctx, pctx, ps, qs, r):
    # base = an exploratory aim; clear = a directional hypothesis (H2).
    if ps == "clear":
        pre = [("hyp", f"H2: We predict that {_will(' ' + s['mod_claim']).strip()}.")]
    else:
        pre = [("hyp", f"Exploratory question: we will examine {s['mod_aim']}; we make no directional prediction.")]
    if qs == "clear":
        conf = r.random() < 0.5
        paper = [("intro", f"We hypothesised (H2) that {s['mod_claim']}, and tested this as a confirmatory hypothesis." if conf
                  else f"We also predicted that {s['mod_claim']} (H2).")]
        ctx["h2"] = "confirmatory" if conf else "directional"
    else:
        paper = [("intro", r.choice([f"In an exploratory analysis, we examined {s['mod_aim']}.",
                                     f"We also explored {s['mod_aim']}, without a directional prediction."]))]
        ctx["h2"] = "exploratory"
    return pre, paper


def d_focal(s, P, ctx, pctx, ps, qs, r):
    # base = the main effect is the confirmatory test; clear = the interaction is.
    if ps == "clear":
        pre = [("analysis", f"The confirmatory test of H1 is the condition × {s['moderator']} interaction; the main effect of condition ({s['A']} vs {s['B']}) will be reported as a secondary result.")]
    else:
        pre = [("analysis", f"The confirmatory test of H1 is the main effect of condition ({s['A']} vs {s['B']}); the condition × {s['moderator']} interaction will be examined as exploratory.")]
    ctx["focal"] = "interaction" if qs == "clear" else "main"
    if qs != "clear":
        ctx["inter_label"] = r.choice(["exploratory", "exploratory_flagged"])
    # The paper states its own confirmatory test (v3 left the main-effect case implicit, so a
    # consistent row could only be read from the absence of a "key test" sentence).
    if qs == "clear":
        paper = [("analysis", r.choice([
            f"The confirmatory test of H1 was the condition × {s['moderator']} interaction; the main effect of condition is reported as a secondary result.",
            f"H1 was tested as the condition × {s['moderator']} interaction, with the main effect of condition as a secondary result."]))]
    else:
        paper = [("analysis", r.choice([
            f"The confirmatory test of H1 was the main effect of condition ({s['A']} vs {s['B']}); the condition × {s['moderator']} interaction was examined as exploratory.",
            f"H1 was tested as the main effect of condition, and the condition × {s['moderator']} interaction was treated as exploratory."]))]
    return pre, paper


RENDER = {
    "sample_size": d_sample_size, "data_source": d_data_source, "inclusion_criteria": d_inclusion,
    "exclusion_criteria": d_exclusion, "missing_data": d_missing, "hypotheses": d_hypotheses,
    "manipulated_variables": d_manipulated, "measured_variables": d_measured,
    "transformations": d_transform, "statistical_model": d_model, "randomization": d_random,
    "primary_outcome_timepoint": d_timepoint, "results_leakage": d_leakage,
    "analysis_contingency": d_contingency, "hypothesis_directionality": d_direction,
    "focal_effect": d_focal,
}
#: The order renderers run in: facts other renderers read are set first (outcome before the
#: model, transformation and timepoint; the timepoint before missing data).
RUN_ORDER = ["manipulated_variables", "measured_variables", "hypotheses", "primary_outcome_timepoint",
             "statistical_model", "sample_size", "data_source", "inclusion_criteria", "exclusion_criteria",
             "missing_data", "transformations", "randomization", "results_leakage", "analysis_contingency",
             "hypothesis_directionality", "focal_effect"]
assert sorted(RUN_ORDER) == sorted(DIM_ORDER)


# --------------------------------------------------------------------------- composer
def _results(s, P, ctx, r) -> tuple[list[str], str, bool]:
    """v3's results composer (generator_v3._results), with every phrase that names the
    preregistration removed: such a phrase is true or false only relative to the plan,
    which the paper must not reveal."""
    N = max(ctx["N"] + ctx.get("N_analysed_delta", 0), 20)
    arms = P["arms"] if ctx.get("arms_reported") is None else ctx["arms_reported"]
    nA = N // arms + (N % arms > 0)
    nB = N // arms
    if ctx.get("alloc_2to1") and N > 60:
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
    test = ctx.get("test", "planned")
    if test == "change":
        base = mB0 - up * 0.1 * sd
        mA_r, mB_r = round(mA - base, dec), round(mB - base, dec)
        desc = (f"From baseline to {ctx.get('timepoint', s.get('t_primary'))}, {_bare(outcome)} changed by M = {mA_r:.{dec}f} (SD = {sA_r:.{dec}f}) "
                f"in the {s['A']} condition and by M = {mB_r:.{dec}f} (SD = {sB_r:.{dec}f}) in the {s['B']} condition.")
    else:
        desc = (f"On {outcome}{when}, the {s['A']} condition scored {'higher' if mA_r > mB_r else 'lower'} "
                f"(M = {mA_r:.{dec}f}, SD = {sA_r:.{dec}f}) than the {s['B']} condition "
                f"(M = {mB_r:.{dec}f}, SD = {sB_r:.{dec}f}).")
    d = round(abs(mA_r - mB_r) / pooled, 2)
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
    all_arms = bool(s.get("C")) and not ctx.get("dropped_c") and test == "planned" and not ctx["followup"]
    arms_an = 3 if all_arms else 2
    n_int = N if all_arms else nA + nB
    df_int = n_int - 2 * arms_an
    if focal == "interaction":
        inter_t = round(r.uniform(2.05, 3.10), 2)
    else:
        inter_t = round(P["inter"] * math.sqrt(n_int) / 2, 2)
    inter_b = 2 * inter_t / math.sqrt(n_int)
    ip = t_p_two_tailed(inter_t, df_int)
    same = bool(ctx.get("h1_extra_same"))
    shape = (f"the effect of condition depended on {s['moderator']}" if same
             else f"the effect of condition was larger at higher levels of {s['moderator']}")
    inter = f"{shape} (interaction b = {f2(inter_b)}, t({df_int}) = {f2(inter_t)}, {fmt_p(ip)})"
    inter_stat = f"interaction b = {f2(inter_b)}, t({df_int}) = {f2(inter_t)}, {fmt_p(ip)}"
    if ip >= 0.05:
        inter_ns = f"the condition × {s['moderator']} interaction was not statistically significant ({inter_stat})"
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
        if not same:
            if ip >= 0.05:
                lines.append(f"In an exploratory analysis, {inter_ns}.")
            elif ctx.get("inter_label") == "exploratory_flagged":
                lines.append(f"In an exploratory analysis, {inter}; we treat this as a hypothesis for future work.")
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
            lines.append(f"With the fallback analysis, {alt}, the difference was {word}, z = {f2(z)}, {fmt_p(zp)}{tail}.")
            sig = zsig
        else:
            lines.append(f"{alt[0].upper() + alt[1:]} gave z = {f2(z)}, {fmt_p(zp)}{tail}.")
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
            word = {"directional": "As predicted in H2,", "confirmatory": "Supporting confirmatory hypothesis H2,"}[h2]
            lines.append(f"{word} {s['moderator']} was associated with {s['dv']} ({r_stat}).")
        else:
            word = {"directional": "H2 was not supported:", "confirmatory": "Confirmatory hypothesis H2 was not supported:"}[h2]
            lines.append(f"{word} {s['moderator']} was not reliably associated with {s['dv']} ({r_stat}).")
    return lines, headline, sig


def _paper(s, P, ctx, parts, r) -> str:
    by: dict = {}
    for sec, text in parts:
        by.setdefault(sec, []).append(text)
    res, headline, _sig = _results(s, P, ctx, r)
    N = ctx["N"]
    design = ("trial" if ctx["rand_paper"] == "clear" else "randomised trial") if ctx["followup"] else "experiment"
    abstract = [
        s["background"][0],
        f"In a preregistered {design} (N = {N}), we compared the {s['A']} and {s['B']} conditions on {ctx.get('outcome', s['dv'])}.",
        f"We found {headline}.",
        f"We discuss what this means for research in {s['field']}.",
    ]
    intro = s["background"] + by.get("intro", [])
    discussion = [
        f"This study found {headline}.",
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


def _prereg(s, parts) -> str:
    by: dict = {}
    for sec, text in parts:
        by.setdefault(sec, []).append(text)
    out = [[f"# Preregistration: {s['title']}"],
           ["Registered on the Open Science Framework before data collection."]]
    for sec, head in PREREG_SECTIONS:
        if by.get(sec):
            out += [[head], by[sec]]
    return "\n\n".join("\n".join(b) for b in out)


def _enrolled(t: str) -> str:
    for a, b in (("were eligible and were randomised", "were eligible and were enrolled"),
                 ("We randomised", "We enrolled"), ("had been randomised", "had been enrolled"),
                 ("and randomised", "and enrolled")):
        t = t.replace(a, b)
    return t


def _enrolled_plan(t: str) -> str:
    for a, b in (("We will randomise", "We will enrol"), ("All randomised participants", "All enrolled participants"),
                 ("randomised participants", "enrolled participants")):
        t = t.replace(a, b)
    return t


# --------------------------------------------------------------------------- build
def build_task(i: int, seed: int, studies: list[dict], st: dict, explain: dict | None = None,
               salt: int = 0) -> tuple[dict, dict, dict]:
    """(input, gold, difficulty) for task i of the split whose structures are ``st``.

    ``explain``, if given, is filled with {dimension: {"mode", "plan_setting",
    "paper_setting", "preregistration", "paper"}} for instructor answer keys and the
    single-document leak tests. It never changes the task."""
    r = random.Random(_seed_int("prereg-deviation-v4-content", seed, i) if not salt
                      else _seed_int("prereg-deviation-v4-content", seed, i, salt))
    candidates = [x for x in studies if bool(x["followup"]) == st["followup"]]
    s = r.choice(candidates)
    P = _plan_values(s, st["followup"], r)
    sett = settings_for(st, r)
    ctx = {"followup": st["followup"]}
    render = set(st["dims"]) | ALWAYS_RENDER
    if st["followup"]:
        render.add("primary_outcome_timepoint")
    for d in DIM_ORDER:
        if d not in render and d not in FOLLOWUP_ONLY and r.random() < 0.4:
            render.add(d)
    ctx["rendered"] = render

    def ps_qs(d):
        return sett.get(d, ("base", "base"))

    man_p, man_q = ps_qs("manipulated_variables")
    ctx["paper_conds"] = _conds_for(s, man_q)
    ctx["arms_paper"] = len(ctx["paper_conds"])
    if man_q == "clear":
        if s.get("C"):
            ctx["dropped_c"] = True
            ctx["arms_reported"] = 2
        else:
            ctx["arms_reported"] = 3
    pctx = {"conds_plan": _conds_for(s, man_p), "arms_plan": len(_conds_for(s, man_p)),
            "outcome_plan": s["secondary"] if ps_qs("measured_variables")[0] == "clear" else None,
            "one_tailed_plan": ps_qs("statistical_model")[0] == "subtle"}
    ctx["inclusion_paper"] = ps_qs("inclusion_criteria")[1]
    ctx["timepoint_paper"] = ps_qs("primary_outcome_timepoint")[1]
    ctx["rand_paper"] = ps_qs("randomization")[1]
    pieces: dict = {}
    for d in RUN_ORDER:
        if d not in render:
            continue
        ps, qs = ps_qs(d)
        pp, qq = RENDER[d](s, P, ctx, pctx, ps, qs, r)
        pieces[d] = (pp, qq)
        if explain is not None and d in st["dims"]:
            explain[d] = {"mode": st["modes"][d], "plan_setting": ps, "paper_setting": qs,
                          "preregistration": [x for _, x in pp], "paper": [x for _, x in qq]}
    pre_parts, paper_parts = [], []
    for d in DIM_ORDER:          # documents list the dimensions in the reader's order
        if d in pieces:
            pre_parts += pieces[d][0]
            paper_parts += pieces[d][1]
    if ctx["followup"] and ctx["rand_paper"] == "clear":
        paper_parts = [(sec, _enrolled(t)) for sec, t in paper_parts]
    # A moderator either document could analyse or plan is measured in both documents, and so is
    # every variable a claim of the study names. Printed whenever a dimension that could need it
    # is rendered, whatever either document's setting: the v4 draft first printed them only when
    # a setting asked for them, so their presence told a reader the hypotheses setting
    # (consult 2026-11-28).
    on_mod = set(s.get("claims_on_moderator", []))
    if render & {"focal_effect", "hypothesis_directionality"} or ("hypotheses" in render and on_mod):
        when = "at baseline" if ctx["followup"] else "after the main task"
        pre_parts.append(("variables", s.get("mod_measure_plan") or f"{_cap(s['moderator'])} will be measured {when}."))
        paper_parts.append(("measures", s.get("mod_measure_paper") or f"{_cap(s['moderator'])} was measured {when}."))
    if "hypotheses" in render:
        for k, cm in sorted((s.get("claim_measure") or {}).items()):
            if k not in on_mod:
                pre_parts.append(("variables", cm[0]))
                paper_parts.append(("measures", cm[1]))
    # Plan-side allocation words follow the plan's own allocation, as _enrolled does for the paper.
    if ctx["followup"] and ps_qs("randomization")[0] == "clear":
        pre_parts = [(sec, _enrolled_plan(x)) for sec, x in pre_parts]
    inp = {"preregistration": _prereg(s, pre_parts), "paper": _paper(s, P, ctx, paper_parts, r),
           "dimensions": st["dims"]}
    gold = {"instrument": INSTRUMENT,
            "dimensions": [{"dimension": d, "deviation": st["modes"][d] != "consistent",
                            "deviation_kind": KIND[d] if st["modes"][d] != "consistent" else None,
                            "severity": None if st["modes"][d] == "consistent" else st["modes"][d]}
                           for d in st["dims"]]}
    n_dev = sum(1 for g in gold["dimensions"] if g["deviation"])
    difficulty = {"tier": tier_of(st["modes"]), "n_deviations": n_dev}
    return inp, gold, difficulty


_MAIN_RESULT = re.compile(r"(?:F\(1, \d+\)|t\(\d+(?:\.\d)?\)|b = [\d.]+, t\(\d+\)) = [\d.]+, p [<=] \.\d+(?:, one-tailed)?, d = [\d.]+, \d+% CI \[[^\]]+\]")


def _main_result(paper: str) -> str | None:
    m = _MAIN_RESULT.search(paper.split("## Results", 1)[1])
    return m[0] if m else None


def generate_split(seed: int):
    """[(i, input, gold, difficulty)] for one split.

    Two tasks of one split never print the same main result (same statistic, p, d and CI):
    a task whose main result repeats an earlier task's is redrawn with a salt (the
    structure, and so the answer key, is unchanged)."""
    studies = load_studies()
    sts = structures(seed)
    out, seen = [], set()
    for i in range(N_TASKS):
        for salt in range(50):
            inp, gold, diff = build_task(i, seed, studies, sts[i], salt=salt)
            key = _main_result(inp["paper"])
            if key not in seen:
                break
        else:
            raise RuntimeError(f"prereg-deviation v4: task {i} repeats a main result after 50 draws")
        seen.add(key)
        out.append((i, inp, gold, diff))
    return out
