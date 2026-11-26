"""Scoring-validity probe (framework/validity.py). Written 2026-11-08, task set v2.

The prompt asks for "at least 4 decimal places"; `rounded_to_4dp` holds it to that.
"""
import copy

TASK_SET = "v2"
#: Gold for another seed needs the R pipeline (tools/build_gold_v2.py: metafor, RoBMA via
#: JAGS); only the revealed and private sets are precomputed in task_sets/v2/_r_gold.json.
MULTI_SEED = "gold for other seeds needs the R pipeline (tools/build_gold_v2.py)"


def oracle(env, gold):
    return copy.deepcopy(gold["gold_stats"])


def _round4(a, e, g):
    for block in a.values():
        for k, v in block.items():
            if k != "k0":
                block[k] = round(v, 4)
    return a


def _k0_float(a, e, g):
    a["trimfill"]["k0"] = float(a["trimfill"]["k0"])
    return a


def _reorder(a, e, g):
    return {m: dict(reversed(list(a[m].items()))) for m in reversed(list(a))}


def _drop_robma(a, e, g):
    a.pop("robma")
    return a


def _egger_off(a, e, g):
    a["egger"]["p"] = min(1.0, a["egger"]["p"] + 0.1) if a["egger"]["p"] < 0.9 else a["egger"]["p"] - 0.1
    return a


def _all_wrong(a, e, g):
    for m, block in a.items():
        for k, v in block.items():
            if k == "k0":
                block[k] = v + 3
            elif k == "bf_bias":
                block[k] = v * 20.0
            elif k in ("p", "lrt_p"):
                block[k] = v - 0.3 if v > 0.5 else v + 0.3
            elif k == "tau":
                block[k] = v - 0.5 if v > 0 else v + 0.5
            else:
                block[k] = v + 1.0
    return a


EQUIVALENT = {"rounded_to_4dp": _round4, "k0_as_float": _k0_float, "key_order": _reorder}
CORRUPTIONS = {"omit_robma": _drop_robma, "egger_p_off_by_0_1": _egger_off}
WRONG = {"every_statistic_wrong": _all_wrong}
KNOWN_DEFECTS: dict = {}


def _naive_pooled(env):
    """Report the fixed-effect pooled mean as every estimate; uninformative p-values."""
    st = env["input"]["studies"]
    w = [1.0 / (s["sei"] ** 2) for s in st]
    m = sum(wi * s["yi"] for wi, s in zip(w, st)) / sum(w)
    return {"begg": {"p": 0.5, "tau": 0.0}, "egger": {"p": 0.5}, "peese": {"estimate": m},
            "pet": {"estimate": m}, "robma": {"bf_bias": 1.0, "mu": m},
            "three_psm": {"estimate": m, "lrt_p": 0.5}, "trimfill": {"estimate": m, "k0": 0}}


TRIVIAL = {"naive_pooled_mean_everywhere": _naive_pooled}
UNGRADED: dict = {}
