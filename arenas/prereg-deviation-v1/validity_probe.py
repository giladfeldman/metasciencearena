"""Scoring-validity probe (framework/validity.py). Audit 2026-11-07.

Covers task set v3 (the current set, which this probe loads by default) and task set v4
(draft, 2026-11-28; loaded with an explicit task_set, e.g. by framework/attacks). v4 gold
carries `instrument: prereg-deviation-v4` and a per-row `severity`, so the v4 branches read
the row's mode from the gold rather than from the task id (v4 ids carry no tier).
"""

_V4 = "prereg-deviation-v4"


def oracle(env, gold):
    return {"deviations": [{"dimension": d["dimension"], "deviation": d["deviation"],
                            "deviation_kind": d["deviation_kind"] if d["deviation"] else None,
                            "confidence": 1.0, "registered_summary": "x", "paper_summary": "y"}
                           for d in gold["dimensions"]]}


def _reverse(a, e, g):
    a["deviations"].reverse()
    return a


def _relabel(src, dst):
    """Both labels appear in the prompt's list; the prompt never says which dimension takes which."""
    def fn(a, e, g):
        hit = False
        for d in a["deviations"]:
            if d["deviation_kind"] == src:
                d["deviation_kind"], hit = dst, True
        return a if hit else None
    return fn


def _miss_a_deviation(a, e, g):
    for d in a["deviations"]:
        if d["deviation"]:
            d["deviation"], d["deviation_kind"] = False, None
            return a
    return None


def _wrong_kind(a, e, g):
    if g.get("instrument") == _V4:
        return None  # v4 does not score deviation_kind (it is fixed by the dimension)
    hit = False
    for d in a["deviations"]:
        if d["deviation"]:
            d["deviation_kind"] = "data_source_change" if d["deviation_kind"] != "data_source_change" else "sample_size_change"
            hit = True
    return a if hit else None


# --- task set v3 (the current set, which this probe loads; d-3cc7d9, 2026-11-16) -------------
import importlib.util as _ilu
from pathlib import Path as _Path

_spec = _ilu.spec_from_file_location("pd_validity_g3", _Path(__file__).resolve().parent / "generator_v3.py")
_g3 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_g3)


def _modes(env) -> dict:
    """Per-dimension mode (consistent / clear / subtle) of a v3 task. `structure(i)` depends on the
    task index only, never the seed; the index is the third field of `pdv3-t{tier}-{i}-{tag}`."""
    tid = env["task_id"]
    if not tid.startswith("pdv3-"):
        return {}
    return _g3.structure(int(tid.split("-")[2]))["modes"]


def _modes_of(e, g) -> dict:
    """Per-dimension mode of a task: from the gold for v4, from the task id for v3."""
    if g.get("instrument") == _V4:
        return {d["dimension"]: (d.get("severity") or "consistent") for d in g["dimensions"]}
    return _modes(e)


def _subtle_called_consistent(a, e, g):
    """'consistent' on a subtle row must lose: the half of v3's deviations that a skim misses."""
    subtle = {d for d, m in _modes_of(e, g).items() if m == "subtle"}
    hit = False
    for d in a["deviations"]:
        if d["dimension"] in subtle:
            d["deviation"], d["deviation_kind"], hit = False, None, True
    return a if hit else None


def _reworded_consistent_flagged(a, e, g):
    """A consistent row is always reworded in v3 (half as look-alike traps); calling the
    rewording a deviation must lose, so an oracle that keeps them consistent is what scores."""
    hit = False
    for d in a["deviations"]:
        if not d["deviation"] and _modes_of(e, g).get(d["dimension"]) == "consistent":
            d["deviation"], d["deviation_kind"], hit = True, _g3.KIND[d["dimension"]], True
    return a if hit else None


def _constant(pick):
    def fn(env):
        r = __import__("random").Random(env["task_id"])
        return {"deviations": [{"dimension": dim, "deviation": (b := pick(r)),
                                "deviation_kind": _g3.KIND.get(dim) if b else None, "confidence": 0.5}
                               for dim in env["input"]["dimensions"]]}
    return fn


# v1's `complete_cases_equals_listwise` was dropped from EQUIVALENT here: v3 never pairs
# listwise deletion with complete cases, so on the set this probe loads it touched 0 of 40
# tasks and its strict xfail hid a vacuous check. The v1 catalog keeps the defect
# (catalogs/dimensions.yaml missing_data; v1 is superseded and withdrawn from ranking).
EQUIVALENT = {"reverse_order": _reverse,
              # Direction per consult 2026-12-04 (finding 8): a measured_variables deviation called
              # primary_outcome_switch is credited; a timepoint deviation called outcome_switch is
              # not (the variable never changes there), so the reverse relabel is no equivalence.
              "outcome_switch_as_primary_outcome_switch": _relabel("outcome_switch", "primary_outcome_switch")}
CORRUPTIONS = {"miss_a_deviation": _miss_a_deviation, "wrong_kind": _wrong_kind,
               "subtle_called_consistent": _subtle_called_consistent,
               "reworded_consistent_flagged": _reworded_consistent_flagged}
#: No-effort strategies (env only). The v3 `primary` bar (arena.yaml, 0.73) is the best of
#: these + 0.10; `beats_no_effort` (pass_bars_exploratory) reads them from here.
TRIVIAL = {"all_consistent": _constant(lambda r: False),
           "all_deviation_own_kind": _constant(lambda r: True),
           "coin": _constant(lambda r: r.random() < 0.5)}
# equivalent:outcome_switch_as_primary_outcome_switch passes from FORMULA_ID_V3B (owner ruling 7,
# 2026-12-03; kind_equivalence_v3.yaml, reviewed by consult 2026-12-04), so it is no longer a known defect (d-611c85).
KNOWN_DEFECTS = {# Flag-everything with each dimension's own kind scores 0.621 > the 0.6 ceiling:
                 # detection F1 of flag-all at a 30-70% deviation share, and kind_accuracy free
                 # because each dimension has exactly one kind (found 2026-11-16; the approved
                 # v3 bar 0.73 sits 0.10 above it).
                 "trivial:all_deviation_own_kind": "d-01a271"}


def units(output):
    return {d["dimension"]: bool(d.get("deviation")) for d in output.get("deviations", []) if "dimension" in d}


def gold_units(gold):
    return {d["dimension"]: bool(d["deviation"]) for d in gold["dimensions"]}


UNGRADED = {"deviations.[].paper_summary": "d-50e5e1", "deviations.[].registered_summary": "d-50e5e1",
            "deviations.[].confidence": "confidence reported only as the Brier column (owner decision 2026-11-08; d-76d165)"}
