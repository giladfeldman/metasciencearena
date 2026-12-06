"""Pass bars before scoring (owner decision 2026-10-14; handling of older arenas 2026-11-12, d-a09e3f).

The rule: before any arena stage scores a player, its pass bars go into arena.yaml
(`pass_bars`) and are committed. Until 2026-11-12 nothing enforced it, and 26 arenas were
scored or set up without bars, five of them created after the rule. The runner now refuses
to play a task set of this benchmark (an arena directory under the repository's `arenas/`)
unless one of these holds:

1. **Declared bars.** arena.yaml has `pass_bars`. If the block names `task_set_versions`, it
   covers only those; otherwise it covers every task set of the arena. A block whose `status`
   starts with "proposed" is awaiting the owner and does not count.
2. **A named exemption** (EXEMPT): the owner's 2026-11-12 choice ("exemption list now, plus
   post-hoc exploratory bars for each, clearly labelled"). It covers only the task-set
   versions that existed on 2026-11-12, so a task set minted later must declare real bars
   before its first run. Every exempt arena carries a `pass_bars_exploratory` block whose
   `status` says it was written after scores existed, so it is never read as a
   pre-declaration. The list may only shrink (framework/tests/test_pass_bars.py).
3. **A pretest under pre-declared pretest criteria** (PRETEST): the human-coded
   meta-analysis study runs pretest rounds before its preregistration, under quantitative
   criteria fixed in its PLAN before the first pretest (committed 2026-10-12; first pretest
   records 2026-10-17). Only a run whose output file is named as a pretest (`__pretest`, the
   same marker framework/item_analysis.py excludes) is admitted, and only with the
   `pass_bars_pretest` block that transcribes those criteria. The full run still needs (1).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_BEFORE_RULE = "scored before the pass-bar rule (2026-10-14)"
_AFTER_RULE = "scored after the 2026-10-14 rule without bars (breach recorded 2026-11-12, d-a09e3f)"

#: arena_id -> (why it plays without pre-declared bars, task-set versions covered).
#: The versions are those the arena had on 2026-11-12. May only shrink.
EXEMPT: dict[str, tuple[str, frozenset[str]]] = {
    "code-translation-r-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "effect-size-conversion-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "grim-consistency-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "open-practices-repro-v1": (_BEFORE_RULE, frozenset({"v1", "v2"})),
    "p-curve-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "pdf-citation-matching-v1": (_BEFORE_RULE, frozenset({"v1", "v2", "v3"})),
    "pdf-reference-parsing-v1": (_BEFORE_RULE, frozenset({"v1", "v2", "v3"})),
    "pdf-section-structure-v1": (_BEFORE_RULE, frozenset({"v1", "v3"})),
    "pdf-table-extraction-v1": (_BEFORE_RULE, frozenset({"v1", "v3"})),
    "pdf-text-fidelity-v1": (_BEFORE_RULE, frozenset({"v1", "v2", "v3"})),
    "power-reporting-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "prereg-deviation-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "prereg-extraction-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "publication-bias-v1": (_BEFORE_RULE, frozenset({"v1", "v2"})),
    "reference-integrity-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "replication-target-lookup-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "reporting-completeness-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "significance-language-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "sprite-plausibility-v1": (_BEFORE_RULE, frozenset({"v1", "v2"})),
    "transparency-statements-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "zcurve-evidential-v1": (_BEFORE_RULE, frozenset({"v1"})),
    "stats-from-pdf-v1": (_AFTER_RULE, frozenset({"v1"})),
    "i4r-repro-audit-real-svoboda-v1": (_AFTER_RULE, frozenset({"v1"})),
}

def _unlisted_entries() -> dict:
    """Entries for not-yet-listed arenas, kept in framework/pass_bars_unlisted.json.

    This module must not name an unlisted arena: the public-mirror manifest drops any file
    that does, and dropping this one broke the published runner, which imports it
    (2026-11-13; framework/tests/test_public_imports_are_published.py). The JSON file is
    withheld from the mirror by the same rule, so the public package reads it as absent.
    """
    import json
    f = Path(__file__).with_name("pass_bars_unlisted.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


_UNLISTED = _unlisted_entries()

#: arena_id -> where its pre-declared pretest criteria live. Pretest runs only.
PRETEST: dict[str, str] = dict(_UNLISTED.get("pretest", {}))

EXPLORATORY_STATUS_PREFIX = "post-hoc exploratory"
#: Bars written for the owner to approve. They do not open the gate until the status changes.
PROPOSED_STATUS_PREFIX = "proposed"

import re as _re

#: The only two status forms a structured block may carry.
STATUS_RE = _re.compile(r"^(proposed|approved) \d{4}-\d{2}-\d{2}\b")


def is_proposed(status) -> bool:
    """A status that is not plainly an approval counts as not approved (fail closed)."""
    s = str(status or "").strip().lower()
    return not s.startswith("approved") or s.startswith(PROPOSED_STATUS_PREFIX)
PRETEST_MARKER = "__pretest"


class PassBarsMissing(ValueError):
    """A task set of this benchmark would be scored without pass bars or an exemption."""


# ---------------------------------------------------------------------------------------
# Structured, machine-checkable bars (d-76daed, 2026-11-12; consult 2026-11-12 bars r1/r2).
#
# A bar is a rule with a UNIT, which fixes what a miss does:
#   instrument       - the arena's own validity (reference answer, shortcuts, key review).
#                      Checked before any player, independent of the roster. A miss stops
#                      the stage.
#   run              - custody of one run file (one record per planned attempt, provenance).
#                      A miss invalidates that run; its failure records are kept.
#   player-reported  - a player's performance (coverage, recall, abstention counts). Reported
#                      with its exact denominator; weak performance never stops the stage.
# Every bar names its denominator and a checker the code can run. A stratum of n <= 6 is
# reported as an exact count k/n, never as a decimal cutoff. A metric with an empty
# denominator is NOT EVALUATED (None), never 1.0 and never 0 (d-660f28).
# ---------------------------------------------------------------------------------------

STRUCTURED_SCHEMA = "pass-bars-v2"
CONSEQUENCE = {
    "instrument": "stop the stage",
    "run": "invalidate the run",
    "player-reported": "report only",
}
RUN_CHECKERS = ("run:completeness", "run:provenance")
FRAMEWORK_METRICS = ("answer_rate",)
SMALL_STRATUM = 6

#: Arenas whose IN-FORCE `pass_bars` block predates the structured format and is prose.
#: Only their top-level block is exempt from validation; anything proposed in them is not.
#: May only shrink (framework/tests/test_pass_bar_rules.py).
LEGACY_PROSE: frozenset[str] = frozenset({
    "citation-claim-fidelity-v1", "code-paper-consistency-v1", "i4r-repro-audit-synthetic-v1",
    "power-review-audit-v1",
    "power-review-code-v1", "power-review-rewrite-v1", "prereg-deviation-fullpaper-v1",
    "stats-extraction-v1",
}) | frozenset(_UNLISTED.get("legacy_prose", ()))

_VALIDITY_FILE = "framework/tests/test_scoring_validity.py"
#: validity check name -> the parametrised test that runs it.
_VALIDITY_TESTS = {
    "oracle": "test_oracle_scores_one_on_every_task",
    "literal": "test_prompt_literal_player_agrees_with_the_key",
    "reference": "test_independent_reference_agrees_with_the_key",
    "multiseed": "test_the_key_holds_on_other_public_seeds",
    "ungraded": "test_every_ungraded_answer_field_is_declared",
    "extra_key": "test_an_unrequested_extra_key_does_not_zero_a_correct_answer",
    "identifier_shortcut": "test_input_identifiers_do_not_predict_the_answer",
    "equivalent": "test_equivalent_answer_scores_the_same",
    "corruption": "test_corruption_lowers_the_score",
    "wrong": "test_wrong_answer_earns_no_credit",
    "trivial": "test_a_trivial_strategy_scores_far_below_a_real_answer",
    "cue": "test_a_single_cue_does_not_solve_the_arena",
}
_PROBE_TABLE = {"equivalent": "EQUIVALENT", "corruption": "CORRUPTIONS", "wrong": "WRONG",
                "trivial": "TRIVIAL", "cue": "CUES"}


def bar_blocks(manifest: dict) -> list[tuple[str, dict]]:
    """Every pass-bar block in an arena.yaml: the top-level one and each nested proposal."""
    bars = manifest.get("pass_bars")
    if not isinstance(bars, dict):
        return []
    out = [("pass_bars", bars)]
    out += [(f"pass_bars.{k}", v) for k, v in bars.items()
            if k.startswith("proposed_") and isinstance(v, dict)]
    return out


def _probe(arena_id: str):
    path = ROOT / "arenas" / arena_id / "validity_probe.py"
    if not path.exists():
        return None
    from framework import validity
    return validity._load_probe(path.parent)


def instrument_node(arena_id: str, checker: str) -> str:
    """The pytest node id an instrument checker runs. Raises ValueError if it names nothing."""
    if checker.startswith("pytest:"):
        node = checker[len("pytest:"):]
        file, _, name = node.partition("::")
        path = ROOT / file
        import re
        func, _, param = name.partition("[")
        text = path.read_text(encoding="utf-8") if name and path.is_file() else ""
        # A collected test: a top-level `def test_...(`, not the words in a comment or string
        # (consult 2026-11-12 pass-bar-rework r1 #9).
        if not func.startswith("test") or not re.search(rf"^def {re.escape(func)}\(", text, re.M):
            raise ValueError(f"checker {checker!r} names no top-level test function")
        # Bound to THIS arena: a test of another arena cannot back its bar.
        if not Path(file).as_posix().startswith(f"arenas/{arena_id}/") and arena_id not in text:
            raise ValueError(f"checker {checker!r}: {file} never names {arena_id}")
        param = param.rstrip("]")
        if param and param not in text:
            raise ValueError(f"checker {checker!r}: parameter id [{param}] appears nowhere in {file}")
        if param and not Path(file).as_posix().startswith(f"arenas/{arena_id}/") and arena_id not in param:
            raise ValueError(f"checker {checker!r}: parameter [{param}] is not {arena_id}'s case")
        return node
    if not checker.startswith("validity:"):
        raise ValueError(f"checker {checker!r} is neither validity:<check> nor pytest:<node>")
    check = checker[len("validity:"):]
    kind, _, name = check.partition(":")
    if kind not in _VALIDITY_TESTS:
        raise ValueError(f"checker {checker!r}: no validity check {kind!r}")
    probe = _probe(arena_id)
    if probe is None:
        raise ValueError(f"checker {checker!r}: {arena_id} has no validity_probe.py")
    if kind in _PROBE_TABLE:
        if name not in (getattr(probe, _PROBE_TABLE[kind], {}) or {}):
            raise ValueError(f"checker {checker!r}: the probe declares no {_PROBE_TABLE[kind]} case {name!r}")
        return f"{_VALIDITY_FILE}::{_VALIDITY_TESTS[kind]}[{arena_id}-{name}]"
    if name:
        raise ValueError(f"checker {checker!r}: {kind} takes no case name")
    return f"{_VALIDITY_FILE}::{_VALIDITY_TESTS[kind]}[{arena_id}]"


def known_instrument_failure(arena_id: str, checker: str) -> str | None:
    """The debt id when an instrument check is a logged, strictly-xfailed defect of the probe."""
    if not checker.startswith("validity:"):
        return None
    probe = _probe(arena_id)
    return (getattr(probe, "KNOWN_DEFECTS", {}) or {}).get(checker[len("validity:"):]) if probe else None


def _arena_metrics(arena_id: str):
    path = ROOT / "arenas" / arena_id / "bar_metrics.py"
    if not path.exists():
        return None
    import importlib.util
    import sys
    name = f"_bar_metrics_{arena_id.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_COND = r"\s*(breakdown\.[\w.]+)\s*(==|!=|>=|<=|>|<)\s*(-?[\d.]+)\s*"
_OPS = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, ">=": lambda a, b: a >= b,
        "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, "<": lambda a, b: a < b}


def _parse_condition(text) -> tuple[str, str, float]:
    import re
    m = re.fullmatch(_COND, str(text))
    if not m:
        raise ValueError(f"condition must read 'breakdown.<field> <op> <number>', got {text!r}")
    return m.group(1), m.group(2), float(m.group(3))


def _metric_problems(arena_id: str, metric) -> list[str]:
    if not isinstance(metric, dict) or len(metric) != 1:
        return [f"metric must be one of framework/mean/share/ratio/arena, got {metric!r}"]
    (kind, arg), = metric.items()
    if kind == "framework":
        return [] if arg in FRAMEWORK_METRICS else [f"metric: no framework metric {arg!r}"]
    if kind == "mean":
        ok = isinstance(arg, str) and (arg.startswith("breakdown.") or arg == "score.primary")
        return [] if ok else [f"metric: mean of {arg!r} (breakdown.<field> or score.primary)"]
    if kind == "share":
        try:
            _parse_condition(arg)
        except ValueError as e:
            return [f"metric: {e}"]
        return []
    if kind == "ratio":
        ok = isinstance(arg, list) and len(arg) == 2 and all(str(a).startswith("breakdown.") for a in arg)
        return [] if ok else [f"metric: ratio needs [breakdown.num, breakdown.den], got {arg!r}"]
    if kind == "arena":
        mod = _arena_metrics(arena_id)
        return [] if mod is not None and callable(getattr(mod, str(arg), None)) else [
            f"metric: arenas/{arena_id}/bar_metrics.py defines no {arg!r}"]
    return [f"metric: unknown kind {kind!r}"]


def _unknown_fields(arena_id: str, metric: dict) -> list[str]:
    """A breakdown field the arena's scorer never writes would read as 'not evaluated' on
    every record, silently. Checked against the scorer source (the field as a string key)."""
    (kind, arg), = metric.items()
    paths = [arg] if kind == "mean" else list(arg) if kind == "ratio" else (
        [_parse_condition(arg)[0]] if kind == "share" else [])
    scorer = ROOT / "arenas" / arena_id / "scorer.py"
    src = scorer.read_text(encoding="utf-8") if scorer.exists() else ""
    return [f"metric field {p!r}: arenas/{arena_id}/scorer.py never writes {p.split('.', 1)[1]!r}"
            for p in paths if p.startswith("breakdown.") and f'"{p.split(".", 1)[1]}"' not in src]


def validate_block(arena_id: str, block: dict) -> list[str]:
    """Every reason this pass-bar block is not machine-checkable; [] when it is."""
    probs: list[str] = []
    if block.get("schema") != STRUCTURED_SCHEMA:
        probs.append(f"schema must be {STRUCTURED_SCHEMA!r} (a structured block)")
    if not STATUS_RE.match(str(block.get("status", ""))):
        # Exact form, so a stray leading space or a reordered phrase cannot read as
        # approval (consult 2026-11-12 pass-bar-rework r1 #11).
        probs.append("status must read 'proposed YYYY-MM-DD ...' or 'approved YYYY-MM-DD ...', "
                     f"got {str(block.get('status', ''))[:60]!r}")
    if not str(block.get("formula_id", "")).strip():
        # run:provenance checks it; without it that check cannot fire (r1 #3).
        probs.append("formula_id is missing: run:provenance must check the scoring formula")
    trials = block.get("trials")
    if trials is not None and not (isinstance(trials, int) and trials >= 1):
        probs.append(f"trials must be a positive integer, got {trials!r}")
    if not block.get("task_set_versions"):
        probs.append("task_set_versions is missing: a block must say which task sets it covers")
    pops = block.get("populations")
    if not isinstance(pops, dict) or not pops or not all(str(v).strip() for v in pops.values()):
        probs.append("populations must name, per split, who is scored")
    bars = block.get("bars")
    if not isinstance(bars, list) or not bars:
        return probs + ["bars must be a non-empty list"]
    seen: set[str] = set()
    for i, bar in enumerate(bars):
        bid = bar.get("id") or f"#{i}"
        where = f"bar {bid}"
        if bid in seen:
            probs.append(f"{where}: id used twice")
        seen.add(bid)
        unit = bar.get("unit")
        if unit not in CONSEQUENCE:
            probs.append(f"{where}: unit must be one of {sorted(CONSEQUENCE)}, got {unit!r}")
            continue
        if bar.get("consequence") != CONSEQUENCE[unit]:
            probs.append(f"{where}: consequence of a {unit} bar is {CONSEQUENCE[unit]!r}, "
                         f"got {bar.get('consequence')!r}")
        for field in ("denominator", "rule"):
            if not str(bar.get(field, "")).strip():
                probs.append(f"{where}: {field} is missing")
        if unit == "instrument":
            checker = str(bar.get("checker", ""))
            try:
                instrument_node(arena_id, checker)
            except ValueError as e:
                probs.append(f"{where}: checker: {e}")
            else:
                if checker.startswith("validity:"):
                    # A probe validates ONE task set (its TASK_SET, else the current one);
                    # it cannot back a bar for another (reference-integrity: probe v1, bars v2).
                    from framework.export_kaggle import current_task_set
                    probed = getattr(_probe(arena_id), "TASK_SET", None) or current_task_set(arena_id)
                    if probed not in (block.get("task_set_versions") or []):
                        probs.append(f"{where}: checker {checker} runs on task set {probed}, which this "
                                     f"block does not cover")
        elif unit == "run":
            if bar.get("checker") not in RUN_CHECKERS:
                probs.append(f"{where}: checker of a run bar must be one of {RUN_CHECKERS}")
        else:
            mp = _metric_problems(arena_id, bar.get("metric"))
            probs += [f"{where}: {p}" for p in mp]
            if not mp:
                probs += [f"{where}: {p}" for p in _unknown_fields(arena_id, bar["metric"])]
        ref = bar.get("reference_point")
        sizes = [int(n) for n in (bar.get("expected_n") or {}).values()]
        if ref is not None:
            if not isinstance(ref, dict) or not ref:
                probs.append(f"{where}: reference_point must be a mapping")
            elif not sizes and "ratio" not in (bar.get("metric") or {}):
                # (An item-pooled ratio's n is known only at run time; evaluate() flags a
                # small n there.)
                # Without expected_n neither the small-stratum rule nor the k_of_n check can
                # fire (r1 #10).
                probs.append(f"{where}: a reference_point needs expected_n (per split) so its "
                             "stratum size is checked")
            elif "k_of_n" in ref:
                k, _, n = str(ref["k_of_n"]).partition("/")
                if not (k.isdigit() and n.isdigit() and 1 <= int(n) and int(k) <= int(n)):
                    probs.append(f"{where}: k_of_n must read 'k/n', got {ref['k_of_n']!r}")
                elif sizes and int(n) not in sizes:
                    probs.append(f"{where}: k_of_n denominator {n} is not an expected_n {sizes}")
            elif sizes and min(sizes) <= SMALL_STRATUM:
                probs.append(f"{where}: a stratum of n <= {SMALL_STRATUM} takes an exact count "
                             f"(reference_point.k_of_n), never a decimal cutoff")
    units = {b.get("unit") for b in bars}
    if "instrument" not in units:
        probs.append("no instrument bar: the arena's own validity must be checked before any player")
    checkers = {b.get("checker") for b in bars if b.get("unit") == "run"}
    for need in RUN_CHECKERS:
        if need not in checkers:
            probs.append(f"no {need.split(':')[1]} bar: every run's custody must be checked")
    return probs


# --- evaluation -------------------------------------------------------------------------

def _get(record: dict, path: str):
    score = record.get("score") or {}
    cur = {**record, "score": score, "breakdown": score.get("breakdown") or {}}
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def errored(record: dict) -> bool:
    """An attempt that produced no scoreable answer (adapter error, schema violation)."""
    score = record.get("score")
    return score is None or bool((score.get("breakdown") or {}).get("error"))


def metric_value(arena_id: str, metric: dict, records: list[dict], envs: dict | None = None,
                 golds: dict | None = None) -> tuple[float, int, float | None]:
    """(k, n, value) for a player metric over one run's records; value is None when n == 0.

    An errored attempt stays in the denominator as a failure: a player cannot raise its
    recall by crashing on the hard tasks - unless the arena's bar_metrics.excluded(gold)
    says the task is outside every denominator (an `unverifiable` key), where an error
    must not add a zero either (consult r1 #7). A record whose field is None (the scorer
    did not evaluate it, e.g. a task with nothing checkable) leaves the denominator, for
    `mean` and `share` alike (r1 #5). `ratio` is item-level (k items of n): an errored
    attempt has no items to count, so crashes are measured by answer_rate, not here (r1 #4)."""
    (kind, arg), = metric.items()
    k, n = 0.0, 0
    excluded = getattr(_arena_metrics(arena_id), "excluded", None)

    def _outside(r):
        return bool(excluded and golds and r.get("task_id") in golds and excluded(golds[r["task_id"]]))
    if kind == "framework":  # answer_rate
        n = len(records)
        k = sum(0 if errored(r) else 1 for r in records)
    elif kind == "mean":
        for r in records:
            if errored(r):
                n += 0 if _outside(r) else 1
                continue
            v = _get(r, arg)
            if v is not None:
                k, n = k + float(v), n + 1
    elif kind == "share":
        path, op, num = _parse_condition(arg)
        for r in records:
            if errored(r):
                n += 0 if _outside(r) else 1
                continue
            v = _get(r, path)
            if v is not None:
                n += 1
                k += 1 if _OPS[op](float(v), num) else 0
    elif kind == "ratio":
        for r in records:
            if errored(r):
                continue
            a, b = _get(r, arg[0]), _get(r, arg[1])
            if a is not None and b is not None:
                k, n = k + float(a), n + int(b)
    elif kind == "arena":
        fn = getattr(_arena_metrics(arena_id), arg)
        for r in records:
            got = fn(r, (envs or {}).get(r.get("task_id")), (golds or {}).get(r.get("task_id")))
            if got is not None:
                k, n = k + got[0], n + got[1]
    else:
        raise ValueError(f"unknown metric kind {kind!r}")
    return k, n, (k / n if n else None)


def run_check(checker: str, records: list[dict], expected_tasks: set[str], task_set: str,
              formula_id: str | None = None, arena_id: str | None = None,
              trials: int | None = None) -> tuple[bool, str]:
    """(met, why) for a run bar over ONE run file (one player's run)."""
    from collections import Counter
    if checker == "run:completeness":
        players = {r.get("player_id") for r in records}
        if len(players) > 1:
            # Two players' 20 records each read as "20 tasks x 2 attempts" and their
            # metrics pooled into one number (consult r1 #8).
            return False, (f"one run file holds one player's run, found {len(players)}: "
                           f"{sorted(map(str, players))[:3]}")
        per = Counter(r.get("task_id") for r in records)
        missing = sorted(expected_tasks - set(per))
        extra = sorted(set(per) - expected_tasks)
        if missing or extra:
            return False, f"missing tasks {missing[:5]}; unexpected tasks {extra[:5]}"
        if len(set(per.values())) != 1:
            return False, f"uneven attempts per task: {dict(Counter(per.values()))}"
        if trials is not None and next(iter(per.values())) != trials:
            return False, f"{next(iter(per.values()))} attempt(s) per task, {trials} requested"
        return True, f"{len(records)} records = {len(per)} tasks x {next(iter(per.values()))} attempt(s)"
    if checker == "run:provenance":
        bad = [r.get("task_id") for r in records
               if not r.get("env_sha") or r.get("task_set_version") != task_set
               or (formula_id and (r.get("instrument") or {}).get("formula_id") != formula_id)
               or (arena_id and r.get("arena_id") != arena_id)]
        want = f"env_sha, task_set_version {task_set}" + (f", formula_id {formula_id}" if formula_id else "")
        return (not bad), (f"{len(bad)} record(s) lack {want}: {bad[:5]}" if bad
                           else f"all {len(records)} records carry {want}")
    raise ValueError(f"unknown run checker {checker!r}")


def _is_benchmark_arena(arena_dir: Path) -> bool:
    try:
        Path(arena_dir).resolve().relative_to((ROOT / "arenas").resolve())
    except ValueError:
        return False
    return True


def _refuse(arena_id: str, version: str, why: str) -> PassBarsMissing:
    return PassBarsMissing(
        f"REFUSING to score {arena_id} task set {version}: {why} Write and commit its pass bars "
        "(arena.yaml `pass_bars`) before any player is scored (owner rule 2026-10-14; "
        "framework/pass_bars.py).")


def evidence_path(arena_id: str, task_set: str) -> Path:
    """Where `--instrument --record` writes the instrument evaluation of one task set."""
    return ROOT / "arenas" / arena_id / "pass_bars_evidence" / f"{task_set}.json"


#: What a recorded instrument evaluation is, said once so no surface overstates it (d-96a9d5).
#: The evidence file is SELF-ATTESTED: it is written by whoever ran
#: `python -m framework.pass_bars <arena> <set> --instrument --record` on their own machine, and
#: the fingerprint proves only that the bars and the code it covers are unchanged since then,
#: not that the run happened or passed. Re-running the instrument is the only independent check.
SELF_ATTESTED = ("self-attested: written by the operator's own instrument run; the fingerprint shows "
                 "the bars and the code it covers are unchanged since, not that the run took place. "
                 "Re-run `python -m framework.pass_bars <arena> <task set> --instrument` to check it.")

#: Framework code every instrument evaluation runs through, whatever the arena (d-96a9d5):
#: a change to how bars are evaluated or to the validity harness makes the evidence stale.
_FRAMEWORK_INSTRUMENT_FILES = ("framework/pass_bars.py", "framework/validity.py")

#: Arena modules whose first-party imports are followed (one level into framework/ and
#: arenas/, to a fixed point among the arena's own sibling modules).
_ARENA_ENTRY_MODULES = ("scorer.py", "generator.py", "validity_probe.py", "bar_metrics.py")


def _first_party_imports(path: Path, arena_dir: Path) -> set[Path]:
    """Files a module imports by a static import statement: `framework.*` / `arenas.*`
    modules under the repository, and sibling modules of the arena (`import _normalize`).
    A module loaded dynamically (importlib) is not seen; that is the documented limit."""
    import ast
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return set()
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names += [node.module] + [f"{node.module}.{a.name}" for a in node.names]
    out: set[Path] = set()
    for name in names:
        parts = name.split(".")
        if parts[0] in ("framework", "arenas"):
            for cand in (ROOT.joinpath(*parts).with_suffix(".py"), ROOT.joinpath(*parts, "__init__.py")):
                if cand.is_file():
                    out.add(cand)
        else:
            cand = arena_dir / f"{parts[0]}.py"
            if cand.is_file():
                out.add(cand)
    return out


def _bars_sha(block: dict) -> str:
    import hashlib
    import json
    # The status is left out: approving the bars must not make their evaluation stale.
    return hashlib.sha256(json.dumps({k: v for k, v in block.items() if k != "status"},
                                     sort_keys=True, default=str).encode()).hexdigest()


def instrument_files(arena_id: str, task_set: str, block: dict) -> list[Path]:
    """Every file the instrument evaluation of this block depends on, sorted."""
    arena_dir = ROOT / "arenas" / arena_id
    files = {arena_dir / n for n in _ARENA_ENTRY_MODULES}
    ts_dir = arena_dir / "task_sets" / task_set
    # Committed files only: a dotfile here is local state (the gitignored `.private_seed`), and hashing it made the
    # evidence differ per checkout and go stale on every seed re-mint (d-989cee).
    files |= {f for f in ts_dir.glob("*") if not f.name.startswith(".")} if ts_dir.is_dir() else set()
    files |= {ROOT / f for f in _FRAMEWORK_INSTRUMENT_FILES}
    for bar in block.get("bars") or []:
        c = str(bar.get("checker", ""))
        if c.startswith("pytest:"):
            files.add(ROOT / c[len("pytest:"):].partition("::")[0])
        elif c.startswith("validity:"):
            files |= {ROOT / "framework" / "validity.py", ROOT / _VALIDITY_FILE}
    # Static imports: framework/arenas modules one level, the arena's siblings to a fixed point.
    todo = [f for f in files if f.suffix == ".py" and f.is_file()]
    seen: set[Path] = set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for dep in _first_party_imports(f, arena_dir):
            if dep not in files:
                files.add(dep)
                if dep.parent == arena_dir:
                    todo.append(dep)
    return sorted(p for p in files if p.is_file())


def _file_sha(f: Path) -> str:
    import hashlib
    return hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def instrument_fingerprint(arena_id: str, task_set: str, block: dict) -> str:
    """Hash of the bars plus every file the instrument depends on (`instrument_files`). Any
    change to the bars, the scorer or a module it imports, the generator, the probe, the
    committed task set, a checker's test file, framework/pass_bars.py or framework/validity.py
    makes recorded evidence stale. Line endings are normalised (checkout-independent)."""
    import hashlib
    h = hashlib.sha256(_bars_sha(block).encode())
    for f in instrument_files(arena_id, task_set, block):
        h.update(f.relative_to(ROOT).as_posix().encode() + b"\0")
        h.update(f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def public_evidence_path(arena_id: str, task_set: str) -> Path:
    """The evidence the public mirror carries (d-8bb2e8): per-file digests of the PUBLISHED
    files only. The private evidence file is never mirrored: its fingerprint covers the
    private seed, and a hash over a short seed plus known public bytes can be brute-forced."""
    return evidence_path(arena_id, task_set).with_name(f"{task_set}.public.json")


def _manifest_file() -> Path:
    return ROOT / "contract" / "public_manifest.txt"


def is_private_checkout() -> bool:
    """The committed public manifest ships only in the private repository."""
    return _manifest_file().is_file()


def _published_paths() -> set[str]:
    lines = _manifest_file().read_text(encoding="utf-8").splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")}


def _public_evidence_problem(arena_id: str, task_set: str, block: dict, cmd: str) -> str | None:
    import json
    path = public_evidence_path(arena_id, task_set)
    if not path.is_file():
        return f"its instrument bars were never evaluated (no {path.as_posix()}; run `{cmd}`)."
    ev = json.loads(path.read_text(encoding="utf-8"))
    if ev.get("bars_sha256") != _bars_sha(block):
        return f"its instrument evaluation is stale: the bars changed since (`{cmd}`)."
    recorded = ev.get("public_files") or {}
    if not recorded:
        return f"its public instrument evidence lists no files, so it certifies nothing (`{cmd}`)."
    present = {f.relative_to(ROOT).as_posix(): f for f in instrument_files(arena_id, task_set, block)}
    changed = sorted(r for r, sha in recorded.items() if r not in present or _file_sha(present[r]) != sha)
    extra = sorted(set(present) - set(recorded))
    if changed or extra:
        return ("its instrument evaluation is stale: "
                f"{len(changed)} recorded file(s) changed or missing {changed[:3]}, "
                f"{len(extra)} file(s) not covered {extra[:3]} (`{cmd}`).")
    return None


def instrument_evidence_problem(arena_id: str, task_set: str, block: dict) -> str | None:
    """None when a recorded instrument evaluation of exactly these bars and this code shows
    every instrument bar PASS; otherwise why the stage may not score.

    In the private repository the whole fingerprint must match. In the public mirror (no
    committed manifest) the public evidence must match every published file it covers; the
    withheld part (private seed, held-out gold) cannot be checked there and is not claimed.
    Either way the evidence is self-attested (SELF_ATTESTED)."""
    import json
    cmd = f"python -m framework.pass_bars {arena_id} {task_set} --instrument --record"
    if is_private_checkout():
        path = evidence_path(arena_id, task_set)
        if not path.is_file():
            return f"its instrument bars were never evaluated (no {path.as_posix()}; run `{cmd}`)."
        ev = json.loads(path.read_text(encoding="utf-8"))
        if ev.get("fingerprint") != instrument_fingerprint(arena_id, task_set, block):
            return f"its instrument evaluation is stale: the bars or the code they test changed since (`{cmd}`)."
    else:
        why = _public_evidence_problem(arena_id, task_set, block, cmd)
        if why:
            return why
        ev = json.loads(public_evidence_path(arena_id, task_set).read_text(encoding="utf-8"))
    want = {b["id"] for b in block["bars"] if b.get("unit") == "instrument"}
    passed = {r["bar"] for r in ev.get("rows", []) if r.get("verdict") == "PASS"}
    if want - passed:
        return f"instrument bar(s) not met: {sorted(want - passed)} - the stage stops (ask the owner)."
    return None


def record_instrument_evidence(arena_id: str, task_set: str, block: dict, rows: list[dict]) -> Path:
    """Write the private evidence and, in the private repository, its public companion."""
    import datetime
    import json
    path = evidence_path(arena_id, task_set)
    path.parent.mkdir(parents=True, exist_ok=True)
    when = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    kept = [r for r in rows if r.get("unit") == "instrument"]
    path.write_text(json.dumps({
        "arena_id": arena_id, "task_set": task_set, "evaluated": when,
        "attestation": SELF_ATTESTED,
        "fingerprint": instrument_fingerprint(arena_id, task_set, block),
        "rows": kept,
    }, indent=2) + "\n", encoding="utf-8")
    if is_private_checkout():
        published = _published_paths()
        files = {f.relative_to(ROOT).as_posix(): f for f in instrument_files(arena_id, task_set, block)}
        public = {r: _file_sha(f) for r, f in files.items() if r in published}
        public_evidence_path(arena_id, task_set).write_text(json.dumps({
            "arena_id": arena_id, "task_set": task_set, "evaluated": when,
            "attestation": SELF_ATTESTED,
            "bars_sha256": _bars_sha(block),
            "public_files": dict(sorted(public.items())),
            "withheld_file_count": len(files) - len(public),
            "rows": kept,
        }, indent=2) + "\n", encoding="utf-8")
    return path


def check(arena_id: str, manifest: dict, arena_dir: Path, task_set_version: str,
          output_path: Path | None = None) -> None:
    """Raise PassBarsMissing unless this task set may be scored. Throwaway arenas outside the
    repository's arenas/ (test fixtures) are not benchmark arenas and are not checked."""
    if not _is_benchmark_arena(arena_dir):
        return
    bars = manifest.get("pass_bars")
    if bars and not isinstance(bars, dict):
        raise _refuse(arena_id, task_set_version, "its pass_bars is not a block of bars.")
    if bars:
        # Bars for a newer task set, awaiting the owner, sit beside the in-force block as
        # `proposed_<version>` so the in-force bars never silently cover a set they were not
        # written for (stats-extraction v7, 2026-11-12). Checked FIRST: an unscoped in-force
        # block must not shadow it (consult 2026-11-12 #7).
        nested = bars.get(f"proposed_{task_set_version}")
        if isinstance(nested, dict):
            status = str(nested.get("status", ""))
            raise _refuse(arena_id, task_set_version,
                          f"its pass_bars are only proposed ({status[:80]!r}), not yet approved."
                          if status.lower().startswith(PROPOSED_STATUS_PREFIX) else
                          f"its bars sit in pass_bars.proposed_{task_set_version}; approved bars "
                          "must be moved into force (the top-level block) first.")
        scope = bars.get("task_set_versions")
        if not scope or task_set_version in scope:
            status = str(bars.get("status", ""))
            structured = bars.get("schema") == STRUCTURED_SCHEMA
            if (is_proposed(status) if structured else status.lower().startswith(PROPOSED_STATUS_PREFIX)):
                raise _refuse(arena_id, task_set_version,
                              f"its pass_bars are only proposed ({status[:80]!r}), not yet approved.")
            if arena_id not in LEGACY_PROSE:
                # d-76daed: a bar nobody can check is not a bar. Only the shrink-only
                # legacy list may keep prose in force.
                probs = validate_block(arena_id, bars)
                if probs:
                    raise _refuse(arena_id, task_set_version, "its pass_bars are not structured, "
                                  f"machine-checkable bars ({'; '.join(probs[:3])}).")
                # "An instrument miss stops the stage" must be enforced where players are
                # scored, not only by a CLI nobody has to run (consult r1 #1): the instrument
                # bars must have been evaluated, all PASS, on exactly these bars and this code.
                why = instrument_evidence_problem(arena_id, task_set_version, bars)
                if why:
                    raise _refuse(arena_id, task_set_version, why)
            return
    if arena_id in EXEMPT:
        why, versions = EXEMPT[arena_id]
        if task_set_version in versions:
            block = manifest.get("pass_bars_exploratory") or {}
            if str(block.get("status", "")).startswith(EXPLORATORY_STATUS_PREFIX):
                return
            raise PassBarsMissing(
                f"{arena_id} is exempt from pre-declared pass bars ({why}) but its arena.yaml "
                f"has no pass_bars_exploratory block labelled '{EXPLORATORY_STATUS_PREFIX}'.")
    if arena_id in PRETEST and output_path is not None and PRETEST_MARKER in Path(output_path).name:
        block = manifest.get("pass_bars_pretest") or {}
        if block.get("source") == PRETEST[arena_id] and block.get("criteria"):
            return
        raise PassBarsMissing(
            f"{arena_id} pretest needs the pass_bars_pretest block transcribing the criteria "
            f"in {PRETEST[arena_id]}.")
    if bars:
        raise _refuse(arena_id, task_set_version, "its pass_bars cover only "
                      f"{list(bars.get('task_set_versions'))}.")
    raise _refuse(arena_id, task_set_version, "arena.yaml declares no pass_bars.")


# --- the evaluator: python -m framework.pass_bars <arena> <task set> [run files ...] ----

def block_for(manifest: dict, task_set: str) -> dict | None:
    """The structured block that covers this task set (a nested proposal first)."""
    for _, block in reversed(bar_blocks(manifest)):
        if task_set in (block.get("task_set_versions") or []) and block.get("schema") == STRUCTURED_SCHEMA:
            return block
    return None


def _split_tasks(arena_id: str, task_set: str, split: str) -> tuple[dict, dict, str]:
    """({task_id: env}, {task_id: gold}, note) for one split; note says why something is missing."""
    import inspect

    from framework import audit, runner
    arena_dir = ROOT / "arenas" / arena_id
    seed, kind, detail = audit._split_seed(arena_dir, task_set, split)
    if seed is None:
        return {}, {}, detail
    gen = runner._import_arena_module(arena_dir, "generator")
    params = inspect.signature(gen.generate).parameters
    kwargs = {"seed": seed, **({"split": split} if "split" in params else {})}
    from framework.holdout import HELD_OUT
    want = "public" if split == "revealed" else HELD_OUT
    envs = {e["task_id"]: e for e in gen.generate(task_set, **kwargs)
            if "split" in params or e.get("visibility") in (None, want)}
    golds, note = {}, ""
    for tid in envs:
        try:
            golds[tid] = gen.ground_truth(tid)
        except Exception as e:  # held-out gold may live outside this machine
            note = f"gold unavailable ({type(e).__name__}); gold-based metrics read None"
    return envs, golds, note


def evaluate(arena_id: str, task_set: str, run_files: list[Path], run_instrument: bool = False,
             record: bool = False) -> list[dict]:
    """One row per (bar, run file) - or per bar for instrument bars."""
    import json

    from framework.discovery import load_arena
    manifest = load_arena(ROOT / "arenas" / arena_id)["manifest"]
    block = block_for(manifest, task_set)
    if block is None:
        raise PassBarsMissing(f"{arena_id} has no structured pass-bar block for task set {task_set}")
    probs = validate_block(arena_id, block)
    if probs:
        raise PassBarsMissing(f"{arena_id} {task_set}: the block does not validate: {probs}")
    rows: list[dict] = []
    nodes = {}
    for bar in block["bars"]:
        if bar["unit"] != "instrument":
            continue
        debt = known_instrument_failure(arena_id, bar["checker"])
        if debt:
            rows.append({"bar": bar["id"], "unit": "instrument", "verdict": "FAIL", "detail": f"known defect {debt}"})
        else:
            nodes[bar["id"]] = instrument_node(arena_id, bar["checker"])
    if nodes and run_instrument:
        import subprocess
        import sys
        for bid, node in nodes.items():
            res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", node],
                                 cwd=ROOT, capture_output=True, text=True)
            ok = res.returncode == 0 and " passed" in res.stdout
            rows.append({"bar": bid, "unit": "instrument", "verdict": "PASS" if ok else "FAIL",
                         "detail": node if ok else (res.stdout.strip().splitlines() or ["no output"])[-1]})
    else:
        rows += [{"bar": bid, "unit": "instrument", "verdict": "NOT RUN", "detail": f"--instrument runs {node}"}
                 for bid, node in nodes.items()]
    cache: dict[str, tuple] = {}
    for path in run_files:
        records = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
        splits = {r.get("split", "revealed") for r in records} or {"revealed"}
        if len(splits) != 1:
            rows.append({"bar": "run file", "file": str(path), "verdict": "FAIL",
                         "detail": f"one run file holds one split, found {sorted(splits)}"})
            continue
        split = splits.pop()
        if split not in cache:
            cache[split] = _split_tasks(arena_id, task_set, split)
        envs, golds, note = cache[split]
        for bar in block["bars"]:
            if bar["unit"] == "run":
                if not envs:
                    rows.append({"bar": bar["id"], "unit": "run", "file": str(path), "verdict": "NOT EVALUATED",
                                 "detail": f"the {split} task list is not available here: {note}"})
                    continue
                ok, why = run_check(bar["checker"], records, set(envs), task_set,
                                    formula_id=block.get("formula_id"), arena_id=arena_id,
                                    trials=block.get("trials"))
                rows.append({"bar": bar["id"], "unit": "run", "file": str(path),
                             "verdict": "PASS" if ok else "FAIL", "detail": why})
            elif bar["unit"] == "player-reported":
                k, n, value = metric_value(arena_id, bar["metric"], records, envs, golds)
                rows.append({"bar": bar["id"], "unit": "player-reported", "file": str(path), "k": k, "n": n,
                             "value": value, "verdict": "REPORTED" if n else "NOT EVALUATED",
                             "detail": (note if n == 0 and note else "") or bar.get("denominator", "")})
                if 0 < n <= SMALL_STRATUM and "value" in (bar.get("reference_point") or {}):
                    rows[-1]["detail"] += f" | n={n} <= {SMALL_STRATUM}: read as {k:g}/{n}, not against the decimal"
    if record:
        if not run_instrument:
            raise ValueError("--record needs --instrument: only an instrument evaluation is recorded")
        record_instrument_evidence(arena_id, task_set, block, rows)
    for r in rows:
        r["block_status"] = str(block.get("status", ""))
    return rows


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m framework.pass_bars",
                                 description="Evaluate an arena's structured pass bars (d-76daed).")
    ap.add_argument("arena")
    ap.add_argument("task_set")
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--instrument", action="store_true", help="run the instrument bars' tests now")
    ap.add_argument("--record", action="store_true",
                    help="with --instrument: write arenas/<id>/pass_bars_evidence/<task set>.json, "
                         "which the runner requires before it scores an approved block")
    a = ap.parse_args(argv)
    rows = evaluate(a.arena, a.task_set, a.runs, run_instrument=a.instrument, record=a.record)
    if rows:
        print(f"bars: {rows[0]['block_status']}")
    for r in rows:
        val = "" if "value" not in r else (" NOT EVALUATED (n=0)" if r["value"] is None else
                                           f" {r['k']:g}/{r['n']} = {r['value']:.4f}")
        where = f" [{Path(r['file']).name}]" if r.get("file") else ""
        print(f"{r['verdict']:<14} {r.get('unit', ''):<16} {r['bar']}{where}{val}  {r['detail']}")
    stop = [r for r in rows if r["verdict"] == "FAIL" and r.get("unit") == "instrument"]
    invalid = [r for r in rows if r["verdict"] == "FAIL" and r.get("unit") != "instrument"]
    print(f"\n{len(stop)} instrument bar(s) failed (stage stops); {len(invalid)} run bar(s) failed "
          f"(those runs are invalid); player bars are reported only.")
    # Exit 0 only when every requested bar was actually evaluated (r1 #2): instrument bars
    # count when --instrument was given, run bars when run files were.
    unchecked = [r for r in rows if r["verdict"] in ("NOT RUN", "NOT EVALUATED")
                 and (r.get("unit") == "run" or (r.get("unit") == "instrument" and a.instrument))]
    nothing = not any(r["verdict"] in ("PASS", "FAIL") for r in rows)
    if unchecked or nothing:
        print(f"{len(unchecked)} requested bar(s) could not be evaluated"
              + ("; no bar was evaluated at all" if nothing else "") + " - this is not a pass.")
    return 2 if stop else 1 if invalid else 3 if (unchecked or nothing) else 0


if __name__ == "__main__":
    raise SystemExit(main())
