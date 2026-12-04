"""K1 class gate: a trivial answer must not score like a real one (d-2c78b8 trivial-strategy part, d-c011d5).

Mechanism: a scorer that returns a high score when the answer, or the key, has nothing in it
(`else 1.0`, a missing component skipped instead of counted) rewards a player for saying nothing.
The consult of 2026-11-16 found ~20 such sites by reading; this gate finds them by running.

For every arena, on its current task set's REVEALED (public) split, the probe scores:
  * the degenerate answers  null, "", a garbage object, and {} -- each scores 0 if the output
    schema rejects it (the runner never passes a rejected answer to the scorer), else it is scored;
  * schema-synthesised trivial strategies: the minimal schema-valid answer with every list empty
    ("abstain" / "never-flag" / "empty"), and the minimal answer with one item whose every enum or
    boolean is held at one constant value ("always-<value>": always-ok, always-flag, ...), for each
    value. Only answers the output schema ACCEPTS are kept, since only those reach a scorer.
Each strategy's mean primary over the split must stay below the arena's floor
(`framework/contract/trivial_answer_floor.yaml`), unless the YAML allowlists it with a reason
(a true-negative empty answer IS correct on some tasks) or lists it as a known failure with the
debt id that will fix it. Nothing passes silently: an arena whose probe cannot load FAILS, an arena
with no result FAILS, a known failure that now passes FAILS (remove the entry), and an entry naming
an arena or strategy that does not exist FAILS.

LIMITATION, stated so the gate is not read as more than it is: strategies are synthesised from the
output schema, not from each task's input, so a per-item echo strategy ("one 'consistent' verdict
for every row the input lists") is NOT probed; this is a PARTIAL gate for that member of the class.
"""
from __future__ import annotations

import copy
import json
import re
import statistics
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "framework" / "contract" / "trivial_answer_floor.yaml"

DEGENERATE = {"null": None, "empty-string": "", "garbage": {"zzz_garbage": "☃" * 3}, "empty-object": {}}
MAX_ENUM_VARIANTS = 40


# --------------------------------------------------------------------------- schema synthesis

def _resolve(node, root):
    seen = 0
    while isinstance(node, dict) and "$ref" in node and seen < 20:
        ref = node["$ref"]
        if not ref.startswith("#/"):
            return {}
        cur = root
        for part in ref[2:].split("/"):
            cur = cur.get(part.replace("~1", "/").replace("~0", "~"), {}) if isinstance(cur, dict) else {}
        node = {**cur, **{k: v for k, v in node.items() if k != "$ref"}}
        seen += 1
    return node if isinstance(node, dict) else {}


def _type(node):
    t = node.get("type")
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        return non_null[0] if non_null else "null"
    if t:
        return t
    if "properties" in node or "required" in node:
        return "object"
    if "items" in node:
        return "array"
    if "enum" in node:
        v = node["enum"][0]
        return {str: "string", bool: "boolean", int: "integer", float: "number", type(None): "null"}.get(type(v), "string")
    if "const" in node:
        return {str: "string", bool: "boolean", int: "integer", float: "number"}.get(type(node["const"]), "string")
    return None


def _minimal(node, root, *, constants: dict, fill_arrays: bool, depth: int = 0):
    """A minimal instance. `constants` maps 'enum'/'boolean' to the value to hold every such field at
    (None = first allowed); `fill_arrays` gives every array one item (else minItems items)."""
    node = _resolve(node, root)
    if depth > 12:
        return None
    for key in ("oneOf", "anyOf"):
        if key in node and node[key]:
            alts = node[key]
            pick = _resolve(alts[min(constants.get("branch", 0), len(alts) - 1)], root)
            rest = {k: v for k, v in node.items() if k != key}
            if rest.get("type") or rest.get("properties"):
                # A branch beside the node's own keywords narrows it (e.g. anyOf required[]):
                # merge, keeping both required lists.
                merged = {**rest, **{k: v for k, v in pick.items() if k != "required"}}
                merged["required"] = list(dict.fromkeys([*(rest.get("required") or []),
                                                         *(pick.get("required") or [])]))
                return _minimal(merged, root, constants=constants, fill_arrays=fill_arrays, depth=depth + 1)
            return _minimal(pick, root, constants=constants, fill_arrays=fill_arrays, depth=depth + 1)
    if "allOf" in node:
        merged = {}
        for part in node["allOf"]:
            merged.update(_resolve(part, root))
        merged.update({k: v for k, v in node.items() if k != "allOf"})
        node = merged
    if "const" in node:
        return node["const"]
    if "enum" in node:
        want = constants.get("enum")
        return want if want in node["enum"] else node["enum"][0]
    t = _type(node)
    if t == "object":
        out = {}
        props = node.get("properties") or {}
        for k in node.get("required") or []:
            out[k] = _minimal(props.get(k, {}), root, constants=constants, fill_arrays=fill_arrays, depth=depth + 1)
        return out
    if t == "array":
        n = max(int(node.get("minItems") or 0), 1 if fill_arrays else 0)
        item = node.get("items") or {}
        return [_minimal(item, root, constants=constants, fill_arrays=fill_arrays, depth=depth + 1) for _ in range(n)]
    if t == "string":
        return "x" * int(node.get("minLength") or 0)
    if t in ("number", "integer"):
        if "minimum" in node:
            return node["minimum"]
        if "exclusiveMinimum" in node:
            return node["exclusiveMinimum"] + 1
        return 0
    if t == "boolean":
        b = constants.get("boolean")
        return bool(b) if b is not None else False
    if t == "null":
        return None
    return None


def _enum_values(node, root, acc: set, depth: int = 0):
    node = _resolve(node, root)
    if depth > 12 or not isinstance(node, dict):
        return
    if "enum" in node:
        acc.update(v for v in node["enum"] if isinstance(v, (str, int, float, bool)) or v is None)
    for key in ("oneOf", "anyOf", "allOf"):
        for part in node.get(key) or []:
            _enum_values(part, root, acc, depth + 1)
    for p in (node.get("properties") or {}).values():
        _enum_values(p, root, acc, depth + 1)
    if isinstance(node.get("items"), dict):
        _enum_values(node["items"], root, acc, depth + 1)


def strategies(schema: dict, validator=None) -> dict[str, object]:
    """name -> answer, for the degenerate answers and every schema-synthesised trivial strategy.

    With a validator, each synthesised strategy is tried under the first few anyOf/oneOf branch
    choices and the first schema-valid one is kept (else branch 0, which the probe scores 0)."""
    out = dict(DEGENERATE)
    specs = {"abstain-empty-lists": ({}, False)}
    vals: set = set()
    _enum_values(schema, schema, vals)
    for v in sorted(vals, key=lambda x: (str(type(x)), str(x)))[:MAX_ENUM_VARIANTS]:
        specs[f"always-{v}"] = ({"enum": v}, True)
    for b in (True, False):
        specs[f"always-bool-{str(b).lower()}"] = ({"boolean": b}, True)
    for name, (consts, fill) in specs.items():
        chosen = None
        for branch in range(4):
            cand = _minimal(schema, schema, constants={**consts, "branch": branch}, fill_arrays=fill)
            if chosen is None:
                chosen = cand
            if validator is None:
                break
            if not list(validator.iter_errors(cand)):
                chosen = cand
                break
        out[name] = chosen
    return out


# --------------------------------------------------------------------------- probe

def probe_arena(arena_id: str, *, repo: Path = REPO, task_set: str | None = None) -> dict:
    """{'task_set', 'n_tasks', 'strategies': {name: {'valid': bool, 'mean': float, 'max': float}}}.
    Raises on any load failure (the gate turns that into a FAIL, never a skip)."""
    from jsonschema import Draft202012Validator

    from framework import runner
    from framework.discovery import load_arena, output_schema_path_for, resolve_task_set_version

    arena_dir = repo / "arenas" / arena_id
    arena = load_arena(arena_dir)
    ts = task_set or resolve_task_set_version(arena["manifest"])
    gen = runner._import_arena_module(arena_dir, "generator")
    scorer = runner._import_arena_module(arena_dir, "scorer")
    schema = json.loads(output_schema_path_for(arena, ts).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    from framework.rescore import revealed_envelopes, revealed_seed
    seed = revealed_seed(arena["manifest"], arena_dir, ts)
    try:
        envs = [e for e in revealed_envelopes(gen, ts, seed) if e.get("visibility") == "public"]
    except ValueError as exc:
        if "no 'revealed' split" not in str(exc):
            raise
        return {"task_set": ts, "no_public_tasks": str(exc)}
    if not envs:
        return {"task_set": ts, "no_public_tasks": "the revealed split generated no public task"}
    gold = {e["task_id"]: gen.ground_truth(e["task_id"]) for e in envs}
    result = {"task_set": ts, "n_tasks": len(envs), "strategies": {}}
    result["strategies"] = _score_strategies(strategies(schema, validator), validator, scorer, envs, gold)
    return result


def _score_strategies(answers: dict, validator, scorer, envs: list, gold: dict) -> dict:
    """{name: {'valid', 'mean', 'max', 'n_full', 'raised', 'unmeasured', 'excluded', 'scores',
    'task_ids'}} for each constant answer over the tasks. A task the scorer excludes by design for
    every player (primary None with ``breakdown.excluded``) leaves the mean, as on the board
    (framework/leaderboard.py); it was counted 0.0 and unmeasured before 2026-11-29."""
    from framework.scoring import dispatch
    out = {}
    for name, answer in answers.items():
        valid = not list(validator.iter_errors(answer))
        scores, ids = [], []
        errors = 0
        unmeasured = 0   # raised, errored, or no numeric primary: the task was not measured (consult r3)
        excluded = 0
        for e in envs:
            if not valid:
                scores.append(0.0)       # the runner records a schema violation at 0.0
                ids.append(e["task_id"])
                continue
            try:
                s = dispatch.score_task(scorer, copy.deepcopy(answer), copy.deepcopy(gold[e["task_id"]]),
                                        copy.deepcopy(e), validator=validator)
                p = (s or {}).get("primary")
                bd = (s or {}).get("breakdown")
                if p is None and isinstance(bd, dict) and bd.get("excluded") is True and "error" not in bd:
                    excluded += 1
                    continue
                if isinstance(bd, dict) and "error" in bd:
                    p = None             # an errored record is excluded from a mean, never credited
            except Exception:  # noqa: BLE001 -- a scorer that raises scores the answer 0.0 in the runner
                p, errors = None, errors + 1
            if not isinstance(p, (int, float)) or isinstance(p, bool):
                unmeasured += 1
                p = 0.0
            scores.append(float(p))
            ids.append(e["task_id"])
        out[name] = {"valid": valid, "mean": statistics.mean(scores) if scores else None,
                     "max": max(scores) if scores else None,
                     "n_full": sum(1 for x in scores if x >= 0.999), "raised": errors,
                     "unmeasured": unmeasured, "excluded": excluded,
                     # per task, in envs order: the attack library clusters a standard error on them
                     "scores": scores, "task_ids": ids}
    return out


def all_arenas(repo: Path = REPO) -> list[str]:
    return sorted(p.parent.name for p in (repo / "arenas").glob("*/arena.yaml"))


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


# --------------------------------------------------------------------------- evaluate

def evaluate(arenas: list[str], results: dict, config: dict) -> tuple[list[str], list[str]]:
    """(failures, notes). `results[arena]` is a probe result or {'load_error': str}."""
    failures, notes = [], []
    default = float(config.get("default_floor", 0.5))
    per = config.get("arenas") or {}
    for a in per:
        if a not in arenas:
            failures.append(f"{a}: listed in trivial_answer_floor.yaml but no such arena (stale entry)")
    for a in arenas:
        res = results.get(a)
        if res is None:
            failures.append(f"{a}: declared but no probe result (a gate must not pass on nothing)")
            continue
        if "load_error" in res:
            failures.append(f"{a}: the probe could not load the arena ({res['load_error']})")
            continue
        cfg = per.get(a) or {}
        if "no_public_tasks" in res:
            # Every task is a held-out real paper: nothing public to probe. Declared, never assumed.
            if not str(cfg.get("no_public_tasks") or "").strip():
                failures.append(f"{a}: no public task to probe ({res['no_public_tasks']}); declare "
                                "no_public_tasks with the reason and the debt id that covers its scorer")
            else:
                notes.append(f"{a}: NOT PROBED, no public tasks ({cfg['no_public_tasks']})")
            continue
        if cfg.get("no_public_tasks"):
            failures.append(f"{a}: declared no_public_tasks but the probe found public tasks (stale)")
        strat = res.get("strategies") or {}
        if not any(v["valid"] for v in strat.values()):
            failures.append(f"{a}: no synthesised strategy is schema-valid, so nothing was probed")
        floor = float(cfg.get("floor", default))
        if "floor" in cfg and not cfg.get("floor_reason"):
            failures.append(f"{a}: a per-arena floor needs floor_reason")
        allow = cfg.get("allow") or {}
        known = cfg.get("known_failing") or {}
        for name, why in {**allow, **known}.items():
            if name not in strat:
                failures.append(f"{a}: entry for strategy {name!r}, which the probe does not produce (stale)")
            if not str(why or "").strip():
                failures.append(f"{a}: entry for {name!r} has no reason / debt id")
        for name, why in known.items():
            if not re.search(r"\bd-[0-9a-f]{6}\b|\bNEW\b", str(why or "")):
                failures.append(f"{a}: known_failing {name!r} must name its debt id (d-xxxxxx) or NEW")
        for name, v in sorted(strat.items()):
            if v.get("mean") is None:
                # every task excluded by design for every player: nothing to compare with the floor
                notes.append(f"{a}: {name}: every task is excluded by the scorer, no floor measured")
                continue
            # A strategy the scorer could not score is NOT a low score (debt-100 consult r2, sol 12):
            # a scorer that raises on every task gives mean 0 and would pass the floor having
            # measured nothing. Fail unless declared; some raises on some tasks are a note.
            # "Unmeasured" = raised, returned breakdown.error, or returned no numeric primary.
            unm = int(v.get("unmeasured", v.get("raised")) or 0)
            if v.get("valid") and unm:
                n = (res.get("n_tasks") or 0) - int(v.get("excluded") or 0)  # measured-or-not tasks
                if unm >= n:
                    if name in known:
                        # Declared: say so, and skip the "now under the floor, remove the entry" check,
                        # whose mean of 0 here is not a measurement.
                        notes.append(f"{a}: {name}: scorer measured none of {n} tasks KNOWN ({known[name]})")
                    else:
                        failures.append(f"{a}: the scorer measured none of the {n} tasks for trivial strategy "
                                        f"{name} (raised, errored or no numeric primary), so the floor measured "
                                        "nothing; fix the scorer or declare it in known_failing with its debt id")
                    continue
                notes.append(f"{a}: {name}: scorer did not measure {unm}/{n} tasks (counted 0.0)")
            over = v["mean"] >= floor
            if name in known:
                if over:
                    notes.append(f"{a}: {name} mean {v['mean']:.3f} >= floor {floor} KNOWN ({known[name]})")
                else:
                    failures.append(f"{a}: {name} is listed known_failing but now scores {v['mean']:.3f} < "
                                    f"{floor}: remove the entry")
            elif over:
                if name in allow:
                    notes.append(f"{a}: {name} mean {v['mean']:.3f} >= floor {floor} ALLOWED ({allow[name]})")
                else:
                    failures.append(f"{a}: trivial strategy {name} scores mean {v['mean']:.3f} (max "
                                     f"{v['max']:.3f}, {v['n_full']}/{res['n_tasks']} tasks full marks) >= "
                                     f"floor {floor}")
    return failures, notes
