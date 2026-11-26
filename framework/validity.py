"""Scoring validity: does an arena's scorer reward exactly what its prompt asks?

Every check before 2026-11-07 asked whether two copies of a scorer agree (site vs
Kaggle bundle, stored record vs replay). None asked whether the score is right.
A round-3 consult then found the stats-extraction prompt stating a rule its own
answer key contradicts, and an audit of the other arenas found the same family of
defects in every one (debt d-666590). This module is the standing form of that
audit, run per arena from `framework/tests/test_scoring_validity.py`.

An arena opts in with `arenas/<id>/validity_probe.py`, which declares:

- ``oracle(env, gold) -> dict``  a perfect answer in the PROMPT's format.
- ``literal(env) -> dict``       optional: a player that applies the prompt's
                                 checkable rules mechanically and nothing else.
- ``EQUIVALENT``  {name: fn(answer, env, gold) -> dict | None}: rewrites a careful
                  reader would call the same answer (formats the prompt allows,
                  order, optional keys). Each must score exactly what the oracle
                  scores. Return None to skip a task the rewrite does not touch.
- ``CORRUPTIONS`` {name: fn(answer, env, gold) -> dict | None}: one field the
                  prompt asks for made wrong. Each must lower the mean score;
                  together they prove the probe can see a defect (two-sided).
- ``WRONG``       {name: fn(answer, env, gold) -> dict | None}: an answer that is
                  wrong on the merits (e.g. a factor-of-2 conversion error). Each
                  must score at most ``WRONG_CEILING`` (default 0.1) on every task.
- ``WRONG_CEILINGS`` {name: ceiling}: a per-case ceiling, for a wrong answer whose
                  lowest honest score is arithmetic rather than zero (e.g. F1 of a
                  flag-everything answer); each entry says why in a comment.
- ``KNOWN_DEFECTS`` {check name: debt id}: a check that fails today because of a
                  logged defect. The test marks it xfail(strict), so fixing the
                  defect forces the entry's removal.
- ``UNGRADED``    {field path: reason}: every answer field the score ignores, with
                  why (by design, e.g. confidence reported only as a Brier column,
                  or the debt id that will grade it). Paths collapse list indices
                  to ``[]`` ("records.[].confidence"). Found by perturbing each
                  field of the oracle answer alone, plus every schema property the
                  oracle leaves out; an undeclared ungraded field fails, and so does
                  a declared one that turns out to be graded (2026-11-08).
- ``TRIVIAL``     {name: fn(env) -> dict}: a strategy that never works the task (a
                  constant verdict, flag everything, echo the input). Each must
                  score at most ``TRIVIAL_CEILING`` (default 0.6) on the mean. It
                  gets the env only, never the gold. Required for Kaggle arenas.

- ``CUES``        {name: fn(env) -> dict}: the cheapest program a reader could write for
                  the task, using one cue from the input (the mean p-value, a keyword).
                  Each must score at most ``CUE_CEILING`` (default 0.75) over public seeds
                  0-25: an arena that one cue solves measures the cue, not the check.
- identifier shortcut (no declaration): copying the oracle answer of a task with the
  same input identifiers (ids, labels; the seed removed) from public seeds 1-12 must
  score at most ``TRIVIAL_CEILING`` on seeds 13-25. Found z-curve's study_set_id, which
  names the tier that fixes the label (tier-3 consult 2026-11-08, d-46af57).

Revealed split only: the probe never generates the private split.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from framework.paths import arenas_root

PROBE_FILE = "validity_probe.py"


@dataclass
class ArenaFixture:
    arena_id: str
    task_set: str
    envs: list[dict]
    gold: dict[str, dict]
    score: Callable[[dict, dict, str], dict]
    probe: object
    _oracle_scores: dict[str, float] = field(default_factory=dict)

    def run(self, answer_of: Callable[[dict, dict], dict | None]) -> dict[str, float]:
        """Score answer_of(env, gold) on every task it returns an answer for."""
        out = {}
        for env in self.envs:
            g = self.gold[env["task_id"]]
            ans = answer_of(env, g)
            if ans is None:
                continue
            text = ans if isinstance(ans, str) else json.dumps(ans)
            out[env["task_id"]] = float(self.score(env, g, text)["primary"])
        return out

    def oracle_scores(self) -> dict[str, float]:
        if not self._oracle_scores:
            self._oracle_scores = self.run(lambda e, g: self.probe.oracle(e, g))
        return self._oracle_scores

    def rewritten(self, fn) -> Callable[[dict, dict], dict | None]:
        def answer_of(env, g):
            return fn(copy.deepcopy(self.probe.oracle(env, g)), env, g)
        return answer_of


def probe_arenas() -> list[str]:
    return sorted(p.parent.name for p in arenas_root().glob(f"*/{PROBE_FILE}"))


def _load_probe(arena_dir: Path):
    path = arena_dir / PROBE_FILE
    spec = importlib.util.spec_from_file_location(f"validity_probe_{arena_dir.name.replace('-', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load(arena_id: str, task_set: str | None = None, seed: int | None = None) -> ArenaFixture:
    """The revealed split at the arena's revealed seed, or at ``seed`` (another public
    draw from the same generator -- never the private seed, never the private split)."""
    from framework import kaggle_replay, runner
    from framework.discovery import load_arena, resolve_task_set_version

    arena_dir = arenas_root() / arena_id
    probe = _load_probe(arena_dir)
    arena = load_arena(arena_dir)
    ts = task_set or getattr(probe, "TASK_SET", None) or resolve_task_set_version(arena["manifest"])
    gen = runner._import_arena_module(arena_dir, "generator")
    from framework import rescore  # one seed rule for every reader (debt-100 consult r2, K13)
    if seed is None:
        seed = rescore.revealed_seed(arena["manifest"], arena_dir, ts)
    envs = rescore.revealed_envelopes(gen, ts, seed)
    if not envs:
        raise AssertionError(f"{arena_id} {ts}: the generator produced no revealed tasks - the probe is broken")
    gold = {e["task_id"]: gen.ground_truth(e["task_id"]) for e in envs}
    return ArenaFixture(arena_id, ts, envs, gold, kaggle_replay._site_scorer(arena_id, ts), probe)


def mean(scores: dict[str, float]) -> float:
    return statistics.mean(scores.values()) if scores else float("nan")


def _leaves(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, path + (i,))
    else:
        yield path, o


def _norm(path) -> str:
    return ".".join("[]" if isinstance(p, int) else str(p) for p in path)


def _perturb(v):
    """A different value of the same type, kept inside a [0, 1] bound and changing the
    digits of a numeric string (a suffix alone leaves the number a lenient reader
    extracts unchanged)."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, int) and not (0 <= v <= 1):
        return int(v * 1.5) + 1  # an integer stays an integer, or the format check rejects it
    if isinstance(v, (int, float)):
        if 0 <= v <= 1:
            return v * 0.5 if v > 0.5 else v + 0.3
        return v * 1.5 + 1.0
    if isinstance(v, str):
        if any(ch.isdigit() for ch in v):
            return "".join(str((int(ch) + 3) % 10) if ch.isdigit() else ch for ch in v)
        return v + "_zz"
    return "zz" if v is None else v


def schema_paths(schema: dict, path: str = "") -> set[str]:
    """Every leaf property path an output schema names (list items as ``[]``)."""
    out: set[str] = set()
    props = schema.get("properties")
    if isinstance(props, dict):
        for k, sub in props.items():
            out |= schema_paths(sub, f"{path}.{k}" if path else k)
        return out
    items = schema.get("items")
    if isinstance(items, dict):
        return schema_paths(items, f"{path}.[]")
    return {path} if path else set()


def ungraded_paths(fx: "ArenaFixture") -> set[str]:
    """Answer fields whose value never moves any task's score.

    Each leaf of the oracle answer is perturbed alone on every task; a path is graded
    as soon as one perturbation changes one task's primary. Schema properties the
    oracle never fills are ungraded as far as this check can see, and must be
    declared too (an optional field the prompt invites but the score ignores).
    """
    from jsonschema import Draft202012Validator

    from framework.discovery import load_arena, output_schema_path_for

    arena = load_arena(arenas_root() / fx.arena_id)
    schema = json.loads(output_schema_path_for(arena, fx.task_set).read_text(encoding="utf-8"))
    valid = Draft202012Validator(schema).is_valid
    base = fx.oracle_scores()
    seen: set[str] = set()
    moved: set[str] = set()
    for env in fx.envs:
        g = fx.gold[env["task_id"]]
        ans = fx.probe.oracle(env, g)
        for path, v in _leaves(ans):
            key = _norm(path)
            seen.add(key)
            if key in moved:
                continue
            # Only a perturbation the answer format accepts: one it rejects is zeroed by
            # the format check, which reads as "graded" for a field the scorer ignores
            # ("apriori_zz" for kind; tier-3 consult 2026-11-08, Sol 6.1). A field with
            # a fixed list of values tries the others. A field no valid change exists
            # for stays ungraded as far as this check can see, so it must be declared.
            node_schema = _schema_node(schema, path)
            candidates = [_perturb(v)] + [e for e in (node_schema.get("enum") or []) if e != v]
            for new in candidates:
                a2 = copy.deepcopy(ans)
                node = a2
                for p in path[:-1]:
                    node = node[p]
                node[path[-1]] = new
                if not valid(a2):
                    continue
                if abs(float(fx.score(env, g, json.dumps(a2))["primary"]) - base[env["task_id"]]) > 1e-9:
                    moved.add(key)
                    break
    return (seen - moved) | (schema_paths(schema) - seen)


def _schema_node(schema: dict, path) -> dict:
    """The sub-schema at an answer path (dict keys via properties, list indices via items)."""
    node = schema
    for p in path:
        if not isinstance(node, dict):
            return {}
        node = (node.get("items") if isinstance(p, int) else (node.get("properties") or {}).get(p)) or {}
    return node if isinstance(node, dict) else {}


#: A string in the input that looks like an identifier: starts with a letter, has a digit, no spaces.
_ID_LIKE = re.compile(r"^[A-Za-z][\w.-]*\d[\w.-]*$")
_SEED_TOKEN = re.compile(r"-s\d+(?![0-9])")


def input_identifiers(env: dict) -> tuple[str, ...]:
    """The identifier-like strings a player sees in the input, with the seed token removed."""
    out: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str) and len(node) <= 60 and _ID_LIKE.match(node):
            out.add(_SEED_TOKEN.sub("-s<seed>", node))

    walk(env.get("input"))
    return tuple(sorted(out))


def identifier_shortcut(arena_id: str, train=range(1, 13), test=range(13, 26), task_set: str | None = None) -> dict:
    """Score of copying, for each test task, the oracle answer of a training task whose input
    identifiers are the same. ``{"mean", "matched", "n", "keys"}``; ``mean`` counts an
    unmatched task as 0. Raises if the arena has no other public draws (its key is computed
    outside the generator, e.g. publication-bias's R gold)."""
    table: dict = {}
    for seed in train:
        fx = load(arena_id, task_set, seed=seed)
        for e in fx.envs:
            table.setdefault(input_identifiers(e), fx.probe.oracle(e, fx.gold[e["task_id"]]))
    total = 0.0
    n = matched = 0
    for seed in test:
        fx = load(arena_id, task_set, seed=seed)
        for e in fx.envs:
            n += 1
            ans = table.get(input_identifiers(e))
            if ans is None:
                continue
            matched += 1
            total += float(fx.score(e, fx.gold[e["task_id"]], json.dumps(ans))["primary"])
    # exercised False: no test task shared identifiers with a training task, so the attack
    # never ran (identifiers unique per draw). Callers report that, never a pass (Opus 5.5,
    # final readiness review 2026-11-09: GRIM matched 0 of 208 and passed with mean 0.0).
    return {"mean": total / n if n else 0.0, "matched": matched, "n": n, "keys": len(table),
            "exercised": matched > 0}


def cue_mean(arena_id: str, name: str, seeds=range(0, 26), task_set: str | None = None) -> float:
    """Mean score of the probe's CUES[name] over public seeds."""
    return cue_means(arena_id, [name], seeds, task_set)[name]


def cue_means(arena_id: str, names, seeds=range(0, 26), task_set: str | None = None) -> dict[str, float]:
    """``cue_mean`` for several cues, generating each public draw once."""
    vals: dict[str, list[float]] = {n: [] for n in names}
    for seed in seeds:
        fx = load(arena_id, task_set, seed=seed)
        for n in names:
            vals[n] += list(fx.run(lambda e, g: fx.probe.CUES[n](e)).values())
    dead = sorted(n for n, v in vals.items() if not v)
    if dead:  # Sol 6.1 (2026-11-09): an empty cue read 0.0, under every ceiling
        raise ValueError(f"{arena_id}: cue(s) {dead} answered no task; nothing was measured")
    return {n: statistics.mean(v) for n, v in vals.items()}
