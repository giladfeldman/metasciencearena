"""Re-grade stored PUBLIC answers under a changed scoring formula: the one set of checks.

Used by `scripts/rescore_formula.py` (writes) and `scripts/rescore_plan.py` (reports whether a
board can be rescored at all). A rescore is faithful only when the player answered the SAME
question with the SAME instructions and the answer is graded against the SAME key, so every
record is checked before anything is written (consult round 1 of the debt-100 plan,
2026-11-16; the earlier script skipped four of these checks):

  held_out            the answer is redacted: nothing to re-grade (owner decision 2026-11-16: the
                      board keeps its scores with a dated known-defect note; the corrected
                      formula waits for the next run window)
  not_in_split        the task is not in the task set's revealed split
  input_changed       the task input hash differs from the generator's task today
  no_prompt_hash      the record does not say which prompt template it was answered under
  player_unknown      the player is not in the registry, so its prompt cannot be checked
  prompt_unbound      the registry prompt cannot be bound to this task set
  prompt_changed      the prompt template hash differs from the template the player uses today
  no_gold_hash        the record does not say which key graded it
  gold_changed        the key changed since the run (a new task set, not a formula change). A stored
                      gold hash that equals today's gold WITHOUT its formula selector (`scoring`, the
                      top-level key some PDF arenas add to pick the formula) is the same key: only the
                      formula choice changed, which is what a rescore is for; the record's rescore
                      block says so (`gold_match: without_formula_selector`; d-b8cf90, 2026-12-03)
  no_output_hash      the record does not anchor its answer by hash
  output_hash_mismatch the stored answer is not the answer the record's hash names
  stored_output_invalid the stored (scored) answer no longer validates against the schema
  scorer_drift        the record already names the current formula, but the current scorer gives
                      a different score: the scorer changed without a FORMULA_ID bump

Records that errored when they ran: a schema rejection whose `rejected_output` validates against
the CURRENT schema is re-graded (the answer moves to `output`, `rescore.regraded_rejected_output`
says so); every other errored record keeps its error and score and is LABELLED
(`rescore.kept_error` = the error's type) rather than restamped silently.

A record that already names the current formula (and re-grades to the score it carries) is left
as it is, so an interrupted rescore can simply be run again.

A board is rescored whole or not at all (owner decision 2026-11-16). The ONE written exception is a
named-player scope (`Scope`): only the named players' records are planned, every other record is
left exactly as stored, and it is allowed only when (a) an owner ruling is cited and (b) every record
of every named player on the board is public (a held-out record refuses the whole scope, because
the exception's premise is that each of those records can be re-graded). First use: owner ruling 5,
2026-12-03 (d-b8cf90), the two API players on pdf-section-structure-v1 and pdf-table-extraction-v1 v3.
"""
from __future__ import annotations

import copy
import datetime
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

REFUSAL_KINDS = (
    "held_out", "not_in_split", "input_changed", "no_prompt_hash", "player_unknown", "prompt_unbound",
    "prompt_changed", "no_gold_hash", "gold_changed", "no_output_hash", "output_hash_mismatch",
    "stored_output_invalid", "scorer_drift", "player_not_on_board",
)

HELD_OUT_ADVICE = ("held-out answers are redacted, so this board is not fully rescorable: per the owner "
                   "decision of 2026-11-16 it keeps its scores with a dated known-defect note, and the "
                   "corrected formula waits for the next run window")


@dataclass
class Refusal:
    file: str
    task_id: str | None
    player_id: str | None
    kind: str
    message: str


#: Top-level gold keys that only choose the formula (scorer.formula_id_for reads them), never the key.
FORMULA_SELECTOR_KEYS = ("scoring",)


@dataclass(frozen=True)
class Scope:
    """A named-player exception to the whole-board rule (see the module docstring)."""
    players: tuple
    owner_ruling: str

    def __post_init__(self):
        if not self.players:
            raise ValueError("a player-scoped rescore names at least one player")
        if not (self.owner_ruling or "").strip():
            raise ValueError("a player-scoped rescore is an exception to the whole-board rule "
                             "(owner decision 2026-11-16) and must cite the owner ruling that allows it")

    def as_record(self) -> dict:
        return {"kind": "named-players", "players": sorted(self.players), "owner_ruling": self.owner_ruling}


@dataclass
class Context:
    arena_id: str
    task_set: str
    envs: dict
    gold: dict
    scorer: object
    validator: object
    prompt_sha_for: object          # callable(record) -> (status, value); see prompt_check
    now: str
    reason: str
    enum_values: frozenset = frozenset()
    scope: Scope | None = None


@dataclass
class BoardPlan:
    arena: str
    task_set: str
    files: list = field(default_factory=list)          # [(Path, [record], changed: bool)]
    refusals: list = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)   # rescored / regraded_rejected / kept_error / already_current
    formula_ids: Counter = field(default_factory=Counter)
    visibility: Counter = field(default_factory=Counter)
    players: dict = field(default_factory=dict)        # pid -> {"old": [...], "new": [...]}

    @property
    def records(self) -> int:
        return sum(len(r) for _, r, _ in self.files)

    @property
    def rescorable(self) -> bool:
        return not self.refusals and self.records > 0


def _error_text(rec: dict):
    bd = (rec.get("score") or {}).get("breakdown")
    if isinstance(bd, dict) and "error" in bd:
        return bd["error"]
    return None


def _error_type(err) -> str:
    text = str(err)
    if text.startswith("output_schema_violation"):
        return "output_schema_violation"
    head = text.split(":", 1)[0].strip()
    return head if head and len(head) < 80 and " " not in head else "error"


def _canonical_sha256(obj):
    from framework.runner import _canonical_sha256 as c
    return c(obj)


def plan_record(rec: dict, ctx: Context, fname: str = "?") -> tuple[str, dict | None, Refusal | None]:
    """(status, new_record_or_None, refusal_or_None) for one stored record. Writes nothing.

    status is one of: rescored, regraded_rejected, kept_error, already_current, refused.
    """
    from framework import adherence, runner
    from framework.scoring.dispatch import score_task

    tid, pid = rec.get("task_id"), rec.get("player_id")

    def refuse(kind: str, msg: str):
        return "refused", None, Refusal(fname, tid, pid, kind, msg)

    if rec.get("task_visibility") != "public":
        if ctx.scope is not None:
            return refuse("held_out", f"task_visibility is {rec.get('task_visibility')!r}: a named-player "
                                      "rescore is allowed only when every record of those players is public")
        return refuse("held_out", f"task_visibility is {rec.get('task_visibility')!r}: {HELD_OUT_ADVICE}")
    if tid not in ctx.envs:
        return refuse("not_in_split", f"not in the {ctx.task_set} revealed split")
    if rec.get("input_hash") != runner._hash_input(ctx.envs[tid]):
        return refuse("input_changed", "the task input changed since the run: re-run instead of rescoring")
    status, value = ctx.prompt_sha_for(rec)
    if status != "ok":
        return refuse(status, value)
    inst = dict(rec.get("instrument") or {})
    g = ctx.gold[tid]
    gold_now = _canonical_sha256(g)
    if not inst.get("gold_sha256"):
        return refuse("no_gold_hash", "the record names no gold_sha256, so the key it was graded against "
                                      "cannot be shown to be today's")
    gold_match = "exact"
    if inst["gold_sha256"] != gold_now:
        if not _same_key_without_selector(inst["gold_sha256"], g):
            return refuse("gold_changed", "the answer key changed since the run: not a formula-only rescore")
        gold_match = "without_formula_selector"
    if not inst.get("output_sha256"):
        return refuse("no_output_hash", "the record names no output_sha256, so the stored answer cannot be "
                                        "shown to be the answer that was scored")
    if inst["output_sha256"] != _canonical_sha256(rec.get("output")):
        return refuse("output_hash_mismatch", "the stored output does not hash to instrument.output_sha256")

    old_formula = inst.get("formula_id")
    old_primary = (rec.get("score") or {}).get("primary")
    err = _error_text(rec)
    regraded_rejected = False
    if err is not None:
        rejected = rec.get("rejected_output")
        if (_error_type(err) == "output_schema_violation" and isinstance(rejected, dict)
                and not list(ctx.validator.iter_errors(rejected))):
            output = rejected
            regraded_rejected = True
        else:
            output = rec.get("output") if rec.get("output") is not None else {}
            new_inst = runner._build_instrument(ctx.scorer, ctx.arena_id, g, output)
            if new_inst["formula_id"] == old_formula:
                return "already_current", rec, None
            new_inst["rescore"] = _rescore_block(inst, old_formula, old_primary, ctx, gold_match)
            new_inst["rescore"]["kept_error"] = _error_type(err)
            return "kept_error", dict(rec, instrument=new_inst), None
    else:
        output = rec.get("output")
        errs = list(ctx.validator.iter_errors(output))
        if errs:
            return refuse("stored_output_invalid", f"the stored output no longer validates: {errs[0].message}")

    score = dict(score_task(ctx.scorer, copy.deepcopy(output), copy.deepcopy(g), copy.deepcopy(ctx.envs[tid]),
                            validator=ctx.validator))
    runner._validate_findings(score, ctx.arena_id, tid)
    new_inst = runner._build_instrument(ctx.scorer, ctx.arena_id, g, output)
    if new_inst["formula_id"] == old_formula and not regraded_rejected:
        new_primary = score.get("primary")
        if (new_primary is None) != (old_primary is None) or (
                new_primary is not None and abs(float(new_primary) - float(old_primary)) > 1e-12):
            return refuse("scorer_drift", f"the record already names {old_formula!r} but the current scorer "
                                          f"gives {new_primary!r}, not {old_primary!r}: bump FORMULA_ID")
        return "already_current", rec, None
    new_inst["rescore"] = _rescore_block(inst, old_formula, old_primary, ctx, gold_match)
    new = dict(rec, score=score, instrument=new_inst)
    if regraded_rejected:
        new_inst["rescore"]["regraded_rejected_output"] = True
        new["output"] = output
        new.pop("rejected_output", None)
        new["adherence"] = {"outcome": adherence.outcome(new),
                            "classes": adherence.classify_record(new, enum_values=ctx.enum_values)}
        return "regraded_rejected", new, None
    return "rescored", new, None


def _same_key_without_selector(stored_sha: str, gold) -> bool:
    """True when the stored gold hash is today's gold with its formula selector key(s) removed."""
    if not isinstance(gold, dict) or not any(k in gold for k in FORMULA_SELECTOR_KEYS):
        return False
    bare = {k: v for k, v in gold.items() if k not in FORMULA_SELECTOR_KEYS}
    return stored_sha == _canonical_sha256(bare)


def _rescore_block(inst: dict, old_formula, old_primary, ctx: Context, gold_match: str = "exact") -> dict:
    block = {"from_formula_id": old_formula, "from_primary": old_primary,
             "from_scorer_sha256": inst.get("scorer_sha256"), "at_utc": ctx.now, "reason": ctx.reason}
    if gold_match != "exact":
        block["gold_match"] = gold_match
    if ctx.scope is not None:
        block["scope"] = ctx.scope.as_record()
    prior = inst.get("rescore")
    if prior:
        history = list(prior.get("history") or [])
        history.append({k: prior[k] for k in ("from_formula_id", "from_primary", "from_scorer_sha256",
                                              "at_utc", "reason")} | {"to_formula_id": old_formula})
        block["history"] = history
    return block


def run_files(runs: Path) -> list[Path]:
    """The board's active run files (never _archive/, _revisions/, raw sidecars)."""
    return sorted(f for f in runs.glob("*.jsonl")
                  if not f.name.endswith("__rescored.jsonl") and ".raw." not in f.name)


def plan_records(files: list[tuple[Path, list[dict]]], ctx: Context, arena: str, task_set: str) -> BoardPlan:
    plan = BoardPlan(arena=arena, task_set=task_set)
    scoped = set(ctx.scope.players) if ctx.scope is not None else None
    seen_scoped = set()
    for f, recs in files:
        out, changed = [], False
        for r in recs:
            if scoped is not None and r.get("player_id") not in scoped:
                plan.counts["out_of_scope"] += 1      # left exactly as stored
                out.append(r)
                continue
            if scoped is not None:
                seen_scoped.add(r.get("player_id"))
            plan.visibility[r.get("task_visibility") or "missing"] += 1
            plan.formula_ids[(r.get("instrument") or {}).get("formula_id") or "(none)"] += 1
            status, new, refusal = plan_record(r, ctx, f.name)
            if refusal is not None:
                plan.refusals.append(refusal)
                plan.counts["refused"] += 1
                out.append(r)
                continue
            plan.counts[status] += 1
            changed = changed or status != "already_current"
            out.append(new)
            p = plan.players.setdefault(r.get("player_id"), {"old": [], "new": []})
            p["old"].append((r.get("score") or {}).get("primary") or 0.0)
            p["new"].append((new.get("score") or {}).get("primary") or 0.0)
        plan.files.append((f, out, changed))
    for pid in sorted((scoped or set()) - seen_scoped):
        plan.refusals.append(Refusal("-", None, pid, "player_not_on_board",
                                     "a named player has no record on this board"))
        plan.counts["refused"] += 1
    return plan


def _crlf_variant_sha(path: Path) -> str | None:
    """The 16-char template hash a record written before 2026-08-19 carries for TODAY's content.

    Until then `_prompt_template_sha` hashed the Windows working-tree bytes (CRLF), so the same
    template content has a second, CRLF hash on those records (runner._prompt_template_sha
    docstring; grim_consistency.txt: 72e1ad7a21857e8c CRLF = 2b783548f83646b0 LF). Same content,
    so it is the same prompt."""
    import hashlib
    try:
        lf = path.read_bytes().replace(b"\r\n", b"\n")
    except OSError:
        return None
    return hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()[:16]


def registry_prompt_check(manifest: dict, task_set: str, arena_id: str, *, repo: Path = REPO, registry=None):
    """A prompt_sha_for(record) that compares the stored template hash with today's template."""
    from framework import prompt_binding, runner
    if registry is None:
        from framework.paths import registry_path
        from framework.registry import load_registry
        registry = {p["player_id"]: p for p in load_registry(registry_path())}

    def check(rec: dict):
        prov = rec.get("provenance")
        if not isinstance(prov, dict) or "prompt_template_sha256" not in prov:
            return "no_prompt_hash", "the record does not say which prompt template it was answered under"
        stored = prov.get("prompt_template_sha256")
        entry = registry.get(rec.get("player_id"))
        if entry is None:
            return "player_unknown", "the player is not in players/registry.yaml: its prompt cannot be checked"
        try:
            entry = prompt_binding.bind(entry, manifest, task_set, arena_id)
        except prompt_binding.PromptMismatch as exc:
            return "prompt_unbound", str(exc)
        path = entry.get("prompt_template_path")
        now = runner._prompt_template_sha(str((repo / path).resolve())) if path else None
        if path and now is None:
            return "prompt_changed", f"the player's prompt template {path} cannot be read today"
        if stored is None and now is None:
            return "ok", None              # a tool: no prompt then, none now
        if stored is None:
            return "no_prompt_hash", f"the record names no template hash, but the player uses {path} today"
        if stored != now and stored != _crlf_variant_sha(repo / path):
            return "prompt_changed", (f"answered under prompt template {stored}, the player's template "
                                      f"{path} hashes to {now} today: re-run instead of rescoring")
        return "ok", None
    return check


def load_board(arena_id: str, task_set: str | None, *, reason: str, repo: Path = REPO,
               scope: Scope | None = None) -> BoardPlan:
    """Load an arena's scorer, schema, gold and run files and plan every record (or, with a `scope`,
    every record of the named players). Writes nothing."""
    ctx, files = load_context(arena_id, task_set, reason=reason, repo=repo)
    ctx.scope = scope
    return plan_records(files, ctx, arena_id, ctx.task_set)


def revealed_seed(manifest: dict, arena_dir: Path, task_set: str) -> int:
    """The revealed split's seed exactly as `framework run --split revealed` resolves it
    (framework/cli.py _resolve_seed): 0 for an arena that declares no benchmark_splits (the
    PDF and MA arenas), else the committed revealed seed."""
    if not manifest.get("benchmark_splits"):
        return 0
    from framework.parity import resolve_seed
    return resolve_seed(manifest, arena_dir, task_set, "revealed")[0]


def revealed_envelopes(gen, task_set: str, seed: int):
    """The generator's revealed-split envelopes, called as the runner calls it (`split` only for a
    generator that declares it; framework/runner.py run_tournament)."""
    import inspect
    kwargs = {}
    try:
        if "split" in inspect.signature(gen.generate).parameters:
            kwargs["split"] = "revealed"
    except (TypeError, ValueError):
        pass
    return list(gen.generate(task_set, seed, **kwargs))


def load_context(arena_id: str, task_set: str | None, *, reason: str,
                 repo: Path = REPO) -> tuple[Context, list[tuple[Path, list[dict]]]]:
    """The checking context for one board and its active run files' records."""
    from jsonschema import Draft202012Validator

    from framework import adherence, runner
    from framework.discovery import load_arena, output_schema_path_for, resolve_task_set_version

    arena_dir = repo / "arenas" / arena_id
    arena = load_arena(arena_dir)
    ts = task_set or resolve_task_set_version(arena["manifest"])
    gen = runner._import_arena_module(arena_dir, "generator")
    scorer = runner._import_arena_module(arena_dir, "scorer")
    schema = json.loads(output_schema_path_for(arena, ts).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    seed = revealed_seed(arena["manifest"], arena_dir, ts)
    envs = {e["task_id"]: e for e in revealed_envelopes(gen, ts, seed)}
    gold = {t: gen.ground_truth(t) for t in envs}
    ctx = Context(arena_id=arena_id, task_set=ts, envs=envs, gold=gold, scorer=scorer, validator=validator,
                  prompt_sha_for=registry_prompt_check(arena["manifest"], ts, arena_id, repo=repo),
                  now=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  reason=reason, enum_values=frozenset(adherence.enum_values_in_schema(schema)))
    files = []
    for f in run_files(arena_dir / "runs" / ts):
        raw = f.read_bytes().decode("utf-8")
        files.append((f, [json.loads(line) for line in raw.splitlines() if line.strip()]))
    return ctx, files


def refusal_summary(plan: BoardPlan, limit: int = 8) -> str:
    kinds = Counter(r.kind for r in plan.refusals)
    lines = [f"{plan.arena} {plan.task_set}: {len(plan.refusals)} of {plan.records} records cannot be rescored "
             f"({', '.join(f'{k} {n}' for k, n in kinds.most_common())}); nothing written"]
    seen = set()
    for r in plan.refusals:
        if r.kind in seen:
            continue
        seen.add(r.kind)
        lines.append(f"  [{r.kind}] {r.file}: {r.task_id} ({r.player_id}): {r.message}")
        if len(seen) >= limit:
            break
    return "\n".join(lines)
