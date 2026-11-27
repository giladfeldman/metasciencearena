"""Export one arena as a self-contained Kaggle Benchmarks bundle.

WHAT THIS IS, AND WHAT IT IS NOT
--------------------------------
Kaggle's Benchmarks SDK (`pip install kaggle-benchmarks`, imported as
`kaggle_benchmarks`, aliased `kbench`) is an *execution harness*: it sends a prompt
to a model through Kaggle's Model Proxy and records a score. This framework owns
task generation, gold, prompts and scoring. So this is an EXPORT: nothing about
how a score is computed moves to Kaggle.

A score on Kaggle must mean exactly what a score on metasciencearena.app means.
The runner scores a model answer in four steps (framework/runner.py::_play_one):

  1. the prompt is the arena's registered template with ``{{INPUT_TEXT}}`` replaced
     by the task input (the same template every model player of the arena uses);
  2. the reply is read by ``framework.answer_parse.extract_json_value``;
  3. the parsed answer is checked against the arena's output schema (a violation
     scores 0);
  4. the arena's own ``scorer.score`` runs, and its findings are checked against the
     findings contract (a violation, or any exception, scores 0).

The bundle reproduces those four steps with COPIES of the same files: the template
text, ``answer_parse.py``, the arena's ``scorer.py``, its output schema and the
findings schema. ``MANIFEST.json`` records the sha256 of each copy against its
source, and ``framework.kaggle_replay`` proves equivalence by replaying stored raw
model replies through the bundle and through the runner's own code.

Until 2026-11-04 this module sent the raw task JSON with no instructions, parsed
replies with a bare ``json.loads`` (a fenced correct answer scored 0.0 here and 1.0
on the site), never called ``.run()`` (Kaggle records nothing for such a task),
imported the scorer from an ``arenas/`` tree the pip package does not ship, and
wrote the gold into the same file as the tasks (debt d-d7dde8).

LAYOUT (one arena)
------------------
``<out>/<slug>/``                     the CODE + PUBLIC dataset (shareable)
    task.py, task.ipynb               the Kaggle task: one main task over the public split
    task_private.py/.ipynb            the same task on the private split (only with --with-private)
    msa_bundle/                       answer_parse.py, scorer.py, schemas, score_path.py
    data/<slug>.<task_set>.revealed.tasks.json   task id + prompt, no gold
    data/<slug>.<task_set>.revealed.answers.json gold, in its own file
    MANIFEST.json
``<out>/<slug>-private/``             the PRIVATE dataset (only with --with-private):
    data/<slug>.<task_set>.private.tasks.json + .answers.json, MANIFEST.json
    Private task ids are opaque (<slug>-private-001, ...): native held-out ids carry the
    secret seed, and our generators are open.

Kaggle asks for the held-out split as a SEPARATE private dataset; the private
directory is therefore a sibling, never inside the shareable bundle. It is never
written without the arena's secret seed (the dev fallback seed is derivable from
committed data, so tasks made from it are not held-out at all).

CONTAMINATION
-------------
The public bundle contains only envelopes with ``visibility: "public"``; the check
is ``framework.holdout.is_held_out``, which treats a MISSING marker as held-out.
The exporter refuses to write a split with zero tasks, because an empty export is
indistinguishable from a successful one at the shell.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import shutil
import sys
from pathlib import Path

from framework.discovery import load_arena, output_schema_path_for, resolve_task_set_version
from framework.holdout import is_held_out
from framework.paths import arenas_root, registry_path, schema_path
from framework.scoring.dispatch import wants_envelope

#: The key under which an answer entry carries the task input for a scorer that needs it.
_TASK_INPUT_KEY = "__msa_task_input__"


def _import_arena_module(arena_dir: Path, name: str):
    # Lazy: `framework --help` builds this module's arguments and must not import the runner.
    from framework.runner import _import_arena_module as load

    return load(arena_dir, name)

#: 3 (2026-11-08): items return {primary, brier}; each run prints MSA_REPORT (95% interval over
#: tasks, Brier, failed calls scored both ways); MANIFEST and the description carry the
#: no-effort floors (d-1258a4, d-7fc4e0). An unscoreable item reports primary None, never NaN
#: (a dict result is a protobuf Struct on the server, which refuses NaN).
#: 4 (2026-11-09, final readiness review): trial k sends seed k (every trial sent seed 0, so
#: repeats were one request); the self-containment proof requires the probe's oracle to score
#: 1.0 on every public task.
#: 5 (2026-11-09, sciencearena-review): wording only, same requests. kaggle-benchmarks 0.6.2
#: drops the seed for google/*, several openai/* and newer grok models
#: (proxy_openai._should_remove_seed), so the task text and MANIFEST model_call no longer
#: claim every trial is a distinct request.
#: 6 (2026-11-16, d-1c0c10): wording only, same requests. The private split of a generated
#: arena is labelled a fresh draw of the published generator, not held-out data; MANIFEST
#: carries private_split and known_limitations; launch arenas bind their prompt in arena.yaml.
#: 7 (2026-11-26, d-694c33): the score is the mean of per-task means (the site's estimand),
#: not the mean over pooled calls; the two differ once trials are uneven (a failed or
#: unscoreable call). MSA_REPORT's interval is centred on that score (ci95_low/high), the
#: failed-as-0 score is per task too, the pooled call mean is printed under its own name and
#: every number names its estimand. A complete run (every trial of every task scored) gives
#: the same score as v6.
#: 8 (2026-11-27, release consult F1): an unscoreable trial counts 0.0 when its task has a
#: scored trial (the site's apply_unscoreable_policy, applied to this model's own trials); a
#: task with no scored trial is left out. The site also zeroes a task this model never scored
#: when ANOTHER player scored it; one Kaggle run cannot see other players, so that case differs.
EXPORTER_VERSION = 8

_BUNDLE_FILES_DOC = "answer_parse.py, scorer.py, output.schema.json, findings.schema.json"


class ExportRefused(SystemExit):
    """An arena (or a split of it) that this exporter cannot reproduce faithfully."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_lf(path: Path) -> str:
    """The site's prompt hash (run_env.file_sha256): CRLF normalised, so call_configs match."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def slug_for(arena_id: str) -> str:
    return arena_id.replace("-", "_")


# --------------------------------------------------------------------------- prompt
def repo_root() -> Path:
    """Registry paths (prompt templates) are relative to the checkout holding players/."""
    return registry_path().resolve().parent.parent


def _registry() -> list[dict]:
    from framework.registry import load_registry

    return load_registry(registry_path())


def resolve_site_prompt(arena_id: str, task_set: str | None = None, explicit: Path | None = None) -> Path:
    """The prompt template the arena's model players actually use on our site.

    When arena.yaml binds a prompt to the task set (d-3b0683), that prompt is the answer:
    the key was checked against it, and the runner plays it. An explicit --prompt that
    differs is refused. Otherwise the evidence below decides.

    Read from the evidence, not from a naming convention: the player ids that have
    run files in ``arenas/<id>/runs/`` are looked up in the registry, and every
    template they name is collected. Exactly one template is the answer; zero or
    several is refused (pass ``--prompt`` to choose deliberately).
    """
    # No task set named = the current one, so the binding is never skipped by omission
    # (consult 2026-11-12 pass-bar-rework r1 #13).
    task_set = task_set or current_task_set(arena_id)
    if task_set:
        from framework import prompt_binding
        bound = prompt_binding.bound_prompt(load_arena(arenas_root() / arena_id)["manifest"], task_set)
        if bound:
            if explicit is not None and Path(explicit).resolve() != (repo_root() / bound).resolve():
                raise ExportRefused(f"REFUSING: {arena_id} task set {task_set} is bound to {bound}; "
                                    f"--prompt {explicit} would export a wording its key was not checked against.")
            return repo_root() / bound
    if explicit is not None:
        return Path(explicit)
    return played_template(arena_id, task_set)


def played_template(arena_id: str, task_set: str | None = None) -> Path:
    """The one prompt template the model players with run files in ``runs/<task_set>/`` name.

    Only the named task set's runs count: pooling every set's runs answered prereg-deviation-v1
    v3 with the v1 prompt its v1 runs used (found 2026-11-16). No task set = every set (legacy).

    The run files exist only in the private repository; the public mirror resolves a launch
    arena's prompt from its arena.yaml binding instead (d-1c0c10), and
    test_export_kaggle holds the binding equal to this evidence where runs exist."""
    runs = arenas_root() / arena_id / "runs"
    pattern = f"{task_set}/*.jsonl" if task_set else "*/*.jsonl"
    played = {p.name.split("__", 1)[0] for p in runs.glob(pattern)} if runs.is_dir() else set()
    entries = {e["player_id"]: e for e in _registry()}
    templates: dict[str, set[str]] = {}
    formats: set[str] = set()
    for pid in played:
        entry = entries.get(pid)
        if not entry or not entry.get("prompt_template_path"):
            continue
        templates.setdefault(entry["prompt_template_path"], set()).add(pid)
        formats.add(entry.get("prompt_format") or "input_text")
    if "str.format" in formats:
        raise ExportRefused(
            f"REFUSING to export {arena_id}: its players build prompts with str.format from "
            "input.prompt_fields, which this exporter does not reproduce yet (debt d-f0923c).")
    if len(templates) != 1:
        found = ", ".join(f"{t} ({len(p)} players)" for t, p in sorted(templates.items())) or "none"
        raise ExportRefused(
            f"REFUSING to guess the prompt for {arena_id}"
            f"{' ' + task_set if task_set else ''}: model players with run files use "
            f"{found}. Pass --prompt <template> to choose one deliberately.")
    return repo_root() / next(iter(templates))


def build_prompt(template: str, envelope: dict) -> str:
    """Byte-for-byte the runner's construction (player_adapter / openai_compatible)."""
    payload = envelope["input"]
    if isinstance(payload, dict) and "text" in payload:
        text = payload["text"]
    else:
        text = json.dumps(payload, ensure_ascii=False)
    return template.replace("{{INPUT_TEXT}}", text)


#: Input keys that carry a document (base64 bytes + media type), as the PDF arenas
#: emit them. A file name merely MENTIONED in text (open-practices lists
#: "materials/protocol.pdf") is task text, not a file input.
_FILE_INPUT_KEYS = frozenset({"document_bytes_b64", "media_type", "image_b64"})


def _refuse_file_inputs(arena_id: str, envelope: dict, *, show_id: bool = True) -> None:
    """A task that hands the model a document cannot be sent as one text prompt."""
    def keys(v):
        if isinstance(v, dict):
            for k, x in v.items():
                yield k
                yield from keys(x)
        elif isinstance(v, list):
            for x in v:
                yield from keys(x)

    found = _FILE_INPUT_KEYS.intersection(keys(envelope.get("input")))
    if found:
        raise ExportRefused(
            f"REFUSING to export {arena_id}: task {envelope.get('task_id') if show_id else '<held-out>'} hands the model a "
            f"document ({', '.join(sorted(found))}). File-input arenas need a Harbor task or page "
            "images (debt d-6502f6).")


# --------------------------------------------------------------------------- tasks
def _collect(arena_id: str, task_set: str, split: str, template: str) -> tuple[list[dict], dict]:
    arena_dir = arenas_root() / arena_id
    generator = _import_arena_module(arena_dir, "generator")
    scorer_mod = _import_arena_module(arena_dir, "scorer")
    if split == "revealed":
        manifest = load_arena(arena_dir)["manifest"]
        seed = (((manifest.get("benchmark_splits") or {}).get("revealed") or {}).get("seed")) or 0
        # Positively public, not merely "not held_out": an unmarked envelope is held-out
        # (is_held_out's fail-safe) and any other marker is not ours to publish.
        keep = lambda env: env.get("visibility") == "public" and not is_held_out(env)  # noqa: E731
    elif split == "private":
        private_decl = ((load_arena(arena_dir)["manifest"].get("benchmark_splits") or {}).get("private") or {})
        if not private_decl:
            raise ExportRefused(
                f"REFUSING to export a private split of {arena_id}: arena.yaml declares no "
                "benchmark_splits.private, so there is no secret seed and no held-out split to export.")
        seed, _source = export_private_seed(arena_dir, task_set)
        keep = lambda env: env.get("visibility", "held_out") == "held_out"  # noqa: E731
    else:
        raise ValueError(f"unknown split {split!r}")
    gen_kwargs = {"split": split} if "split" in inspect.signature(generator.generate).parameters else {}

    tasks: list[dict] = []
    answers: dict = {}
    for envelope in generator.generate(task_set, seed, **gen_kwargs):
        if not keep(envelope):
            continue
        _refuse_file_inputs(arena_id, envelope, show_id=(split == "revealed"))
        tid = envelope["task_id"]
        tasks.append({"task_id": tid, "prompt": build_prompt(template, envelope)})
        answers[tid] = generator.ground_truth(tid)
        if wants_envelope(scorer_mod):
            # A scorer that locates quotes in the input needs it (d-b37565). The input is in the
            # prompt already, so carrying it beside the key discloses nothing new.
            answers[tid] = {_TASK_INPUT_KEY: envelope["input"], "ground_truth": answers[tid]}
    if not tasks:
        raise ExportRefused(
            f"REFUSING to write an empty {split} export for {arena_id}: the generator emitted no "
            f"{'PUBLIC' if split == 'revealed' else 'held-out'} tasks. An empty task file would "
            "look exactly like a successful export.")
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ExportRefused(
            f"REFUSING to export the {split} split of {arena_id}: duplicate task id(s); two tasks "
            "would share one answer key.")
    tasks.sort(key=lambda t: t["task_id"])
    if split == "private":
        tasks, answers = _opaque_private_ids(arena_id, tasks, answers, seed)
    return tasks, answers


#: A private seed shorter than this can be found by trying every value: the public repo
#: publishes each task set's generator_fingerprint, which hashes BOTH splits, beside the
#: open generator, so a guess is checkable offline (0.6-740 ms per guess measured
#: 2026-11-08; 10^9 guesses = 7-190 core-days on four launch arenas). Was 6 until then.
MIN_PRIVATE_SEED_CHARS = 10

#: The Kaggle-only seed (owner decision 2026-11-08): a private split no site record uses
#: and no published fingerprint covers, drawn for Kaggle alone.
KAGGLE_SEED_FILE = ".kaggle_private_seed"
MIN_KAGGLE_SEED_CHARS = 16


def export_private_seed(arena_dir: Path, task_set: str) -> tuple[int, str]:
    """(seed, source) the private export draws from: the Kaggle-only seed when the task set has
    one ("kaggle-only"), else the site's private seed ("site private split"). Never printed;
    the release checks (scripts/kaggle_release_check.py) regenerate the same tasks from it."""
    seed = _kaggle_private_seed(arena_dir, task_set)
    if seed is not None:
        return seed, "kaggle-only"
    from framework.cli import _resolve_seed  # refuses the derivable dev fallback seed
    from framework import private_seed
    seed = _resolve_seed(arena_dir, task_set, "private", None)
    # A legacy-weak site seed is tolerated on the site, never on Kaggle, where the open
    # generator makes a guess checkable offline (consult 2026-11-12 #5): such a task set
    # needs its own Kaggle-only seed.
    private_seed.check(arena_dir.name, task_set, "kaggle", seed)
    return seed, "site private split"


def _kaggle_private_seed(arena_dir: Path, task_set: str) -> int | None:
    """The task set's Kaggle-only private seed, or None when it has none. Never printed."""
    f = arena_dir / "task_sets" / task_set / KAGGLE_SEED_FILE
    if not f.is_file():
        return None
    raw = f.read_text(encoding="utf-8").strip()
    if not raw.isdigit() or len(raw) < MIN_KAGGLE_SEED_CHARS:
        raise ExportRefused(
            f"REFUSING to export the private split of {arena_dir.name}: its Kaggle-only seed is too short "
            f"or not a whole number (needs {MIN_KAGGLE_SEED_CHARS}+ digits). Write a new one; never reuse it.")
    from framework import private_seed  # d-5092de
    private_seed.check(arena_dir.name, task_set, "kaggle", int(raw))
    return int(raw)


def _opaque_private_ids(arena_id: str, tasks: list[dict], answers: dict, seed) -> tuple[list[dict], dict]:
    """Replace held-out task ids with sequence numbers that carry nothing of the seed.

    Most generators build ids as f"...-s{seed}". On the private split that seed is the
    secret, and our generators are open: anyone who saw one id in a Kaggle run table
    could regenerate every private task and its answer. Ids are numbered in an order keyed
    by the seed (below), so only someone holding the seed can match them back, by
    regenerating locally.
    """
    if len(str(seed)) < MIN_PRIVATE_SEED_CHARS:
        raise ExportRefused(
            f"REFUSING to export the private split of {arena_id}: its secret seed is too short "
            f"(under {MIN_PRIVATE_SEED_CHARS} characters) to protect it; anyone could regenerate the "
            "split by trying every seed. Mint a new task set with a longer seed.")
    slug = slug_for(arena_id)
    # Numbered in an order keyed by the secret, never in native-id order: native ids sort
    # by tier, and on z-curve the tier fixes the label, so "private-001..003 are evidential"
    # scored 18/18 without reading a z-score (tier-3 consult 2026-11-08). The order can
    # be recomputed only by someone holding the seed.
    order = sorted(tasks, key=lambda t: hashlib.sha256(f"{seed}|{t['task_id']}".encode("utf-8")).hexdigest())
    mapping = {t["task_id"]: f"{slug}-private-{i:03d}" for i, t in enumerate(order, 1)}

    def _scrub(obj, native: str):
        # A generator may also embed its task id INSIDE the task text (z-curve's
        # study_set_id is f"{task_id}__set"), which carries the seed into the prompt.
        # Replace it there as well, in the task and its key alike (2026-11-08); only an
        # id that carries the seed, and only as a whole token (never inside a longer
        # word such as "SECRET-priv" for the id "priv").
        if str(seed) not in native:
            return obj
        # On the decoded strings, not on json.dumps text: there a newline before the id
        # is the two characters backslash-n, whose "n" defeated the word boundary (found
        # 2026-11-08 by the keyed-order test; the final seed guard refused that export).
        pat = re.compile(r"(?<![A-Za-z0-9-])" + re.escape(native) + r"(?![A-Za-z0-9-])")

        def walk(v):
            if isinstance(v, str):
                return pat.sub(mapping[native], v)
            if isinstance(v, list):
                return [walk(x) for x in v]
            if isinstance(v, dict):
                return {walk(k): walk(x) for k, x in v.items()}
            return v
        return walk(obj)

    tasks = sorted(({**_scrub(t, t["task_id"]), "task_id": mapping[t["task_id"]]} for t in tasks),
                   key=lambda t: t["task_id"])
    answers = {mapping[tid]: _scrub(gold, tid) for tid, gold in answers.items()}
    secret = str(seed)
    if secret in json.dumps([tasks, answers], ensure_ascii=False):
        raise ExportRefused(
            f"REFUSING to export the private split of {arena_id}: the secret seed still appears in "
            "its task text or answer key after the ids were replaced.")
    return tasks, answers


# --------------------------------------------------------------------------- bundle
_SCORE_PATH = '''"""Score one model reply exactly as framework/runner.py::_play_one does.

GENERATED by `python -m framework export-kaggle` - do not edit by hand.
Steps: read the reply (answer_parse.extract_json_value, a verbatim copy of ours),
check it against the arena's output schema, run the arena's own scorer, check its
findings against the findings contract. A reply that fails any step scores 0.0, as
on our site. A broken ENVIRONMENT (a missing module or file) raises instead: it is
never the model's fault, and scoring it 0.0 would publish our defect as theirs.
"""
import copy
import importlib.util
import inspect
import json
from pathlib import Path

try:
    from jsonschema import Draft202012Validator
except ImportError as exc:  # never score without the schema check: that is a different instrument
    raise ImportError("The Meta Science Arena bundle needs `jsonschema` (>=4) to check answers "
                      "against the arena's output schema, exactly as our site does.") from exc

from .answer_parse import extract_json_value

_HERE = Path(__file__).parent
ARENA_ID = {arena_id!r}


def _load_scorer():
    spec = importlib.util.spec_from_file_location("_msa_arena_scorer_" + ARENA_ID.replace("-", "_"),
                                                  _HERE / "scorer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCORER = _load_scorer()
#: The scorer locates quotes in the task input (d-b37565) and takes it as `envelope=`.
_WANTS_ENVELOPE = "envelope" in inspect.signature(SCORER.score).parameters
OUTPUT_VALIDATOR = Draft202012Validator(json.loads((_HERE / "output.schema.json").read_text(encoding="utf-8")))
FINDINGS_VALIDATOR = Draft202012Validator(json.loads((_HERE / "findings.schema.json").read_text(encoding="utf-8")))


def score_reply(reply: str, ground_truth: dict) -> dict:
    """The full score dict for one reply; ``["primary"]`` is the task score (None = unscoreable).

    For a scorer that locates quotes in the task input, the answer entry carries that input
    beside the key ({{"__msa_task_input__": ..., "ground_truth": ...}}), passed as the envelope."""
    ground_truth = copy.deepcopy(ground_truth)  # the runner hands each call a fresh gold
    envelope = None
    if isinstance(ground_truth, dict) and "__msa_task_input__" in ground_truth:
        envelope = {{"input": ground_truth["__msa_task_input__"]}}
        ground_truth = ground_truth["ground_truth"]
    elif _WANTS_ENVELOPE:
        # An answers.json older than this scorer (no task input beside the key) is a bundle
        # mismatch, never the model's fault: raise, as for a missing file (consult 2026-11-12).
        raise OSError("this scorer locates quotes in the task input, but the answer entry carries "
                      "none - the bundle's data predates its scorer; re-export it")
    try:
        output = extract_json_value(reply)
        errors = sorted(OUTPUT_VALIDATOR.iter_errors(output), key=lambda e: e.path)
        if errors:
            return {{"primary": 0.0, "breakdown": {{"error": "output_schema_violation: "
                                                  + "; ".join(e.message for e in errors)}}}}
        score = (SCORER.score(output, ground_truth, envelope=envelope) if envelope is not None
                 else SCORER.score(output, ground_truth))
        findings = (score or {{}}).get("findings")
        if findings is not None:
            bad = sorted(FINDINGS_VALIDATOR.iter_errors(findings), key=lambda e: list(e.path))
            if bad:
                raise ValueError("findings_schema_violation: " + "; ".join(e.message for e in bad[:3]))
        return score
    except (ImportError, OSError):
        raise
    except Exception as exc:  # the runner records any other failure as a 0.0 answer
        return {{"primary": 0.0, "breakdown": {{"error": f"{{type(exc).__name__}}: {{exc}}"}}}}
'''

_TASK_PY = '''"""Meta Science Arena - {arena_id} ({task_set}), {split_label} split, on Kaggle Benchmarks.

GENERATED by `python -m framework export-kaggle` (exporter v{exporter_version}) - do not edit.
Source: https://metasciencearena.app/arenas/{arena_id}

Scoring is our published code, copied verbatim into msa_bundle/ (see MANIFEST.json):
same prompt, same answer reader, same schema check, same scorer as the site.

Score = mean task score, 0.0-1.0, over {n_tasks} tasks: each task's score is the mean of its
TRIALS trials, and the score is the mean of those per-task means, as on our site
(framework/report.py::collapse_trials). Trial k sends seed k;
kaggle-benchmarks drops the seed for some models (Google, several OpenAI, newer Grok), whose
trials repeat one request at the provider's defaults (MANIFEST.json model_call):
  * an answer that cannot be read, breaks the answer format or fails scoring scores 0.0;
  * a model call that still fails after 3 attempts (timeout, rate limit, provider error) is
    the provider's failure, not an answer: it is left out of the mean, and if more than
    MAX_FAILED_SHARE of the calls failed no score is reported at all (re-run instead);
  * a trial the scorer marks unscoreable (primary None) scores 0.0 when another trial of
    the same task was scored, and a task with no scored trial is left out: our site's rule
    (framework/report.py::apply_unscoreable_policy) applied to this model's own trials. The
    site also scores 0.0 a task this model never scored when another player scored it; a
    Kaggle run sees one model only, so there the two can differ.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

import kaggle_benchmarks as kbench

ARENA_ID = {arena_id!r}
TASK_SET = {task_set!r}
SPLIT = {split!r}
TRIALS = int(os.environ.get("MSA_TRIALS", {trials!r}))
MAX_FAILED_SHARE = 0.05
CALL_ATTEMPTS = 3
_DATA = {data_stem!r}


def _roots():
    roots = [Path(p) for p in (os.environ.get("MSA_BUNDLE_DIR"), os.environ.get("MSA_DATA_DIR")) if p]
    return roots + [Path.cwd(), Path("/kaggle/input")]


def _find_bundle() -> Path:
    """The bundle whose MANIFEST names THIS arena (several bundles may be mounted)."""
    for root in _roots():
        for manifest in (sorted(root.glob("**/MANIFEST.json")) if root.is_dir() else []):
            try:
                info = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            # The task set must match too: with two versions mounted, the first one found
            # was used, and a correct answer to the other version scored 0 (consult 2026-11-08).
            if (info.get("arena_id") == ARENA_ID and info.get("task_set") == TASK_SET
                    and (manifest.parent / "msa_bundle" / "score_path.py").is_file()):
                return manifest.parent
    raise FileNotFoundError(f"no Meta Science Arena bundle for {{ARENA_ID}} {{TASK_SET}} under {{[str(r) for r in _roots()]}}")


def _find_data(name: str) -> Path:
    for root in _roots():
        hits = sorted(root.glob(f"**/{{name}}")) if root.is_dir() else []
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{{name}} not found under {{[str(r) for r in _roots()]}}; attach the "
                            "Meta Science Arena data dataset to this notebook.")


_BUNDLE = _find_bundle()
sys.path.insert(0, str(_BUNDLE))
for _m in [m for m in sys.modules if m == "msa_bundle" or m.startswith("msa_bundle.")]:
    del sys.modules[_m]  # never reuse another arena's scorer loaded earlier in this session
from msa_bundle import score_path as _score_path  # noqa: E402

assert _score_path.ARENA_ID == ARENA_ID, "loaded the scorer of another arena"
score_reply = _score_path.score_reply

TASKS = json.loads(_find_data(f"{{_DATA}}.tasks.json").read_text(encoding="utf-8"))
ANSWERS = json.loads(_find_data(f"{{_DATA}}.answers.json").read_text(encoding="utf-8"))
assert len(TASKS) == {n_tasks} and set(ANSWERS) == {{t["task_id"] for t in TASKS}}, "bundle data mismatch"


@kbench.task(name={item_name!r}, store_task=False)
def msa_item(llm, task_id: str, prompt: str, trial: int) -> dict:
    """One task: send our arena prompt (retrying a failed call, as our adapters do), score the reply.

    Returns {{"primary": score or None (unscoreable), "brier": stated-confidence Brier or None}}.
    None, never NaN: the server stores a dict result as a protobuf Struct, which refuses NaN."""
    for attempt in range(1, CALL_ATTEMPTS + 1):
        try:
            reply = llm.prompt(prompt, seed=trial)  # trial k sends seed k; temperature: MANIFEST model_call
            break
        except Exception:
            if attempt == CALL_ATTEMPTS:
                raise  # recorded as a failed run: excluded from the mean, never scored
            time.sleep(2 ** attempt)
    score = score_reply(reply, ANSWERS[task_id])
    primary = score.get("primary")
    brier = (score.get("breakdown") or {{}}).get("brier")
    return {{"task_id": task_id, "primary": None if primary is None else float(primary),
            "brier": float(brier) if isinstance(brier, (int, float)) else None}}


def _site_task_means(obs) -> dict:
    """{{task: mean}} from (task_id, value or None) pairs, by the site's rule
    (framework/report.py::apply_unscoreable_policy + collapse_trials) on these observations: an
    unscoreable value counts 0.0 when its task has a scored value, and a task with no scored
    value is left out (an orphan)."""
    obs = list(obs)
    scored = {{t for t, v in obs if v is not None}}
    per_task: dict = {{}}
    for t, v in obs:
        if t in scored:
            per_task.setdefault(t, []).append(0.0 if v is None else v)
    return {{t: sum(v) / len(v) for t, v in per_task.items()}}


def _task_means(results: list[dict]) -> dict:
    """One observation per task (the site's estimand): see _site_task_means. Failed calls are
    not in ``results``: they are the provider's failure and left out, as on the site."""
    return _site_task_means((r["task_id"], r["primary"]) for r in results)


def _score(results: list[dict]):
    """The leaderboard number: the mean of per-task means, as on our site. Not the mean over
    pooled calls, which weights a task by how many of its trials succeeded (d-694c33)."""
    means = list(_task_means(results).values())
    return sum(means) / len(means) if means else None


def _report(df_len: int, results: list[dict], failed_by_task: dict | None = None) -> dict:
    """What the leaderboard number leaves out (consult 2026-11-08): a 95% interval for the
    printed score (over per-task means, centred on that score), the Brier score of stated
    confidence, and the failed calls, scored both ways. Every number names its estimand."""
    scored = [r for r in results if r["primary"] is not None]
    failed = df_len - len(results)
    task_means = _task_means(results)
    means = list(task_means.values())
    mean = _score(results)
    if len(means) > 1:
        sd = math.sqrt(sum((x - mean) ** 2 for x in means) / (len(means) - 1))
        half = 1.96 * sd / math.sqrt(len(means))
    else:
        half = None
    briers = [r["brier"] for r in scored if r["brier"] is not None]
    # Failed calls scored 0, still one observation per task and the same unscoreable rule: a
    # task's failed trials join its denominator as 0.0 (so its unscoreable trials count 0.0
    # too). A task with only unscoreable trials stays out.
    worst = None
    failed_by_task = failed_by_task or {{}}
    if scored or failed:
        obs = [(r["task_id"], r["primary"]) for r in results]
        obs += [(t, 0.0) for t, k in failed_by_task.items() for _ in range(k)]
        vals = list(_site_task_means(obs).values())
        worst = sum(vals) / len(vals) if vals else None
    return {{"arena_id": ARENA_ID, "task_set": TASK_SET, "split": SPLIT, "calls": df_len,
            "scored_calls": len(scored), "unscoreable_calls": len(results) - len(scored),
            "failed_calls": failed, "failed_share": failed / df_len if df_len else 0.0,
            "mean": mean, "ci95_half_width": half,
            "ci95_low": None if half is None else mean - half,
            "ci95_high": None if half is None else mean + half,
            "tasks_in_interval": len(means),
            "pooled_call_mean": (sum(x["primary"] for x in scored) / len(scored)) if scored else None,
            "brier": (sum(briers) / len(briers)) if briers else None, "brier_n": len(briers),
            "score_if_failed_calls_scored_0": worst,
            "estimands": {{"mean": ("mean of per-task means; an unscoreable trial is 0.0 when its task "
                                   "was scored (the site's rule, this model's trials only)"),
                          "ci95": "normal interval over per-task means, centred on mean",
                          "pooled_call_mean": "mean over scored calls (not the score)",
                          "brier": "mean over scored calls that stated a confidence",
                          "score_if_failed_calls_scored_0": "as mean, with failed trials as 0.0"}}}}


@kbench.task(name={main_name!r}, description={description!r})
def msa_arena(llm) -> float:
    rows = [{{"task_id": t["task_id"], "prompt": t["prompt"], "trial": k}}
            for t in TASKS for k in range(TRIALS)]
    df = pd.DataFrame(rows)
    # No kbench.client.enable_cache(): its key ignores the model, so a second model in
    # the same session was handed the first model's cached answers (caught by
    # test_sdk_task_scores_a_perfect_model_1_and_a_junk_model_0, 2026-11-04). No
    # max_attempts either: the SDK forces 1 inside a parent task; msa_item retries.
    runs = msa_item.evaluate(llm=[llm], evaluation_data=df, on_failure="continue")
    results = [dict(r.result) for r in runs.completed_runs]
    failed = len(df) - len(results)
    done: dict = {{}}
    for x in results:
        done[x["task_id"]] = done.get(x["task_id"], 0) + 1
    failed_by_task = {{t["task_id"]: TRIALS - done.get(t["task_id"], 0) for t in TASKS
                      if TRIALS - done.get(t["task_id"], 0) > 0}}
    scored = [x["primary"] for x in results if x["primary"] is not None]
    print(f"{{ARENA_ID}} {{SPLIT}}: {{len(df)}} calls; {{len(scored)}} scored; "
          f"{{len(results) - len(scored)}} unscoreable (0.0 when the task was scored, else left out); "
          f"{{failed}} failed calls (left out)")
    # One machine-readable line per run: the interval, Brier and failure share the
    # leaderboard number does not show. Printed before any refusal below, so a refused
    # run still says what it saw.
    print("MSA_REPORT " + json.dumps(_report(len(df), results, failed_by_task)))
    if failed > MAX_FAILED_SHARE * len(df):
        raise RuntimeError(f"{{failed}} of {{len(df)}} model calls failed after {{CALL_ATTEMPTS}} attempts: "
                           "too many to report a score. Re-run this task.")
    if not scored:
        raise RuntimeError("no task could be scored; refusing to report 0.0 for a run that measured nothing")
    return _score(results)


if __name__ == "__main__":  # a notebook cell and `python task.py` both run as __main__
    msa_arena.run(kbench.llm)
'''


def _write_notebook(py_path: Path, main_name: str) -> None:
    """The same code as one notebook cell, plus Kaggle's required `%choose` cell."""
    def cell(src: str) -> dict:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": src.splitlines(keepends=True)}

    nb = {"cells": [cell(py_path.read_text(encoding="utf-8")), cell("%choose msa_arena\n")],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    py_path.with_suffix(".ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")


def no_effort_floors(arena_id: str, task_set: str) -> dict:
    """{strategy: mean public score} for the probe's TRIVIAL strategies and CUES ("cue:<name>"),
    scored by the site scorer on the public split; {} for an arena without a probe."""
    from framework import validity
    if not (arenas_root() / arena_id / validity.PROBE_FILE).exists():
        return {}
    fx = validity.load(arena_id, task_set=task_set)
    out = {name: round(validity.mean(fx.run(lambda e, g, fn=fn: fn(e))), 4)
           for name, fn in (getattr(fx.probe, "TRIVIAL", {}) or {}).items()}
    out.update({f"cue:{name}": round(validity.mean(fx.run(lambda e, g, fn=fn: fn(e))), 4)
                for name, fn in (getattr(fx.probe, "CUES", {}) or {}).items()})
    return out


#: Kaggle refuses a task whose name or description is longer than this (push status
#: VALIDATION_FAILED, 2026-11-08: p-curve's six floors made its description too long).
KAGGLE_TEXT_MAX = 255


def _kaggle_description(arena_id: str, task_set: str, label: str, n_tasks: int, floors: dict | None) -> str:
    """The task description: every no-effort floor when they fit in KAGGLE_TEXT_MAX, else the
    highest one (the bar a model must clear) and a pointer to MANIFEST.json, which lists all."""
    base = (f"Meta Science Arena {arena_id} ({task_set}), {label} split, {n_tasks} tasks. "
            "Scored by the arena's published scorer. https://metasciencearena.app")
    if not floors:
        return base
    # A one-line cue is not a no-effort strategy: it needs part of the work done (p-curve's
    # mean-p rule needs every p-value computed), so it is never listed as a floor (Opus 5.5,
    # 2026-11-09: p-curve's description called a cue scoring 1.00 its "no-effort floor").
    trivial = {k: v for k, v in floors.items() if not k.startswith("cue:")}
    cue_note = " One-line cue scores: MANIFEST.json." if len(trivial) < len(floors) else ""
    if not trivial:
        return base + cue_note
    full = base + " No-effort floors (public split): " + "; ".join(
        f"{k} {v:.2f}" for k, v in sorted(trivial.items())) + "." + cue_note
    if len(full) <= KAGGLE_TEXT_MAX:
        return full
    top = max(trivial, key=trivial.get)
    where = "all, and cue scores, in MANIFEST.json" if cue_note else "all in MANIFEST.json"
    short = base + f" Highest no-effort floor (public split): {top} {trivial[top]:.2f}; {where}."
    if len(short) > KAGGLE_TEXT_MAX:
        raise ExportRefused(f"{arena_id}: the Kaggle task description is {len(short)} characters "
                            f"even shortened (Kaggle allows {KAGGLE_TEXT_MAX})")
    return short


#: What every bundle states about itself (d-1c0c10, consult 2026-11-08 scoring-validity).
KNOWN_LIMITATIONS = (
    "The score is agreement with an answer key computed by our generator and scorer, both published; "
    "it is not an independent measure of the skill.",
    "The no-effort floors and one-line cue scores in this MANIFEST are measured on the public split "
    "with this scorer; read every score against them.",
    "Request conditions differ from our site's (see model_call), so a Kaggle score and a site score "
    "of the same model are not interchangeable even where the scoring is identical.",
    "Read the private split through `private_split`: a generated arena's private split is a fresh draw "
    "of the same public generator under a secret seed (unseen instances, not held-out data); where "
    "`private_split` says held-out, it is frozen material that is not published.",
    "Pass-bar evidence for the arena is self-attested by the operator (framework/pass_bars.py "
    "SELF_ATTESTED).",
)


def private_split_nature(arena_id: str) -> tuple[str, str]:
    """(short label, sentence) for what the arena's private split is.

    Only an arena whose arena.yaml names a `real_holdout_dir` that holds material on this
    machine has held-out data; every other private split is a fresh draw of the published
    generator (and its published catalogs) under a secret seed (d-1c0c10)."""
    decl = ((load_arena(arenas_root() / arena_id)["manifest"].get("benchmark_splits") or {}).get("private") or {})
    real = decl.get("real_holdout_dir")
    if real and str(real).startswith("custody:"):
        # Held-out material kept in article-finder custody (citation-claim-fidelity, manuscript-*):
        # it is never under the arena dir, so the declaration is the evidence. Treating it as a
        # missing local dir labelled a real held-out split "not held-out data" (review 2026-11-18).
        d = None
        held = True
    else:
        d = arenas_root() / arena_id / real if real else None
        held = d is not None and d.is_dir() and any(d.iterdir())
    if held:
        return ("held-out", "held-out material: tasks built from data that is not published.")
    return ("fresh draw", "a fresh draw of the published generator under a secret seed: its instances are "
            "not published, but it is not held-out data. The generator, its catalogs and the "
            "revealed split are public.")


def _write_task(bundle: Path, *, arena_id: str, task_set: str, split: str, n_tasks: int,
                trials: int, filename: str, floors: dict | None = None) -> Path:
    slug = slug_for(arena_id)
    label = "public (revealed)" if split == "revealed" else f"private ({private_split_nature(arena_id)[0]})"
    main_name = f"Meta Science Arena: {arena_id} {task_set}" + ("" if split == "revealed" else " (private)")
    if len(main_name) > KAGGLE_TEXT_MAX:
        raise ExportRefused(f"{arena_id}: Kaggle task name longer than {KAGGLE_TEXT_MAX} characters")
    py = bundle / filename
    py.write_text(_TASK_PY.format(
        arena_id=arena_id, task_set=task_set, split=split, split_label=label, n_tasks=n_tasks,
        trials=trials, data_stem=f"{slug}.{task_set}.{split}", exporter_version=EXPORTER_VERSION,
        item_name=f"msa {arena_id} {split} item", main_name=main_name,
        description=_kaggle_description(arena_id, task_set, label, n_tasks, floors),
    ), encoding="utf-8")
    _write_notebook(py, main_name)
    return py


def _write_data(data_dir: Path, slug: str, task_set: str, split: str, tasks: list[dict], answers: dict) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / f"{slug}.{task_set}.{split}.tasks.json").write_text(
        json.dumps(tasks, indent=1, ensure_ascii=False), encoding="utf-8")
    (data_dir / f"{slug}.{task_set}.{split}.answers.json").write_text(
        json.dumps(answers, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")


_ISOLATED_SCORER = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from msa_bundle.score_path import score_reply
items = json.loads(open(sys.argv[2], encoding="utf-8").read())
print(json.dumps([score_reply(reply, gold).get("primary") for reply, gold in items]))
"""


def score_in_isolation(bundle: Path, items: list[tuple[str, dict]]) -> list:
    """Score (reply, gold) pairs with the bundle in a fresh ``python -I``, as on Kaggle.

    ``-I`` drops PYTHONPATH, the user site and the script directory, and the working
    directory is the bundle, so neither ``framework`` nor ``arenas`` can be imported:
    a scorer that needs our repository fails here exactly as it would on Kaggle.
    """
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        payload = Path(tmp) / "items.json"
        payload.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run([sys.executable, "-I", "-c", _ISOLATED_SCORER, str(bundle), str(payload)],
                              cwd=str(bundle), capture_output=True, text=True, encoding="utf-8",
                              timeout=600)
    if proc.returncode != 0:
        last = (proc.stderr.strip().splitlines() or ["(no output)"])[-1]
        raise RuntimeError(last)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _proof_answers(arena_id: str, task_set: str | None, answers: dict) -> dict[str, str]:
    """{task_id: a reply that should score full marks}: the arena's validity-probe oracle.

    Before 2026-11-08 the proof sent each task's GOLD object as the reply; gold is not an
    answer (other keys, other nesting, no confidence), so every one failed the answer
    schema and the proof compared 0 with 0 without ever running a scorer (tier-3 consult,
    Sol 6.1). An arena without a probe falls back to gold, and the caller then requires
    at least one non-zero score.
    """
    from framework import validity

    if not (arenas_root() / arena_id / validity.PROBE_FILE).is_file():
        return {tid: json.dumps(g, ensure_ascii=False) for tid, g in answers.items()}
    fx = validity.load(arena_id, task_set=task_set)
    envs = {e["task_id"]: e for e in fx.envs}
    return {tid: json.dumps(fx.probe.oracle(envs[tid], fx.gold[tid]), ensure_ascii=False)
            for tid in answers if tid in envs}


def _prove_self_contained(bundle: Path, arena_id: str, answers: dict, *, task_set: str | None = None) -> None:
    """The bundle must import AND score outside our repository, identically to inside it.

    Probes every public task with two replies (the arena's oracle answer, and junk) in an
    isolated interpreter and in this one; any exception or any difference means Kaggle
    would score differently from us, so the bundle is deleted and refused. A proof in
    which no reply scores above 0 ran no scorer and is refused too; with a probe, every
    oracle reply must score 1.0. The power-review
    scorers import the PowerBench engine from our tree; this is what catches them.
    """
    good = _proof_answers(arena_id, task_set, answers)
    has_probe = (arenas_root() / arena_id / "validity_probe.py").is_file()
    items, oracle_at = [], []
    for tid in sorted(answers):
        if tid in good:
            oracle_at.append((len(items), tid))
            items.append((good[tid], answers[tid]))
        items.append(("I cannot answer that.", answers[tid]))
    try:
        isolated = score_in_isolation(bundle, items)
        sys.path.insert(0, str(bundle))
        try:
            for name in [m for m in sys.modules if m == "msa_bundle" or m.startswith("msa_bundle.")]:
                del sys.modules[name]
            from msa_bundle.score_path import score_reply

            local = [score_reply(r, g).get("primary") for r, g in items]
        finally:
            sys.path.remove(str(bundle))
            for name in [m for m in sys.modules if m == "msa_bundle" or m.startswith("msa_bundle.")]:
                del sys.modules[name]
    except Exception as exc:  # noqa: BLE001 - any failure is a refusal, reported verbatim
        shutil.rmtree(bundle, ignore_errors=True)
        raise ExportRefused(
            f"REFUSING to export {arena_id}: its scoring code does not run outside our repository "
            f"({type(exc).__name__}: {exc}). Kaggle would crash on it.") from None
    if isolated != local:
        shutil.rmtree(bundle, ignore_errors=True)
        raise ExportRefused(f"REFUSING to export {arena_id}: the bundle scores differently outside our "
                            "repository than inside it.")
    # With a probe, every oracle reply must earn full marks (Sonnet 5.5, 2026-11-09: "any
    # reply above 0" let a scorer that half-credits the oracle through).
    short = [tid for i, tid in oracle_at if not (isinstance(local[i], (int, float)) and abs(local[i] - 1.0) < 1e-9)]
    if has_probe and short:
        shutil.rmtree(bundle, ignore_errors=True)
        raise ExportRefused(f"REFUSING to export {arena_id}: the probe's oracle answer scores below 1.0 on "
                            f"{len(short)} task(s) ({short[:3]}); the key, the probe or the scorer is wrong.")
    if not any(isinstance(x, (int, float)) and x > 0 for x in local):
        shutil.rmtree(bundle, ignore_errors=True)
        raise ExportRefused(f"REFUSING to export {arena_id}: no reply in the self-containment proof scored "
                            "above 0, so the proof ran no scorer (its correct answers fail the answer format).")


def export_arena(arena_id: str, task_set: str, out_dir: Path, *,
                 prompt_template: Path | None = None, with_private: bool = False,
                 trials: int = 1) -> int:
    """Write the bundle for one arena. Returns the number of PUBLIC tasks."""
    if with_private:
        try:
            Path(out_dir).resolve().relative_to(repo_root().resolve())
        except ValueError:
            pass
        else:
            raise ExportRefused(
                f"REFUSING: --with-private writes held-out answers; give an --out outside the repository "
                f"(got {out_dir}). Held-out gold never lands in the project tree, gitignored or not.")
    arena_dir = arenas_root() / arena_id
    arena = load_arena(arena_dir)
    prompt_path = resolve_site_prompt(arena_id, task_set, explicit=Path(prompt_template) if prompt_template else None)
    template = prompt_path.read_text(encoding="utf-8")  # same read as the adapters' prepare()
    if "{{INPUT_TEXT}}" not in template:
        raise ExportRefused(f"REFUSING: {prompt_path} has no {{{{INPUT_TEXT}}}} slot.")

    public_tasks, public_answers = _collect(arena_id, task_set, "revealed", template)
    private = _collect(arena_id, task_set, "private", template) if with_private else None

    slug = slug_for(arena_id)
    bundle = out_dir / slug
    if bundle.exists():
        shutil.rmtree(bundle)
    pkg = bundle / "msa_bundle"
    pkg.mkdir(parents=True)
    sources = {
        "answer_parse.py": Path(__file__).with_name("answer_parse.py"),
        "scorer.py": arena_dir / "scorer.py",
        "output.schema.json": output_schema_path_for(arena, task_set),
        "findings.schema.json": schema_path("findings.schema.json"),
    }
    for name, src in sources.items():
        shutil.copyfile(src, pkg / name)
    (pkg / "__init__.py").write_text('"""Meta Science Arena scoring bundle (generated)."""\n', encoding="utf-8")
    (pkg / "score_path.py").write_text(_SCORE_PATH.format(arena_id=arena_id), encoding="utf-8")
    _write_data(bundle / "data", slug, task_set, "revealed", public_tasks, public_answers)
    _prove_self_contained(bundle, arena_id, public_answers, task_set=task_set)
    floors = no_effort_floors(arena_id, task_set)
    _write_task(bundle, arena_id=arena_id, task_set=task_set, split="revealed",
                n_tasks=len(public_tasks), trials=trials, filename="task.py", floors=floors)

    # The arena's generator_fingerprint hashes BOTH splits, so with the open generator it
    # tests a guessed private seed; it is not uploaded (consult 2026-11-08). The bundle
    # names a hash of its own public tasks instead.
    public_fp = "sha256:" + hashlib.sha256("\n".join(
        f"{t['task_id']}\t{hashlib.sha256(t['prompt'].encode('utf-8')).hexdigest()}"
        for t in sorted(public_tasks, key=lambda t: t["task_id"])).encode("utf-8")).hexdigest()

    def rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(repo_root().resolve()).as_posix()
        except ValueError:
            return p.name  # never a local absolute path in a file we upload

    manifest = {
        "exporter_version": EXPORTER_VERSION,
        "arena_id": arena_id,
        "task_set": task_set,
        "public_tasks_sha256": public_fp,
        "prompt_template": {"path": rel(prompt_path), "sha256": _sha256(prompt_path),
                            "sha256_lf": _sha256_lf(prompt_path)},
        "bundle_files": {name: {"source": rel(src), "sha256": _sha256(src)} for name, src in sources.items()},
        "splits": {"revealed": len(public_tasks)},
        # Scores of strategies that never work the task, on the public split with this scorer:
        # the floor every leaderboard number is read against. cue_scores: one-line rules that
        # need part of the work done (not floors; the documents state the high ones).
        "floors": {k: v for k, v in floors.items() if not k.startswith("cue:")},
        "cue_scores": {k[len("cue:"):]: v for k, v in floors.items() if k.startswith("cue:")},
        "trials_default": trials,
        "model_call": ("llm.prompt(prompt, seed=<trial number>) with kaggle-benchmarks defaults otherwise: no reasoning level, "
                       "no max_tokens; the Model Proxy model sends temperature=None (support_temperature=False "
                       "in kaggle_benchmarks 0.6.2), and kaggle-benchmarks drops the seed for google/*, several "
                       "openai/* and newer grok models (proxy_openai._should_remove_seed), so their trials "
                       "repeat one request at the provider's defaults. Our site's calls set their own max_tokens/effort per "
                       "player, so the request conditions differ even where the scoring is identical."),
        "failure_policy": ("unreadable / off-format / failed-scoring answer = 0.0; a call failing 3 attempts "
                           "is left out (no score if more than 5% fail); scorer primary None is 0.0 when another trial "
                           "of the task scored, else the task is left out. Follows "
                           "framework/report.py::apply_unscoreable_policy (this model's trials only: the site "
                           "also zeroes a task another player scored) and framework/timeouts.py."),
        "known_limitations": KNOWN_LIMITATIONS,
    }

    if private is not None:
        p_tasks, p_answers = private
        pdir = out_dir / f"{slug}-private"
        if pdir.exists():
            shutil.rmtree(pdir)
        _write_data(pdir / "data", slug, task_set, "private", p_tasks, p_answers)
        (pdir / "MANIFEST.json").write_text(json.dumps(
            {**{k: manifest[k] for k in ("exporter_version", "arena_id", "task_set", "prompt_template")},
             "seed_source": ("kaggle-only" if _kaggle_private_seed(arena_dir, task_set) is not None
                             else "site private split"),
             "splits": {"private": len(p_tasks)},
             "private_split": private_split_nature(arena_id)[1],
             "note": "Private split. Upload ONLY as a separate private Kaggle dataset shared with "
                     "kaggle-admin-benchmarks; never commit or publish."}, indent=1), encoding="utf-8")
        _write_task(bundle, arena_id=arena_id, task_set=task_set, split="private",
                    n_tasks=len(p_tasks), trials=trials, filename="task_private.py", floors=floors)
        manifest["splits"]["private"] = len(p_tasks)
        manifest["private_split"] = private_split_nature(arena_id)[1]

    (bundle / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return len(public_tasks)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="framework export-kaggle", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    args = ap.parse_args(argv)
    return run_from_args(args)


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--arena", required=True)
    ap.add_argument("--task-set", default=None, help="Default: the arena's current task set.")
    ap.add_argument("--out", type=Path, default=Path("build/kaggle"))
    ap.add_argument("--prompt", type=Path, default=None,
                    help="Prompt template with {{INPUT_TEXT}}; default: the one the arena's model players use.")
    ap.add_argument("--with-private", action="store_true",
                    help="Also write the held-out split as a separate private dataset (needs the secret seed and an --out outside the repository).")
    ap.add_argument("--trials", type=int, default=1, help="Default trials per task in the task notebook.")
    ap.add_argument("--allow-known-defects", action="store_true",
                    help="Export although the arena's scoring-validity probe is missing or lists known defects. "
                         "For private test uploads only; never for a public launch.")


def current_task_set(arena_id: str) -> str:
    """The arena's current task set (the one new runs and the leaderboard use)."""
    return resolve_task_set_version(load_arena(arenas_root() / arena_id)["manifest"])


def validity_gate(arena_id: str, task_set: str | None = None) -> list[str]:
    """Why this arena may not be released to Kaggle; empty = no recorded validity problem.

    Both seats of the 2026-11-08 consult: a launch arena must have a scoring-validity probe
    and no known defect. A probe that runs and a defect list that is empty are necessary,
    not sufficient - the probe's checks still have to pass in QA. ``DISCLOSED_LIMITS`` (a cue
    or identifier that predicts the key, stated in the arena README and the release document)
    do not block: they limit difficulty, they do not make a score wrong.
    """
    from framework import validity
    probe_path = arenas_root() / arena_id / validity.PROBE_FILE
    if not probe_path.exists():
        return [f"{arena_id} has no {validity.PROBE_FILE}: its scoring has never been validated"]
    probe = validity._load_probe(arenas_root() / arena_id)
    # A probe validates one task set: its TASK_SET, else the arena's current set. Exporting
    # any other set ships a key nobody probed (stats-extraction: probe v7, current v6, 2026-11-12).
    probed = getattr(probe, "TASK_SET", None) or current_task_set(arena_id)
    if task_set and task_set != probed:
        return [f"{arena_id}: its validity probe covers task set {probed}, not {task_set}"]
    known = getattr(probe, "KNOWN_DEFECTS", {}) or {}
    return [f"{arena_id}: known scoring defect {debt} ({check})" for check, debt in sorted(known.items())]


def run_from_args(args) -> int:
    task_set = args.task_set or current_task_set(args.arena)
    problems = validity_gate(args.arena, task_set)
    if problems and not args.allow_known_defects:
        sep = chr(10) + "  "
        raise ExportRefused("REFUSING to export for Kaggle:" + sep + sep.join(problems)
                            + chr(10) + "(--allow-known-defects is for private test uploads only)")
    n = export_arena(args.arena, task_set, args.out, prompt_template=args.prompt,
                     with_private=args.with_private, trials=args.trials)
    print(f"exported {n} public task(s) for {args.arena} to {args.out / slug_for(args.arena)}"
          + (" (+ private split in a separate directory)" if args.with_private else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
