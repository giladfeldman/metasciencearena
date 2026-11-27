"""Prove a Kaggle bundle scores exactly like our site, on real stored model replies.

For every stored raw reply on the arena's PUBLIC split whose call used the bundle's
prompt (same template sha256), the reply is scored three ways:

  site    framework/runner.py::_play_one, the code that writes our run records, fed
          the stored reply through a stub adapter that parses it the way the
          original adapter did, with the gold straight from the generator;
  bundle  the exported msa_bundle/score_path.py run in an ISOLATED interpreter
          (``python -I`` from the bundle directory: no repository on the path), with
          the gold read back from the bundle's JSON, exactly as Kaggle would run it;
  record  the score stored in the run record when the reply was first scored.

All three must agree for every reply, and the comparison is repeated on variants of
each reply (code-fenced, prose before and after, a closed reasoning block before it),
the shapes a reply through Kaggle's Model Proxy may take. ``record`` disagreeing means
the scorer changed after the run; that also fails, because the published number would
then not be the one Kaggle reproduces.

Optionally (``--sdk``) the bundle's own Kaggle task is executed in the real
kaggle-benchmarks SDK with a stand-in model that returns the stored replies, so the
number the SDK records is checked against the mean of the ``bundle`` scores.

Only stored public replies are used; held-out replies are never kept in this
repository (they are redacted), and this tool never calls a model.

``--server-run DIR --bundle DIR`` instead checks a run Kaggle's own server made: every
reply its model gave is re-scored here and must equal the score the server stored
(``compare_server_run``; fails closed on missing tasks, uneven calls, a non-finite score,
an aggregate that is not the mean, or nothing compared).
"""
from __future__ import annotations

import argparse
import copy
import gzip
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

from framework.discovery import load_arena, output_schema_path_for
from framework.export_kaggle import current_task_set, export_arena, repo_root, score_in_isolation, slug_for
from framework.paths import arenas_root

#: Raw-reply shapes this tool can turn back into the text the adapter parsed.
_SUPPORTED_API_TYPES = {"anthropic-messages", "openai-chat-completions", "cli:claude"}


def _reply_text(raw: object, api_type: str) -> str | None:
    if not isinstance(raw, dict):
        return None
    if api_type == "anthropic-messages":
        from players.adapters.anthropic_api import text_of

        return text_of(raw)
    if api_type == "openai-chat-completions":
        try:
            return raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return None
    if api_type == "cli:claude":
        # `claude --print --output-format json`: the answer is the envelope's `result`, the text
        # SubprocessCliAdapter._unwrap_claude_envelope hands to the answer reader.
        try:
            env = json.loads(raw["cli"]["stdout"])
        except (KeyError, TypeError, ValueError):
            return None
        return env.get("result") if isinstance(env, dict) and isinstance(env.get("result"), str) else None
    return None


#: Reply shapes a Model Proxy reply may take that our stored Anthropic replies do not.
_VARIANTS = {
    "fenced": lambda t: "```json\n" + t + "\n```",
    "prose": lambda t: "Here is my assessment.\n\n" + t + "\n\nLet me know if you need more.",
    "think": lambda t: "<think>Draft: {\"records\": []}. Let me check again.</think>\n" + t,
}


def _site_scorer(arena_id: str, task_set: str):
    """A callable (envelope, ground_truth, reply_text) -> score, via the runner itself."""
    from jsonschema import Draft202012Validator

    from framework import runner
    from framework.player_adapter import PlayerAdapter, _extract_json_value

    arena_dir = arenas_root() / arena_id
    arena = load_arena(arena_dir)
    scorer_mod = runner._import_arena_module(arena_dir, "scorer")
    validator = Draft202012Validator(json.loads(output_schema_path_for(arena, task_set).read_text(encoding="utf-8")))

    class _Replay(PlayerAdapter):
        reply = ""

        def play_task(self, envelope, *, timeout_s):
            # What AnthropicAPIAdapter._parse / OpenAICompatibleAdapter do with a reply.
            return _extract_json_value(self.reply)

    adapter = _Replay(player_id="kaggle-replay", player_version="0", player_type="model",
                      confidence_strategy="native", deterministic=False)
    entry = {"player_id": "kaggle-replay", "player_version": "0", "player_type": "model"}

    def score(envelope, ground_truth, reply):
        adapter.reply = reply
        record = runner._play_one(envelope, ground_truth, entry, adapter, scorer_mod, validator, 60,
                                  arena_id, trials=1, seed=0, split="revealed")
        return record["score"]

    return score


def replay(arena_id: str, task_set: str, *, workdir: Path, sdk: bool = False, verbose: bool = False) -> dict:
    export_arena(arena_id, task_set, workdir)
    bundle = workdir / slug_for(arena_id)
    manifest = json.loads((bundle / "MANIFEST.json").read_text(encoding="utf-8"))
    prompt_sha = manifest["prompt_template"]["sha256_lf"]  # the site's (CRLF-normalised) hash
    answers = json.loads((bundle / "data" / f"{slug_for(arena_id)}.{task_set}.revealed.answers.json").read_text(encoding="utf-8"))
    site_score = _site_scorer(arena_id, task_set)

    from framework import runner

    arena_dir = arenas_root() / arena_id
    generator = runner._import_arena_module(arena_dir, "generator")
    arena = load_arena(arena_dir)
    seed = (((arena["manifest"].get("benchmark_splits") or {}).get("revealed") or {}).get("seed")) or 0
    envelopes = {}
    for env in generator.generate(task_set, seed, split="revealed"):
        if env.get("visibility") == "public":
            envelopes[env["task_id"]] = env
            generator.ground_truth(env["task_id"])  # keep generator caches in step with the runner

    cc_dir = repo_root() / "run_env" / "call_configs"
    stats = {"arena": arena_id, "task_set": task_set, "replies": 0, "site_eq_bundle": 0,
             "record_eq_bundle": 0, "variant_checks": 0, "skipped": {}, "mismatches": [],
             "record_diffs": [], "players": {}}
    pending: list[dict] = []

    def skip(reason):
        stats["skipped"][reason] = stats["skipped"].get(reason, 0) + 1

    for sidecar in sorted((arena_dir / "runs" / task_set).glob("*__revealed__*.raw.jsonl.gz")):
        run_file = sidecar.with_name(sidecar.name.replace(".raw.jsonl.gz", ".jsonl"))
        if not run_file.is_file():
            skip("raw file without run file")
            continue
        records = {}
        for line in run_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                records[(rec.get("run_id"), rec["task_id"])] = rec
        with gzip.open(sidecar, "rt", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                cc_path = cc_dir / f"{row.get('call_config_sha256')}.json"
                if not cc_path.is_file():
                    skip("call_config missing")
                    continue
                cc = json.loads(cc_path.read_text(encoding="utf-8"))
                if cc.get("prompt_template_sha256") != prompt_sha:
                    skip("different prompt template")
                    continue
                if cc.get("api_type") not in _SUPPORTED_API_TYPES:
                    skip(f"api_type {cc.get('api_type')}")
                    continue
                text = _reply_text(row.get("raw_response"), cc["api_type"])
                tid = row["task_id"]
                rec = records.get((row.get("run_id"), tid))
                env = envelopes.get(tid)
                if text is None or rec is None or env is None:
                    skip("reply, record or task not found")
                    continue
                if rec.get("input_hash") != runner._hash_input(env):
                    skip("task input changed since the run")
                    continue
                native_gt = copy.deepcopy(generator.ground_truth(tid))
                s_rec = (rec.get("score") or {}).get("primary", 0.0)
                pending.append({"player": row["player_id"], "task": tid, "text": text, "record": s_rec,
                                "site": site_score(env, native_gt, text)["primary"],
                                "variants": {k: site_score(env, copy.deepcopy(generator.ground_truth(tid)),
                                                           f(text))["primary"] for k, f in _VARIANTS.items()}})

    # The bundle leg, all replies and variants in one isolated interpreter.
    items = []
    for row in pending:
        items.append((row["text"], answers[row["task"]]))
        items.extend((f(row["text"]), answers[row["task"]]) for f in _VARIANTS.values())
    iso = score_in_isolation(bundle, items) if items else []
    k = 1 + len(_VARIANTS)
    for n, row in enumerate(pending):
        got = iso[n * k:(n + 1) * k]
        s_bundle = got[0]
        stats["replies"] += 1
        p = stats["players"].setdefault(row["player"], {"replies": [], "scores": []})
        p["replies"].append((row["task"], row["text"]))
        p["scores"].append(s_bundle)  # None = unscoreable (the site's rule: site_task_means)
        if row["site"] == s_bundle:
            stats["site_eq_bundle"] += 1
        else:
            stats["mismatches"].append({"player": row["player"], "task": row["task"],
                                        "site": row["site"], "bundle": s_bundle})
        for (name, site_v), bundle_v in zip(row["variants"].items(), got[1:]):
            stats["variant_checks"] += 1
            if site_v != bundle_v:
                stats["mismatches"].append({"player": row["player"], "task": row["task"], "variant": name,
                                            "site": site_v, "bundle": bundle_v})
        if row["record"] is not None and s_bundle is not None and abs(float(row["record"]) - float(s_bundle)) < 1e-12:
            stats["record_eq_bundle"] += 1
        else:
            stats["record_diffs"].append({"player": row["player"], "task": row["task"],
                                          "record": row["record"], "bundle": s_bundle})

    if sdk:
        stats["sdk"] = _sdk_check(bundle, stats["players"], n_tasks=len(answers))
    # tasks any replayed player scored: on the site an unscoreable answer to one of them is 0.0
    scored_any = {task for p in stats["players"].values()
                  for (task, _), x in zip(p["replies"], p["scores"]) if x is not None}
    for p in stats["players"].values():
        replies = p.pop("replies")
        p["n"] = len(replies)
        # One observation per task, as on the site: a task with a pretest and a full-run
        # reply counts once (the mean of its replies), not twice (d-694c33 class).
        means = list(site_task_means(((task, x) for (task, _), x in zip(replies, p["scores"])),
                                     scored_elsewhere=scored_any).values())
        p["mean"] = sum(means) / len(means) if means else None
        p["mean_estimand"] = ("mean of per-task means over stored replies; unscoreable = 0.0 when any "
                              "replayed player scored the task (the site's rule over the replayed players)")
        del p["scores"]
    return stats


def _sdk_check(bundle: Path, players: dict, *, n_tasks: int) -> dict:
    """Run the bundle's real Kaggle task with a stand-in model replaying one player.

    Picks the first player whose stored replies cover every public task. A task with two
    stored replies (a pretest and the full run) is sent the later one; the expected score is
    the bundle's mean over exactly the replies sent, so the SDK-recorded score must equal it.
    """
    import os

    pick = next(((pid, p) for pid, p in players.items()
                 if len({t for t, _ in p["replies"]}) == n_tasks), None)
    if pick is None:
        return {"ran": False, "reason": "no player with a stored reply for every public task"}
    pid, p = pick
    by_task = dict(p["replies"])

    saved_env = {k: os.environ.get(k) for k in ("MSA_BUNDLE_DIR", "MSA_TRIALS")}
    os.environ["MSA_BUNDLE_DIR"] = str(bundle)
    os.environ["MSA_TRIALS"] = "1"
    old_cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as run_dir:
        os.chdir(run_dir)  # the SDK writes its task/run files to the working directory
        try:
            spec = importlib.util.spec_from_file_location("_msa_kaggle_task", bundle / "task.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            # Two tasks may share one prompt (prereg-extraction-v1 has a duplicate pair); the
            # stand-in can only answer the prompt, so it sends the FIRST such task's reply to
            # both, and the expected score is computed for exactly what it sent.
            prompt_to_task: dict[str, str] = {}
            for t in module.TASKS:
                prompt_to_task.setdefault(t["prompt"], t["task_id"])
            sent = [(by_task[prompt_to_task[t["prompt"]]], module.ANSWERS[t["task_id"]]) for t in module.TASKS]

            from kaggle_benchmarks.actors.llms import LLMChat  # noqa: F401 - SDK present

            class _StoredReplies:
                """Stand-in model: returns the stored reply for the prompt it is sent."""
                name = f"replay:{pid}"

                def prompt(self, message, **_kw):
                    return by_task[prompt_to_task[message]]

            run = module.msa_arena.run(_StoredReplies())
            sdk_score = float(run.result)
        finally:
            os.chdir(old_cwd)
            for k, v in saved_env.items():  # never leak the bundle path into later runs
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    vals = [x for x in score_in_isolation(bundle, sent) if x is not None]
    expected = sum(vals) / len(vals)
    return {"ran": True, "player": pid, "sdk_score": sdk_score, "expected": expected,
            "shared_prompts": len(module.TASKS) - len(prompt_to_task),
            "equal": abs(sdk_score - expected) < 1e-12, "status": str(getattr(run, "status", ""))}


# --------------------------------------------------------------------------- server runs
def _item_value(result: dict):
    """(kind, value) of one item's stored result: a number, None (unscoreable), or an error."""
    if "dictResult" in result or "dict_result" in result:
        d = result.get("dictResult", result.get("dict_result")) or {}
        v = d.get("primary")
        return ("dict", None if v is None else float(v))
    if "numericResult" in result or "numeric_result" in result:
        nr = result.get("numericResult", result.get("numeric_result")) or {}
        # proto3 JSON omits a zero value: {"numericResult": {}} is a score of 0.0.
        return ("numeric", float(nr.get("value", 0.0)))
    raise ValueError(f"item result has no numeric or dict value: {sorted(result)}")


def _parts_text(content: dict) -> str:
    return "".join(p.get("text", "") for p in content.get("parts", []))


#: The exported task refuses to report a score when more than this share of its model calls
#: failed (export_kaggle._TASK_PY; a test keeps the two equal).
MAX_FAILED_SHARE = 0.05


def site_task_means(obs, scored_elsewhere=frozenset()) -> dict[str, float]:
    """{task: mean} for one player from (task_id, value or None) pairs, by the site's rule
    (framework/report.py::apply_unscoreable_policy + collapse_trials): an unscoreable value
    counts 0.0 when its task was scored (by this player, or by another player: pass those tasks
    in ``scored_elsewhere``); a task nobody scored is left out. Transport failures are not
    observations. The exported Kaggle task applies the same rule to one model's trials."""
    obs = list(obs)
    scored = {t for t, v in obs if v is not None} | set(scored_elsewhere)
    per_task: dict[str, list[float]] = {}
    for t, v in obs:
        if t in scored:
            per_task.setdefault(t, []).append(0.0 if v is None else v)
    return {t: sum(v) / len(v) for t, v in per_task.items()}


def compare_server_run(arena_id: str, run_dir: Path, bundle: Path, *, split: str = "revealed",
                       task_set: str | None = None, site: bool = True) -> dict:
    """A Kaggle server run of one bundle, re-scored here, per task. Fails closed.

    ``run_dir`` holds the run files Kaggle returns for one model (searched recursively):
    one ``*_item-run_param_id_*.run.json`` per model call and one aggregate
    ``*-run_id_*.run.json``. ``bundle`` is the exported directory that was uploaded.

    For every completed call the reply Kaggle's model gave is scored by the bundle's own
    scorer in an isolated interpreter and, on the public split with ``site``, by our site
    scorer; both must equal the score the server stored. Also required: every prompt maps
    to an exported task; every exported task is called the same number of times (failed
    calls included); no more than MAX_FAILED_SHARE of the calls failed; every stored score
    and the aggregate are finite; the aggregate equals the mean of per-task means (the site's
    estimand, one observation per task); at
    least one call was scored. Any miss is listed in ``problems``.
    """
    import glob
    import math

    files = sorted(glob.glob(str(Path(run_dir) / "**" / "*.run.json"), recursive=True))
    item_files = [f for f in files if "_item-run_param_id_" in Path(f).name]
    agg_files = [f for f in files if "-run_id_" in Path(f).name and f not in item_files]
    data = Path(bundle) / "data"
    task_files = sorted(data.glob(f"*.{split}.tasks.json"))
    answer_files = sorted(data.glob(f"*.{split}.answers.json"))
    problems: list[str] = []
    if len(task_files) != 1 or len(answer_files) != 1:
        raise ValueError(f"{bundle}: expected one {split} tasks and answers file, found "
                         f"{[p.name for p in task_files]} / {[p.name for p in answer_files]}")
    tasks = json.loads(task_files[0].read_text(encoding="utf-8"))
    answers = json.loads(answer_files[0].read_text(encoding="utf-8"))
    by_prompt: dict[str, str] = {}
    for t in tasks:
        if t["prompt"] in by_prompt:
            raise ValueError(f"two exported tasks share one prompt ({by_prompt[t['prompt']]}, {t['task_id']})")
        by_prompt[t["prompt"]] = t["task_id"]

    calls: dict[str, int] = {t["task_id"]: 0 for t in tasks}
    rows, failed, unmatched, kinds = [], 0, 0, set()
    for f in item_files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        try:
            contents = d["conversations"][0]["requests"][-1]["contents"]
            prompt = _parts_text(contents[0])
        except (KeyError, IndexError, TypeError):
            contents, prompt = None, None
        tid = by_prompt.get(prompt) if prompt is not None else None
        if tid is None:
            unmatched += 1
            problems.append(f"{Path(f).name}: its prompt matches no exported {split} task")
            continue
        calls[tid] += 1
        if d.get("state") != "BENCHMARK_TASK_RUN_STATE_COMPLETED":
            failed += 1
            continue
        kind, value = _item_value((d.get("results") or [{}])[0])
        kinds.add(kind)
        if value is not None and not math.isfinite(value):
            problems.append(f"{tid}: stored score {value!r} is not finite")
        rows.append({"task_id": tid, "server": value, "reply": _parts_text(contents[-1])})

    counts = set(calls.values())
    if len(counts) != 1 or 0 in counts:
        missing = sorted(t for t, n in calls.items() if n == 0)[:5]
        problems.append(f"uneven coverage: calls per task {sorted(counts)} (never called: {missing})")
    if not rows:
        problems.append("no completed call: nothing was compared (an empty comparison is not a pass)")
    matched = len(item_files) - unmatched
    if matched and failed > MAX_FAILED_SHARE * matched:
        problems.append(f"{failed} of {matched} calls failed ({failed / matched:.1%}), above the "
                        f"exported task's {MAX_FAILED_SHARE:.0%} limit: no score may be reported")

    bundle_scores = score_in_isolation(Path(bundle), [(r["reply"], answers[r["task_id"]]) for r in rows]) if rows else []
    site_score = None
    if site and split == "revealed" and rows:
        ts = task_set or current_task_set(arena_id)
        site_score = _site_scorer(arena_id, ts)
        from framework import runner

        arena_dir = arenas_root() / arena_id
        gen = runner._import_arena_module(arena_dir, "generator")
        seed = (load_arena(arena_dir)["manifest"].get("benchmark_splits") or {}).get("revealed", {}).get("seed", 0)
        envs = {e["task_id"]: e for e in gen.generate(ts, seed, split="revealed")}
        missing_env = sorted({r["task_id"] for r in rows} - set(envs))
        if missing_env:
            problems.append(f"task ids not in the site's {ts} revealed split: {missing_env[:5]}")
            site_score = None
    diffs = []
    for r, b in zip(rows, bundle_scores):
        r["bundle"] = None if b is None else float(b["primary"] if isinstance(b, dict) else b)
        if site_score is not None:
            s = site_score(envs[r["task_id"]], gen.ground_truth(r["task_id"]), r["reply"])
            s = s.get("primary") if isinstance(s, dict) else s
            r["site"] = None if s is None else float(s)
        for other in ("bundle", "site"):
            if other in r and not (r[other] == r["server"] or (r[other] is not None and r["server"] is not None
                                                            and abs(r[other] - r["server"]) < 1e-9)):
                diffs.append({"task_id": r["task_id"], "server": r["server"], other: r[other]})
    if diffs:
        problems.append(f"{len(diffs)} calls score differently here than on the server")

    # The site's estimand: one observation per task, the mean of its scored calls, then the
    # mean of those (report.py collapse_trials). The pooled call mean differs once trials are
    # uneven and is reported under its own name, never compared as the score (d-694c33).
    task_means = list(site_task_means((r["task_id"], r["server"]) for r in rows).values())
    item_mean = sum(task_means) / len(task_means) if task_means else None
    scored = [r["server"] for r in rows if r["server"] is not None]
    pooled_call_mean = sum(scored) / len(scored) if scored else None
    aggregate = None
    if len(agg_files) != 1:
        problems.append(f"expected one aggregate run file, found {len(agg_files)}")
    else:
        agg = json.loads(Path(agg_files[0]).read_text(encoding="utf-8"))
        _kind, aggregate = _item_value((agg.get("results") or [{}])[0])
        if (aggregate is None or item_mean is None or not math.isfinite(aggregate)
                or abs(aggregate - item_mean) > 1e-9):
            problems.append(f"aggregate {aggregate} != mean of per-task means {item_mean} "
                            f"(pooled call mean {pooled_call_mean})")
    return {"arena_id": arena_id, "split": split, "item_files": len(item_files), "completed": len(rows),
            "failed": failed, "unmatched_prompts": unmatched, "calls_per_task": sorted(counts),
            "result_kinds": sorted(kinds), "unscoreable": sum(r["server"] is None for r in rows),
            "aggregate": aggregate, "item_mean": item_mean, "pooled_call_mean": pooled_call_mean,
            "item_mean_estimand": "mean of per-task means, unscoreable = 0.0 when the task scored (the site's rule)", "diffs": diffs[:10],
            "site_compared": site_score is not None, "problems": problems, "ok": not problems}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m framework.kaggle_replay", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arena", required=True, action="append")
    ap.add_argument("--task-set", default=None, help="Default: the arena's current task set.")
    ap.add_argument("--sdk", action="store_true", help="Also run the task in the real kaggle-benchmarks SDK.")
    ap.add_argument("--json", type=Path, default=None, help="Write the full result here.")
    ap.add_argument("--server-run", type=Path, default=None,
                    help="Compare a Kaggle server run (directory of *.run.json for one model) instead.")
    ap.add_argument("--bundle", type=Path, default=None, help="With --server-run: the uploaded bundle directory.")
    ap.add_argument("--split", choices=["revealed", "private"], default="revealed")
    ap.add_argument("--no-site", action="store_true", help="With --server-run: compare with the bundle only.")
    args = ap.parse_args(argv)
    if args.server_run is not None:
        if args.bundle is None or len(args.arena) != 1:
            ap.error("--server-run needs --bundle and exactly one --arena")
        r = compare_server_run(args.arena[0], args.server_run, args.bundle, split=args.split,
                               task_set=args.task_set, site=not args.no_site)
        print(f"{'PASS' if r['ok'] else 'FAIL'} {r['arena_id']} {r['split']} server run: {r['completed']} completed, "
              f"{r['failed']} failed, calls per task {r['calls_per_task']}, aggregate {r['aggregate']} vs "
              f"mean of per-task means {r['item_mean']}; site compared {r['site_compared']}")
        for msg in r["problems"]:
            print("   PROBLEM", msg)
        for d in r["diffs"][:5]:
            print("   DIFF", d)
        if args.json:
            args.json.write_text(json.dumps(r, indent=1), encoding="utf-8")
        return 0 if r["ok"] else 1
    results, failed = [], False
    with tempfile.TemporaryDirectory() as tmp:
        for arena_id in args.arena:
            ts = args.task_set or current_task_set(arena_id)
            r = replay(arena_id, ts, workdir=Path(tmp), sdk=args.sdk)
            results.append(r)
            ok = (r["replies"] > 0 and not r["mismatches"] and r["record_eq_bundle"] == r["replies"]
                  and (not args.sdk or r["sdk"].get("equal")))
            failed |= not ok
            sdk_txt = ""
            if args.sdk:
                s = r["sdk"]
                sdk_txt = (f"; SDK {s['sdk_score']:.6f} vs {s['expected']:.6f} "
                           f"({'equal' if s['equal'] else 'DIFFERENT'}, {s['player']})" if s["ran"]
                           else f"; SDK not run: {s['reason']}")
            print(f"{'PASS' if ok else 'FAIL'} {arena_id} {ts}: {r['replies']} stored replies; "
                  f"site==bundle {r['site_eq_bundle']}/{r['replies']} "
                  f"(+{r['variant_checks']} reply variants, {len(r['mismatches'])} mismatches); "
                  f"record==bundle {r['record_eq_bundle']}/{r['replies']}{sdk_txt}; skipped {r['skipped']}")
            for m in r["mismatches"][:5]:
                print("   MISMATCH", m)
            for d in r["record_diffs"][:3]:
                print("   RECORD DIFFERS (scorer changed after the run?)", d)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
