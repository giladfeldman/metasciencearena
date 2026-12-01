"""The Kaggle bundle must score exactly like our site, publish public tasks only, and never nothing.

Every behaviour is tested from both sides: a correct answer must score 1.0 AND a
wrong one 0.0. Until 2026-11-04 the only test fed the export "not json" and checked
for 0.0, which is how a bundle that scored EVERY answer 0.0 (no instructions in the
prompt, a bare json.loads, no `.run()`) passed for months (debt d-d7dde8).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path

import pytest

from framework import answer_parse, export_kaggle, player_adapter
from framework.paths import ARENAS_ROOT_ENV

REPO = Path(__file__).resolve().parents[2]
ARENAS = REPO / "arenas"

pytestmark = pytest.mark.skipif(not ARENAS.is_dir(), reason="needs the arenas tree")

#: A seed-based arena with a small public split and stored raw replies.
ARENA = "grim-consistency-v1"
SLUG = "grim_consistency_v1"


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("kbench")
    n = export_kaggle.export_arena(ARENA, "v1", out)
    assert n > 0
    root = out / SLUG
    tasks = json.loads((root / "data" / f"{SLUG}.v1.revealed.tasks.json").read_text(encoding="utf-8"))
    answers = json.loads((root / "data" / f"{SLUG}.v1.revealed.answers.json").read_text(encoding="utf-8"))
    return root, tasks, answers


def _perfect(gold: dict) -> dict:
    """The gold records as an answer, with full confidence (calibration needs it)."""
    return {"records": [{**r, "confidence": 1.0} for r in gold["records"]]}


def _load_score_reply(root: Path):
    sys.path.insert(0, str(root))
    try:
        for name in [m for m in sys.modules if m == "msa_bundle" or m.startswith("msa_bundle.")]:
            del sys.modules[name]
        import msa_bundle.score_path as sp

        return sp.score_reply
    finally:
        sys.path.remove(str(root))


# --------------------------------------------------------------------- contamination
def test_exports_a_nonzero_number_of_tasks(bundle):
    _, tasks, answers = bundle
    assert tasks and set(answers) == {t["task_id"] for t in tasks}


def test_only_public_tasks_are_exported(bundle):
    """The public export is exactly the generator's public envelopes."""
    from framework.runner import _import_arena_module

    g = _import_arena_module(ARENAS / ARENA, "generator")
    public = {e["task_id"] for e in g.generate("v1", 0, split="revealed") if e.get("visibility") == "public"}
    _, tasks, _ = bundle
    assert {t["task_id"] for t in tasks} == public


def test_gold_never_sits_in_the_task_file(bundle):
    root, tasks, _ = bundle
    assert all(set(t) == {"task_id", "prompt"} for t in tasks)
    assert not any("private" in p.name for p in root.rglob("*")), "private material inside the public bundle"


def test_refuses_to_write_an_empty_export(tmp_path, monkeypatch):
    """A held-out-only arena must raise, not emit a valid-looking empty bundle."""
    _fake_arena(tmp_path, monkeypatch, [{"task_id": "t1", "visibility": "held_out", "input": {"text": "x"}}])
    with pytest.raises(SystemExit, match="REFUSING to write an empty revealed export"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt")
    assert not (tmp_path / "out").exists()


def test_an_unmarked_envelope_is_treated_as_held_out(tmp_path, monkeypatch):
    """No `visibility` key at all, the exact shape H1 found in 136 records."""
    _fake_arena(tmp_path, monkeypatch, [{"task_id": "t1", "input": {"text": "x"}}])
    with pytest.raises(SystemExit, match="REFUSING"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt")


def test_a_document_input_is_refused_but_a_mentioned_file_name_is_not(tmp_path, monkeypatch):
    _fake_arena(tmp_path, monkeypatch, [{"task_id": "t1", "visibility": "public",
                                         "input": {"document_bytes_b64": "JVBER", "media_type": "application/pdf"}}])
    with pytest.raises(SystemExit, match="hands the model a document"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt")
    _fake_arena(tmp_path, monkeypatch, [{"task_id": "t1", "visibility": "public",
                                         "input": {"files": ["materials/protocol.pdf"]}}])
    assert export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out2", prompt_template=tmp_path / "p.txt") == 1


def test_private_export_refuses_an_arena_without_a_private_split(tmp_path, monkeypatch):
    _fake_arena(tmp_path, monkeypatch, [{"task_id": "pub", "visibility": "public", "input": {"text": "a"}}])
    monkeypatch.setattr(export_kaggle, "load_arena", lambda d: {"manifest": {}})
    with pytest.raises(SystemExit, match="declares no benchmark_splits.private"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt",
                                   with_private=True)


def test_only_positively_public_envelopes_are_exported(tmp_path, monkeypatch):
    """A marker that is neither public nor held_out is not ours to publish."""
    _fake_arena(tmp_path, monkeypatch, [{"task_id": "a", "visibility": "public", "input": {"text": "x"}},
                                        {"task_id": "b", "visibility": "unlisted", "input": {"text": "y"}}])
    assert export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt") == 1


def test_a_scorer_that_needs_our_repository_is_refused(tmp_path, monkeypatch):
    """Kaggle has none of our code: the bundle must import in an isolated interpreter."""
    _fake_arena(tmp_path, monkeypatch, [{"task_id": "a", "visibility": "public", "input": {"text": "x"}}])
    (tmp_path / "arenas" / "fake-v1" / "scorer.py").write_text(
        "from arenas.power_review_v4 import score\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not run outside our repository"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt")
    assert not (tmp_path / "out" / "fake_v1").exists(), "a bundle that cannot run was left on disk"


def test_private_split_goes_to_a_separate_directory(tmp_path, monkeypatch):
    envs = [{"task_id": "pub", "visibility": "public", "input": {"text": "a"}},
            {"task_id": "priv", "visibility": "held_out", "input": {"text": "b"}}]
    _fake_arena(tmp_path, monkeypatch, envs)
    import framework.cli as cli

    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: 2**127 + 7_000_000_001)
    export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt",
                               with_private=True)
    bundle_files = "".join(p.read_text(encoding="utf-8", errors="ignore")
                           for p in (tmp_path / "out" / "fake_v1").rglob("*.json"))
    assert "SECRET-priv" not in bundle_files and '"priv"' not in bundle_files
    private = json.loads((tmp_path / "out" / "fake_v1-private" / "data" / "fake_v1.v1.private.answers.json")
                         .read_text(encoding="utf-8"))
    assert private == {"fake_v1-private-001": {"gold": "SECRET-priv"}}  # opaque id, see below
    assert (tmp_path / "out" / "fake_v1" / "task_private.py").is_file()


def test_private_export_refuses_without_the_secret_seed(tmp_path, monkeypatch):
    """The REAL cli._resolve_seed refusal: only the seed lookup is replaced by its 'file missing' answer."""
    _fake_arena(tmp_path, monkeypatch, [{"task_id": "pub", "visibility": "public", "input": {"text": "a"}}])
    import framework.cli as cli
    import framework.parity as parity

    monkeypatch.setattr(cli, "load_arena", lambda d: {"manifest": {
        "benchmark_splits": {"private": {"seed_source": "secret_file"}}}})
    monkeypatch.setattr(parity, "resolve_seed", lambda *a, **k: (1234, "secret seed file missing"))
    with pytest.raises(SystemExit, match="secret seed"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt",
                                   with_private=True)


def test_private_export_refuses_an_output_inside_the_repository(tmp_path, monkeypatch):
    """Review 2026-11-04: the default --out (build/kaggle) is in the repo; held-out gold never lands there."""
    envs = [{"task_id": "pub", "visibility": "public", "input": {"text": "a"}},
            {"task_id": "priv", "visibility": "held_out", "input": {"text": "b"}}]
    _fake_arena(tmp_path, monkeypatch, envs)
    import framework.cli as cli

    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: 7)
    monkeypatch.setattr(export_kaggle, "repo_root", lambda: tmp_path)
    with pytest.raises(SystemExit, match="outside the repository"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "build" / "kaggle",
                                   prompt_template=tmp_path / "p.txt", with_private=True)
    assert not (tmp_path / "build").exists()


def test_sdk_check_restores_the_environment(monkeypatch):
    """Review 2026-11-04: the replay's SDK leg must not leave MSA_BUNDLE_DIR/MSA_TRIALS set."""
    from framework import kaggle_replay

    monkeypatch.setenv("MSA_TRIALS", "5")
    monkeypatch.delenv("MSA_BUNDLE_DIR", raising=False)
    out = kaggle_replay._sdk_check(Path("nowhere"), {"p": {"replies": [("t1", "r")]}}, n_tasks=2)
    assert out["ran"] is False
    with pytest.raises(FileNotFoundError):
        kaggle_replay._sdk_check(Path("nowhere-at-all"), {"p": {"replies": [("t1", "r")]}}, n_tasks=1)
    assert os.environ.get("MSA_TRIALS") == "5"
    assert "MSA_BUNDLE_DIR" not in os.environ


def _fake_arena(tmp_path: Path, monkeypatch, envelopes: list[dict]) -> None:
    (tmp_path / "arenas" / "fake-v1").mkdir(parents=True, exist_ok=True)
    (tmp_path / "p.txt").write_text("Answer in JSON.\n{{INPUT_TEXT}}\n", encoding="utf-8")
    monkeypatch.setenv(ARENAS_ROOT_ENV, str(tmp_path / "arenas"))
    monkeypatch.setattr(export_kaggle, "load_arena", lambda d: {"manifest": {
        "benchmark_splits": {"revealed": {"seed": 0}, "private": {"seed_source": "secret_file"}}}})
    # Any JSON object is a valid answer here: the fake scorer gives every answer 1.0, so the
    # self-containment proof has a non-zero score to compare (it refuses an all-zero proof).
    (tmp_path / "any.schema.json").write_text('{"type": "object"}', encoding="utf-8")
    monkeypatch.setattr(export_kaggle, "output_schema_path_for", lambda arena, ts: tmp_path / "any.schema.json")
    monkeypatch.setattr(export_kaggle, "_import_arena_module", lambda d, name: type("M", (), {
        "generate": staticmethod(lambda ts, seed, split="revealed": iter(envelopes)),
        "ground_truth": staticmethod(lambda tid: {"gold": f"SECRET-{tid}"}),
    })())
    # scorer.py is copied from the arena dir; give the fake one.
    (tmp_path / "arenas" / "fake-v1" / "scorer.py").write_text("def score(o, g):\n    return {'primary': 1.0}\n",
                                                               encoding="utf-8")


# --------------------------------------------------------------------- same prompt
def test_prompt_is_the_one_the_sites_model_players_use(bundle):
    """Not the raw task JSON: the registered template with the input substituted."""
    root, tasks, _ = bundle
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    tpl_path = REPO / manifest["prompt_template"]["path"]
    assert tpl_path == REPO / "players" / "prompts" / "grim_consistency.txt"
    assert manifest["prompt_template"]["sha256"] == hashlib.sha256(tpl_path.read_bytes()).hexdigest()
    head = tpl_path.read_text(encoding="utf-8").split("{{INPUT_TEXT}}")[0]
    assert len(head) > 200 and all(t["prompt"].startswith(head) for t in tasks)

    from framework.runner import _import_arena_module

    g = _import_arena_module(ARENAS / ARENA, "generator")
    env = {e["task_id"]: e for e in g.generate("v1", 0, split="revealed")}
    template = tpl_path.read_text(encoding="utf-8")
    for t in tasks:
        payload = env[t["task_id"]]["input"]
        text = payload["text"] if isinstance(payload, dict) and "text" in payload else json.dumps(payload, ensure_ascii=False)
        assert t["prompt"] == template.replace("{{INPUT_TEXT}}", text)


def _fake_runs(tmp_path, monkeypatch, runs: dict[str, list[str]]):
    """arenas/<ARENA>/runs/<set>/<player>__revealed__r.jsonl under tmp_path; one template per player."""
    for ts, pids in runs.items():
        d = tmp_path / ARENA / "runs" / ts
        d.mkdir(parents=True)
        for pid in pids:
            (d / f"{pid}__revealed__r.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(export_kaggle, "arenas_root", lambda: tmp_path)
    monkeypatch.setattr(export_kaggle, "_registry", lambda: [
        {"player_id": pid, "prompt_template_path": f"players/prompts/{pid}.txt"}
        for pids in runs.values() for pid in pids])


def test_ambiguous_prompt_is_refused(tmp_path, monkeypatch):
    # Built from fake run files, so it tests the inference itself and runs in the mirror too
    # (until 2026-11-16 it patched Path.glob and called resolve_site_prompt(ARENA), which now
    # answers from the arena.yaml binding before the inference is reached).
    _fake_runs(tmp_path, monkeypatch, {"v1": ["a", "b"]})
    with pytest.raises(SystemExit, match="REFUSING to guess the prompt"):
        export_kaggle.played_template(ARENA, "v1")


def test_the_inferred_prompt_reads_only_the_named_task_sets_runs(tmp_path, monkeypatch):
    """Pooling every set's runs answered a new set with an old set's prompt (prereg-deviation v3)."""
    _fake_runs(tmp_path, monkeypatch, {"v1": ["old"], "v2": ["new"]})
    assert export_kaggle.played_template(ARENA, "v2").name == "new.txt"
    assert export_kaggle.played_template(ARENA, "v1").name == "old.txt"
    with pytest.raises(SystemExit, match="REFUSING to guess the prompt"):
        export_kaggle.played_template(ARENA, "v3")      # no runs on v3: refuse, never borrow v1's
    with pytest.raises(SystemExit, match="REFUSING to guess the prompt"):
        export_kaggle.played_template(ARENA)            # legacy pooled call still sees both


# --------------------------------------------------------------------- same code
def test_bundle_files_are_byte_identical_to_their_sources(bundle):
    root, _, _ = bundle
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, info in manifest["bundle_files"].items():
        copied = (root / "msa_bundle" / name).read_bytes()
        assert hashlib.sha256(copied).hexdigest() == info["sha256"]
        assert copied == (REPO / info["source"]).read_bytes()


def test_site_adapters_use_the_shared_answer_reader():
    """One reader, not two copies that can drift: the bundle ships this exact file."""
    assert player_adapter._extract_json_value is answer_parse.extract_json_value


@pytest.mark.parametrize("wrap,expected", [
    (lambda s: s, 1.0),
    (lambda s: "```json\n" + s + "\n```", 1.0),           # fenced: scored 0.0 before 2026-11-04
    (lambda s: "<think>draft {\"records\": []}</think>\n" + s, 1.0),
    (lambda s: "Here is my answer:\n" + s + "\nDone.", 1.0),
    (lambda s: "not json", 0.0),
    (lambda s: s.replace('"confidence": 1.0', '"confidence": 7'), 0.0),  # schema violation
])
def test_bundle_scores_both_sides(bundle, wrap, expected):
    root, tasks, answers = bundle
    score_reply = _load_score_reply(root)
    tid = tasks[0]["task_id"]
    reply = wrap(json.dumps(_perfect(answers[tid])))
    assert score_reply(reply, answers[tid])["primary"] == expected


# --------------------------------------------------------------------- real SDK
def _import_task(root: Path, tmp_path: Path, monkeypatch, filename: str = "task.py"):
    pytest.importorskip("kaggle_benchmarks")
    monkeypatch.chdir(tmp_path)  # the SDK writes task/run files into the CWD
    monkeypatch.setenv("MSA_BUNDLE_DIR", str(root))
    monkeypatch.setenv("RENDER_SUBRUNS", "False")
    spec = importlib.util.spec_from_file_location(f"kbench_task_{filename}", root / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Model:
    """Stand-in model for the SDK: answers every prompt with a fixed function."""
    name = "stand-in"

    def __init__(self, answer):
        self.answer = answer
        self.prompts: list[str] = []

    def prompt(self, message, **_kw):
        self.prompts.append(message)
        return self.answer(message)


def test_sdk_task_scores_a_perfect_model_1_and_a_junk_model_0(bundle, tmp_path, monkeypatch):
    root, tasks, answers = bundle
    mod = _import_task(root, tmp_path, monkeypatch)
    by_prompt = {t["prompt"]: t["task_id"] for t in tasks}

    perfect = _Model(lambda m: "```json\n" + json.dumps(_perfect(answers[by_prompt[m]])) + "\n```")
    run = mod.msa_arena.run(perfect)
    assert float(run.result) == 1.0
    assert sorted(perfect.prompts) == sorted(by_prompt), "every public task is sent exactly once"

    junk = _Model(lambda m: "I cannot help with that.")
    assert float(mod.msa_arena.run(junk).result) == 0.0
    assert not list(REPO.glob("*.run.json")) and not list(REPO.glob("*.task.json"))


def test_sdk_retries_a_failed_call_then_scores_it(bundle, tmp_path, monkeypatch):
    """A transient provider error is retried, as our adapters retry 429/5xx."""
    root, tasks, answers = bundle
    mod = _import_task(root, tmp_path, monkeypatch)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    by_prompt = {t["prompt"]: t["task_id"] for t in tasks}
    seen: dict[str, int] = {}

    def flaky(m):
        seen[m] = seen.get(m, 0) + 1
        if seen[m] < 3:
            raise RuntimeError("HTTP 503")
        return json.dumps(_perfect(answers[by_prompt[m]]))

    assert float(mod.msa_arena.run(_Model(flaky)).result) == 1.0
    assert set(seen.values()) == {3}


def test_sdk_leaves_failed_calls_out_and_refuses_when_too_many_fail(bundle, tmp_path, monkeypatch):
    """A call that never succeeds is the provider's failure, not an answer (site rule,
    framework/timeouts.py): excluded from the mean, and above 5% no score at all."""
    root, tasks, answers = bundle
    mod = _import_task(root, tmp_path, monkeypatch)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    by_prompt = {t["prompt"]: t["task_id"] for t in tasks}
    dead = sorted(by_prompt)[0]

    def one_dead(m):
        if m == dead:
            raise RuntimeError("proxy timeout")
        return json.dumps(_perfect(answers[by_prompt[m]]))

    # 1 of 16 calls failed: 6.25% > 5%. Locally the SDK re-raises a failed main task.
    with pytest.raises(RuntimeError, match="too many to report a score"):
        mod.msa_arena.run(_Model(one_dead))

    monkeypatch.setattr(mod, "MAX_FAILED_SHARE", 0.10)
    run = mod.msa_arena.run(_Model(one_dead))
    assert float(run.result) == 1.0, "the failed call must be left out, not counted as 0.0"


def test_sdk_refuses_to_report_a_score_when_every_call_fails(bundle, tmp_path, monkeypatch):
    root, _, _ = bundle
    mod = _import_task(root, tmp_path, monkeypatch)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)

    def down(m):
        raise RuntimeError("proxy down")

    with pytest.raises(RuntimeError, match="16 of 16 model calls failed"):
        mod.msa_arena.run(_Model(down))


def test_sdk_leaves_an_unscoreable_task_out_of_the_mean(tmp_path, monkeypatch):
    """primary None (replication-target-lookup's unverifiable tasks) is excluded on our
    site (leaderboard.py); counting it as 0.0 on Kaggle would lower the score."""
    _fake_arena(tmp_path, monkeypatch, [{"task_id": t, "visibility": "public", "input": {"text": t}}
                                        for t in ("a", "b", "c", "d")])
    (tmp_path / "arenas" / "fake-v1" / "scorer.py").write_text(
        "def score(o, g):\n    return {'primary': None if g['gold'].endswith('-d') else 0.5}\n", encoding="utf-8")
    export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt")
    mod = _import_task(tmp_path / "out" / "fake_v1", tmp_path, monkeypatch)
    assert float(mod.msa_arena.run(_Model(lambda m: '{"records": []}')).result) == 0.5


def test_the_task_loads_its_own_arena_when_several_bundles_are_mounted(tmp_path, monkeypatch):
    """With every arena's bundle under /kaggle/input, the first `msa_bundle` found is not ours."""
    mounted = tmp_path / "input"
    export_kaggle.export_arena("effect-size-conversion-v1", "v1", mounted)  # sorts before grim
    export_kaggle.export_arena(ARENA, "v1", mounted)
    pytest.importorskip("kaggle_benchmarks")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MSA_BUNDLE_DIR", str(mounted))
    spec = importlib.util.spec_from_file_location("kbench_two_bundles", mounted / SLUG / "task.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._score_path.ARENA_ID == ARENA
    assert mod._BUNDLE == mounted / SLUG


def test_task_file_runs_itself_and_notebook_chooses_it(bundle):
    """Kaggle records nothing for a task that is never run, and needs `%choose`."""
    root, _, _ = bundle
    src = (root / "task.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert 'if __name__ == "__main__":' in src and "msa_arena.run(kbench.llm)" in src
    assert "ipykernel" not in src
    nb = json.loads((root / "task.ipynb").read_text(encoding="utf-8"))
    assert "".join(nb["cells"][-1]["source"]).strip() == "%choose msa_arena"


# --------------------------------------------------------------------- stored replies
# The replay reads stored model replies from arenas/<id>/runs/, which the public mirror never
# ships (NEVER_PUBLISH); there it skips with this reason, in the private repo it always runs.
requires_stored_replies = pytest.mark.skipif(
    not (ARENAS / ARENA / "runs").is_dir(),
    reason="stored replies (arenas/<id>/runs/) are not published; the replay runs in the private repository")


@requires_stored_replies
def test_replay_of_stored_replies_matches_the_site(tmp_path):
    """The equivalence claim on real model replies, plus its negative control."""
    from framework import kaggle_replay

    r = kaggle_replay.replay(ARENA, "v1", workdir=tmp_path / "ok")
    assert r["replies"] > 0 and r["site_eq_bundle"] == r["replies"], r["mismatches"][:3]
    assert r["variant_checks"] == 3 * r["replies"] and not r["mismatches"]
    assert r["record_eq_bundle"] == r["replies"], r["record_diffs"][:3]


@requires_stored_replies
def test_replay_detects_a_bundle_that_scores_differently(tmp_path, monkeypatch):
    """Negative control: a bundle with the pre-2026-11-04 bare json.loads must be caught."""
    from framework import kaggle_replay

    tampered = export_kaggle._SCORE_PATH.replace(
        "output = extract_json_value(reply)", "output = json.loads(reply.replace('```json', ''))")
    halved = tampered.replace("        return score\n", "        return {{**score, 'primary': score['primary'] * 0.5}}\n")
    assert halved != export_kaggle._SCORE_PATH
    monkeypatch.setattr(export_kaggle, "_SCORE_PATH", halved)
    # Since exporter v4 the export itself refuses it (the oracle no longer scores 1.0) ...
    with pytest.raises(export_kaggle.ExportRefused, match="oracle"):
        kaggle_replay.replay(ARENA, "v1", workdir=tmp_path / "refused")
    # ... and the replay still catches it on its own when that proof is out of the way.
    monkeypatch.setattr(export_kaggle, "_prove_self_contained", lambda *a, **k: None)
    r = kaggle_replay.replay(ARENA, "v1", workdir=tmp_path / "bad")
    assert r["replies"] > 0 and r["mismatches"], "the replay cannot tell a different bundle from ours"


def test_default_task_set_is_the_arenas_current_one(monkeypatch):
    """No --task-set means the arena's CURRENT set, never a hard-wired v1.

    Until 2026-11-07 the exporter defaulted to "v1" and the replay read a manifest key no
    arena has, so stats-extraction-v1 (current set v5; v1-v4 superseded)
    would have been exported to Kaggle on its superseded v1 tasks.
    """
    import argparse

    from framework import kaggle_replay

    from framework.discovery import load_arena, resolve_task_set_version

    current = resolve_task_set_version(load_arena(ARENAS / "stats-extraction-v1")["manifest"])
    assert current not in ("v1", "v2"), "the test needs an arena whose current set is past v1 and v2"
    seen = []
    monkeypatch.setattr(export_kaggle, "export_arena", lambda a, ts, out, **kw: seen.append(ts) or 1)
    ap = argparse.ArgumentParser()
    export_kaggle.add_arguments(ap)
    export_kaggle.run_from_args(ap.parse_args(["--arena", "stats-extraction-v1", "--allow-known-defects"]))
    export_kaggle.run_from_args(ap.parse_args(["--arena", "stats-extraction-v1", "--task-set", "v2", "--allow-known-defects"]))
    assert seen == [current, "v2"]

    replayed = []
    monkeypatch.setattr(kaggle_replay, "replay", lambda a, ts, **kw: replayed.append(ts) or {
        "replies": 1, "mismatches": [], "record_eq_bundle": 1, "site_eq_bundle": 1, "variant_checks": 0,
        "record_diffs": [], "skipped": 0})
    kaggle_replay.main(["--arena", "stats-extraction-v1"])
    assert replayed == [current]


def test_private_task_ids_never_carry_the_secret_seed(tmp_path, monkeypatch):
    """Five launch arenas build held-out ids as f"...-s{seed}", so a Kaggle run table would
    publish the secret seed and, with our open generators, the whole private split
    (Sonnet 5.5 consult, 2026-11-07, F3). The export must give private tasks opaque ids, and
    must refuse if the seed still appears anywhere in what it writes."""
    import framework.cli as cli

    seed = (2**127 + 918273645012)
    envs = [{"task_id": "pub", "visibility": "public", "input": {"text": "a"}},
            {"task_id": f"pd-t1-1-s{seed}", "visibility": "held_out", "input": {"text": "b"}},
            {"task_id": f"pd-t1-0-s{seed}", "visibility": "held_out", "input": {"text": "c"}}]
    _fake_arena(tmp_path, monkeypatch, envs)
    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: seed)
    gold = {f"pd-t1-0-s{seed}": {"gold": "G0"}, f"pd-t1-1-s{seed}": {"gold": "G1"}, "pub": {"gold": "P"}}
    monkeypatch.setattr(export_kaggle, "_import_arena_module", lambda d, name: type("M", (), {
        "generate": staticmethod(lambda ts, s, split="revealed": iter(envs)),
        "ground_truth": staticmethod(lambda tid: gold[tid]),
    })())
    out = tmp_path / "out"
    export_kaggle.export_arena("fake-v1", "v1", out, prompt_template=tmp_path / "p.txt", with_private=True)
    written = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file()
                      and p.suffix in (".json", ".py", ".ipynb"))
    assert str(seed) not in written
    tasks = json.loads((out / "fake_v1-private" / "data" / "fake_v1.v1.private.tasks.json").read_text(encoding="utf-8"))
    answers = json.loads((out / "fake_v1-private" / "data" / "fake_v1.v1.private.answers.json").read_text(encoding="utf-8"))
    ids = [t["task_id"] for t in tasks]
    assert ids == ["fake_v1-private-001", "fake_v1-private-002"]
    by_id = {t["task_id"]: t for t in tasks}
    for oid, task in by_id.items():  # each key follows its own task, whatever the keyed order
        assert answers[oid] == ({"gold": "G0"} if task["prompt"].rstrip().endswith("c") else {"gold": "G1"})

    # Two-sided: an answer key that still carries the seed (other than inside its own task
    # id, which is replaced, see the next test) is refused, never written.
    gold[f"pd-t1-0-s{seed}"] = {"gold": f"drawn with seed {seed}"}
    with pytest.raises(SystemExit, match="secret seed"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out2", prompt_template=tmp_path / "p.txt",
                                   with_private=True)


def test_a_task_id_embedded_in_the_task_text_is_replaced_too(tmp_path, monkeypatch):
    """z-curve's input carries study_set_id = f"{task_id}__set", so the seed sat inside the
    prompt itself and the export refused the arena (d-560b29, 2026-11-07). The native id is
    now replaced inside the task text and its answer key as well, consistently."""
    import framework.cli as cli

    seed = (2**127 + 918273645012)
    tid = f"zc-t1-0-s{seed}"
    envs = [{"task_id": "pub", "visibility": "public", "input": {"study_set_id": "pub__set"}},
            {"task_id": tid, "visibility": "held_out", "input": {"study_set_id": f"{tid}__set", "z": [2.5]}}]
    _fake_arena(tmp_path, monkeypatch, envs)
    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: seed)
    gold = {tid: {"set": f"{tid}__set", "has_evidential_value": True}, "pub": {"has_evidential_value": False}}
    monkeypatch.setattr(export_kaggle, "_import_arena_module", lambda d, name: type("M", (), {
        "generate": staticmethod(lambda ts, s, split="revealed": iter(envs)),
        "ground_truth": staticmethod(lambda t: gold[t]),
    })())
    out = tmp_path / "out"
    export_kaggle.export_arena("fake-v1", "v1", out, prompt_template=tmp_path / "p.txt", with_private=True)
    written = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file()
                      and p.suffix in (".json", ".py", ".ipynb"))
    assert str(seed) not in written
    tasks = json.loads((out / "fake_v1-private" / "data" / "fake_v1.v1.private.tasks.json").read_text(encoding="utf-8"))
    answers = json.loads((out / "fake_v1-private" / "data" / "fake_v1.v1.private.answers.json").read_text(encoding="utf-8"))
    assert "fake_v1-private-001__set" in tasks[0]["prompt"]
    assert answers["fake_v1-private-001"] == {"set": "fake_v1-private-001__set", "has_evidential_value": True}


def test_duplicate_task_ids_and_short_seeds_are_refused(tmp_path, monkeypatch):
    """Two tasks with one id would collapse into one answer key (the first scored against the
    second's gold, and the bundle's set-based assert would still pass); a short secret seed is
    brute-forced from any one prompt, and the seed guard would skip it (Sonnet 5.5, round 2)."""
    import framework.cli as cli

    dup = [{"task_id": "pub", "visibility": "public", "input": {"text": "a"}},
           {"task_id": "pub", "visibility": "public", "input": {"text": "b"}}]
    _fake_arena(tmp_path, monkeypatch, dup)
    with pytest.raises(SystemExit, match="duplicate task id"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "o1", prompt_template=tmp_path / "p.txt")

    ok = [{"task_id": "pub", "visibility": "public", "input": {"text": "a"}},
          {"task_id": "priv", "visibility": "held_out", "input": {"text": "b"}}]
    _fake_arena(tmp_path, monkeypatch, ok)
    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: 424242424)  # 9 digits: searchable
    from framework import private_seed  # refused as weak first (consult 2026-11-12 #5)
    with pytest.raises((SystemExit, private_seed.WeakPrivateSeed)):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "o2", prompt_template=tmp_path / "p.txt",
                                   with_private=True)
    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: (2**127 + 918273645012))
    export_kaggle.export_arena("fake-v1", "v1", tmp_path / "o3", prompt_template=tmp_path / "p.txt",
                               with_private=True)  # a full-length seed still exports


# --------------------------------------------------------------------- tier-3 consult 2026-11-08
def test_private_ids_are_numbered_in_a_secret_keyed_order_not_by_tier(tmp_path, monkeypatch):
    """Sol 6.1: private ids followed the native (tier) order, and on z-curve the tier fixes
    the label, so "ids 001-003 are evidential, 004-006 not, ..." scored 18/18 on the real
    private export without reading a z-score."""
    import framework.cli as cli

    seed = (2**127 + 918273645012)
    envs = [{"task_id": "pub", "visibility": "public", "input": {"text": "a"}}]
    gold = {"pub": {"gold": "P"}}
    for tier in range(1, 7):
        for idx in range(3):
            tid = f"zc-t{tier}-{idx}-s{seed}"
            envs.append({"task_id": tid, "visibility": "held_out", "input": {"text": tid}})
            gold[tid] = {"evidential": tier % 2 == 1}
    _fake_arena(tmp_path, monkeypatch, envs)
    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: seed)
    monkeypatch.setattr(export_kaggle, "_import_arena_module", lambda d, name: type("M", (), {
        "generate": staticmethod(lambda ts, s, split="revealed": iter(envs)),
        "ground_truth": staticmethod(lambda tid: gold[tid]),
    })())
    out = tmp_path / "out"
    export_kaggle.export_arena("fake-v1", "v1", out, prompt_template=tmp_path / "p.txt", with_private=True)
    data = out / "fake_v1-private" / "data"
    answers = json.loads(next(data.glob("*.private.answers.json")).read_text(encoding="utf-8"))
    by_number = sorted(answers.items())
    id_only = sum(((i // 3) % 2 == 0) == g["evidential"] for i, (_, g) in enumerate(by_number))
    assert id_only < len(by_number), "the private numbering still reveals every label"
    # the same seed gives the same order (our local copy can regenerate it)
    again = tmp_path / "again"
    export_kaggle.export_arena("fake-v1", "v1", again, prompt_template=tmp_path / "p.txt", with_private=True)
    assert json.loads(next((again / "fake_v1-private" / "data").glob("*.private.answers.json"))
                      .read_text(encoding="utf-8")) == answers


def test_the_task_loads_the_bundle_of_its_own_task_set(tmp_path, monkeypatch):
    """Sol 6.1: with v1 and v2 of one arena mounted, discovery took the first MANIFEST naming
    the arena, so a correct answer to the other version failed its schema and scored 0."""
    mounted = tmp_path / "input"
    export_kaggle.export_arena(ARENA, "v1", mounted / "a-old")
    m = mounted / "a-old" / SLUG / "MANIFEST.json"
    m.write_text(json.dumps(dict(json.loads(m.read_text(encoding="utf-8")), task_set="v0")), encoding="utf-8")
    export_kaggle.export_arena(ARENA, "v1", mounted / "z-new")
    pytest.importorskip("kaggle_benchmarks")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MSA_BUNDLE_DIR", str(mounted))
    spec = importlib.util.spec_from_file_location("kbench_two_versions", mounted / "z-new" / SLUG / "task.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._BUNDLE == mounted / "z-new" / SLUG


def test_the_self_containment_proof_scores_real_answers(tmp_path, monkeypatch):
    """Sol 6.1: the proof sent each task's GOLD object as the answer; all 116 failed the
    answer schema, so it compared 0 with 0 and never ran a scorer. It must score the
    arena's oracle answer (1.0) and junk (0.0), in isolation and here."""
    seen = []
    real = export_kaggle.score_in_isolation

    def spy(bundle, items):
        out = real(bundle, items)
        seen.extend(out)
        return out
    monkeypatch.setattr(export_kaggle, "score_in_isolation", spy)
    export_kaggle.export_arena(ARENA, "v1", tmp_path / "out")
    assert seen and max(seen) == 1.0 and min(seen) == 0.0, seen


def test_no_uploaded_manifest_carries_the_both_splits_fingerprint(bundle):
    """Sonnet 5.5: generator_fingerprint hashes BOTH splits; with the open generator it tests
    a guessed private seed, so it is not uploaded."""
    root, _, _ = bundle
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    assert "generator_fingerprint" not in manifest
    assert str(manifest.get("public_tasks_sha256", "")).startswith("sha256:")


def test_a_kaggle_only_seed_draws_the_private_split_when_present(tmp_path, monkeypatch):
    """Owner decision 2026-11-08: the site's private seeds are short and the public repo
    publishes a fingerprint over both splits, so the Kaggle export draws its private split
    from a separate, long, Kaggle-only seed (task_sets/<v>/.kaggle_private_seed)."""
    import framework.cli as cli

    kseed = 2**127 - 1  # a strong seed: the gate refuses one below 2**63 (d-5092de)
    envs = [{"task_id": "pub", "visibility": "public", "input": {"text": "a"}}]
    used = []

    def gen(ts, s, split="revealed"):
        used.append((split, s))
        yield from envs
        if split == "private":
            yield {"task_id": f"pv-t1-0-s{s}", "visibility": "held_out", "input": {"text": "b"}}
    _fake_arena(tmp_path, monkeypatch, envs)
    monkeypatch.setattr(cli, "_resolve_seed", lambda *a, **k: (2**127 + 918273645012))
    monkeypatch.setattr(export_kaggle, "_import_arena_module", lambda d, name: type("M", (), {
        "generate": staticmethod(gen), "ground_truth": staticmethod(lambda tid: {"gold": "G"})})())
    sdir = tmp_path / "arenas" / "fake-v1" / "task_sets" / "v1"
    sdir.mkdir(parents=True)
    (sdir / ".kaggle_private_seed").write_text(f"{kseed}\n", encoding="utf-8")
    out = tmp_path / "out"
    export_kaggle.export_arena("fake-v1", "v1", out, prompt_template=tmp_path / "p.txt", with_private=True)
    assert ("private", kseed) in used and ("private", (2**127 + 918273645012)) not in used
    m = json.loads((out / "fake_v1-private" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert m["seed_source"] == "kaggle-only"
    assert str(kseed) not in "".join(p.read_text(encoding="utf-8") for p in out.rglob("*.json"))

    (sdir / ".kaggle_private_seed").write_text("123456789012345\n", encoding="utf-8")  # 15 digits
    with pytest.raises(SystemExit, match="Kaggle-only seed is too short"):
        export_kaggle.export_arena("fake-v1", "v1", tmp_path / "o2", prompt_template=tmp_path / "p.txt",
                                   with_private=True)


# ------------------------------------------------- the run report (d-1258a4, d-7fc4e0)
def _report(capsys) -> dict:
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("MSA_REPORT ")]
    assert lines, "the task printed no MSA_REPORT line"
    return json.loads(lines[-1][len("MSA_REPORT "):])


def test_sdk_task_reports_an_interval_brier_and_the_failure_share(bundle, tmp_path, monkeypatch, capsys):
    """Sol 6.1 (tier-3 consult 2026-11-08): the document promised intervals and a Brier column
    the Kaggle task did not produce; Sonnet 5.5: failed calls are left out, which flatters a model
    whose failures fall on hard tasks. Every run now prints both views."""
    root, tasks, answers = bundle
    mod = _import_task(root, tmp_path, monkeypatch)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    by_prompt = {t["prompt"]: t["task_id"] for t in tasks}
    mod.msa_arena.run(_Model(lambda m: json.dumps(_perfect(answers[by_prompt[m]]))))
    r = _report(capsys)
    assert r["mean"] == 1.0 and r["ci95_half_width"] == 0.0 and r["brier"] == 0.0
    assert r["calls"] == len(tasks) and r["failed_calls"] == 0 and r["score_if_failed_calls_scored_0"] == 1.0

    dead = sorted(by_prompt)[0]

    def one_dead(m):
        if m == dead:
            raise RuntimeError("proxy timeout")
        return json.dumps(_perfect(answers[by_prompt[m]]))

    monkeypatch.setattr(mod, "MAX_FAILED_SHARE", 0.10)
    assert float(mod.msa_arena.run(_Model(one_dead)).result) == 1.0
    r = _report(capsys)
    n = len(tasks)
    assert r["failed_calls"] == 1 and abs(r["failed_share"] - 1 / n) < 1e-9
    assert abs(r["score_if_failed_calls_scored_0"] - (n - 1) / n) < 1e-9


def test_the_score_and_its_interval_are_the_sites_estimand(tmp_path, monkeypatch, capsys):
    """d-694c33 (consult 2026-11-26 F10). The site's number is the mean of per-task means
    (report.py collapse_trials, player-means.mjs). The task returned the mean over pooled
    calls and printed an interval computed over per-task means: with uneven trials (a failed
    call) the two estimands differ, so the interval belonged to a number nobody printed.
    Four tasks, two trials, task a's second trial fails: per-task means 1, 0, .5, 1."""
    _fake_arena(tmp_path, monkeypatch, [{"task_id": t, "visibility": "public", "input": {"text": t}}
                                        for t in ("a", "b", "c", "d")])
    (tmp_path / "arenas" / "fake-v1" / "scorer.py").write_text(
        "def score(o, g):\n    t = g['gold'][-1]\n    return {'primary': {'a': 1.0, 'b': 0.0, 'c': 0.5, 'd': 1.0}[t]}\n",
        encoding="utf-8")
    export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt", trials=2)
    mod = _import_task(tmp_path / "out" / "fake_v1", tmp_path, monkeypatch)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(mod, "MAX_FAILED_SHARE", 0.2)

    def model(message, seed=0, **_kw):
        if message.rstrip().endswith("a") and seed == 1:
            raise RuntimeError("proxy timeout")
        return '{"records": []}'

    class _Seeded(_Model):
        def prompt(self, message, **kw):
            self.prompts.append(message)
            return model(message, **kw)

    score = float(mod.msa_arena.run(_Seeded(None)).result)
    per_task = [1.0, 0.0, 0.5, 1.0]
    site = sum(per_task) / 4
    assert abs(score - site) < 1e-12, f"returned {score}, the site's estimand is {site} (pooled calls give 4/7)"
    r = _report(capsys)
    assert abs(r["mean"] - score) < 1e-12, "the report's mean must be the returned score"
    import statistics
    half = 1.96 * statistics.stdev(per_task) / 2
    assert abs(r["ci95_half_width"] - half) < 1e-12
    assert abs(r["ci95_low"] - (site - half)) < 1e-12 and abs(r["ci95_high"] - (site + half)) < 1e-12
    assert r["tasks_in_interval"] == 4 and r["failed_calls"] == 1
    # failed calls scored 0, per task: a = (1 + 0) / 2; the others unchanged
    assert abs(r["score_if_failed_calls_scored_0"] - (0.5 + 0.0 + 0.5 + 1.0) / 4) < 1e-12


def test_an_unscoreable_trial_counts_zero_when_its_task_was_scored(tmp_path, monkeypatch, capsys):
    """Release consult 2026-11-27 F1: the site (report.py apply_unscoreable_policy) gives an
    unscoreable answer 0.0 whenever that task was scored, and leaves a task out only when
    nothing scored it. The task dropped every unscoreable trial, so a model whose answers the
    scorer cannot read on hard tasks scored higher than on the site. Three tasks, two trials:
    a = (1.0, unscoreable) -> .5; b = (unscoreable, unscoreable) -> left out; c = (1, 1) -> 1."""
    _fake_arena(tmp_path, monkeypatch, [{"task_id": t, "visibility": "public", "input": {"text": t}}
                                        for t in ("a", "b", "c")])
    export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt", trials=2)
    mod = _import_task(tmp_path / "out" / "fake_v1", tmp_path, monkeypatch)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(mod, "score_reply", lambda reply, key: {"primary": None if reply == "U" else 1.0})

    class _Seeded(_Model):
        def prompt(self, message, seed=0, **kw):
            self.prompts.append(message)
            last = message.rstrip()[-1]
            return "U" if (last == "a" and seed == 1) or last == "b" else '{"records": []}'

    score = float(mod.msa_arena.run(_Seeded(None)).result)
    assert abs(score - (0.5 + 1.0) / 2) < 1e-12, f"returned {score}; the site's rule gives .75 (dropping gives 1.0)"
    r = _report(capsys)
    assert abs(r["mean"] - score) < 1e-12 and r["tasks_in_interval"] == 2
    assert r["unscoreable_calls"] == 3


def test_both_kaggle_copies_of_the_unscoreable_rule_equal_the_sites_code(tmp_path, monkeypatch):
    """Release consult 2026-11-27 M1: the site's estimand is re-implemented twice (the exported
    task's `_site_task_means`, which must run on Kaggle without this repository, and
    `kaggle_replay.site_task_means`). Golden test: the same records through the site's own
    report.apply_unscoreable_policy + collapse_trials and through both copies, 400 random boards
    (1-3 players, 1-3 trials, unscoreable / 0 / .5 / 1)."""
    import random
    from framework import report
    from framework.kaggle_replay import site_task_means
    _fake_arena(tmp_path, monkeypatch, [{"task_id": "a", "visibility": "public", "input": {"text": "a"}}])
    export_kaggle.export_arena("fake-v1", "v1", tmp_path / "out", prompt_template=tmp_path / "p.txt", trials=1)
    exported = _import_task(tmp_path / "out" / "fake_v1", tmp_path, monkeypatch)._site_task_means
    rng = random.Random(20261127)
    for _ in range(400):
        board = {}
        for p in range(rng.randint(1, 3)):
            board[f"p{p}"] = [(t, rng.choice([None, 0.0, 0.5, 1.0]))
                              for t in rng.sample("abcde", rng.randint(1, 5))
                              for _ in range(rng.randint(1, 3))]
        recs = [{"player_id": p, "task_id": t,
                 "score": {"primary": v, "breakdown": {"error": "unscoreable"} if v is None else {}}}
                for p, obs in board.items() for t, v in obs]
        policed, _ = report.apply_unscoreable_policy(recs)
        for p, obs in board.items():
            mine = [r for r in policed if r["player_id"] == p and report._is_scored(r)]
            by_task: dict = {}
            for r in mine:
                by_task.setdefault(r["task_id"], []).append(r)
            site = {t: report.collapse_trials(rs)[0] for t, rs in by_task.items()}
            others = {t for q, o in board.items() if q != p for t, v in o if v is not None}
            assert site_task_means(obs, scored_elsewhere=others) == site, (board, p)
            if len(board) == 1:  # one Kaggle run sees one model only
                assert exported(obs) == site, (board, p)


def test_the_manifest_carries_the_no_effort_floors(tmp_path):
    """The document says the score of the strategies that never work the task is published
    beside every leaderboard; the bundle carries them, computed by the same scorer."""
    from framework import validity
    export_kaggle.export_arena("grim-consistency-v1", "v1", tmp_path)
    m = json.loads((tmp_path / export_kaggle.slug_for("grim-consistency-v1") / "MANIFEST.json").read_text(encoding="utf-8"))
    probe = validity._load_probe(validity.arenas_root() / "grim-consistency-v1")
    assert set(m["floors"]) == set(probe.TRIVIAL)  # cues are not floors (2026-11-09)
    assert set(m["cue_scores"]) == set(getattr(probe, "CUES", {}))
    fx = validity.load("grim-consistency-v1")
    for name, fn in probe.TRIVIAL.items():
        assert m["floors"][name] == round(validity.mean(fx.run(lambda e, g: fn(e))), 4)


def test_every_item_result_serializes_as_the_kaggle_server_stores_it(bundle, tmp_path, monkeypatch, capsys):
    """Found 2026-11-08 while writing the server-run comparison: an item returned
    {"primary": NaN} for an unscoreable reply, and protobuf's JSON encoding of a dict result
    refuses NaN ("Fail to serialize NaN for Value.number_value"), so the server could not
    store that item. Every item run, scored or unscoreable, must encode."""
    # Skip, never error, without the optional SDK (it is not in requirements.lock): the
    # imports below ran before `_import_task`'s importorskip, so the public mirror's suite
    # went red on an interpreter without it (2026-11-29).
    pytest.importorskip("kaggle_benchmarks")
    pytest.importorskip("google.protobuf")
    from google.protobuf import json_format
    from kaggle_benchmarks.kaggle import serialization
    import pandas as pd

    root, tasks, answers = bundle
    mod = _import_task(root, tmp_path, monkeypatch)
    by_prompt = {t["prompt"]: t["task_id"] for t in tasks}
    first = sorted(by_prompt)[0]
    real = mod.score_reply
    monkeypatch.setattr(mod, "score_reply", lambda reply, key: {"primary": None} if reply == "UNSCOREABLE" else real(reply, key))
    model = _Model(lambda m: "UNSCOREABLE" if m == first else json.dumps(_perfect(answers[by_prompt[m]])))
    df = pd.DataFrame([{"task_id": t["task_id"], "prompt": t["prompt"], "trial": 0} for t in tasks])
    runs = mod.msa_item.evaluate(llm=[model], evaluation_data=df, on_failure="continue")
    assert len(runs.completed_runs) == len(tasks)
    for run in runs.completed_runs:
        json_format.MessageToJson(serialization.dump_run(run))  # raises on NaN
    assert sum(r.result["primary"] is None for r in runs.completed_runs) == 1
    assert float(mod.msa_arena.run(model).result) == 1.0  # the unscoreable item is left out of the mean
    r = _report(capsys)
    assert r["unscoreable_calls"] == 1 and r["scored_calls"] == len(tasks) - 1


# 2026-11-08: Kaggle refused the p-curve tasks on push ("Task name and description must each
# be at most 255 characters", status VALIDATION_FAILED): its description listed six floors.
LAUNCH_ARENAS = ["grim-consistency-v1", "sprite-plausibility-v1", "p-curve-v1",
                 "effect-size-conversion-v1", "power-reporting-v1", "publication-bias-v1"]


@pytest.mark.parametrize("arena_id", LAUNCH_ARENAS)
def test_task_name_and_description_fit_kaggles_255_character_limit(arena_id, tmp_path):
    ts = export_kaggle.current_task_set(arena_id)
    floors = export_kaggle.no_effort_floors(arena_id, ts)
    for split, fname in (("revealed", "task.py"), ("private", "task_private.py")):
        py = export_kaggle._write_task(tmp_path, arena_id=arena_id, task_set=ts, split=split,
                                       n_tasks=99, trials=1, filename=fname, floors=floors)
        tree = ast.parse(py.read_text(encoding="utf-8"))
        main = [d for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) for d in n.decorator_list
                if isinstance(d, ast.Call) and any(k.arg == "description" for k in d.keywords)]
        assert len(main) == 1
        kw = {k.arg: ast.literal_eval(k.value) for k in main[0].keywords if k.arg in ("name", "description")}
        assert len(kw["name"]) <= 255 and len(kw["description"]) <= 255, (split, len(kw["description"]))
        trivial = {k: v for k, v in floors.items() if not k.startswith("cue:")}
        if trivial:  # the highest floor is the bar a model must clear; it is never dropped
            top = max(trivial, key=trivial.get)
            assert f"{top} {trivial[top]:.2f}" in kw["description"]
        assert "cue:" not in kw["description"], "a one-line cue is listed as a no-effort floor"


def test_a_long_floor_list_is_shortened_to_the_highest_floor_and_names_the_manifest(tmp_path):
    floors = {f"strategy_with_a_long_name_{i}": i / 10 for i in range(9)}
    py = export_kaggle._write_task(tmp_path, arena_id="p-curve-v1", task_set="v1", split="revealed",
                                   n_tasks=12, trials=1, filename="task.py", floors=floors)
    text = py.read_text(encoding="utf-8")
    assert "strategy_with_a_long_name_8 0.80" in text and "MANIFEST.json" in text
    assert "strategy_with_a_long_name_0 0.00" not in text


class _SeedModel(_Model):
    """Records the seed each call sends (review 2026-11-09: `**_kw` hid a missing seed)."""

    def __init__(self, answer):
        super().__init__(answer)
        self.seeds: list = []

    def prompt(self, message, **kw):
        self.seeds.append((message, kw.get("seed", "absent")))
        return super().prompt(message)


def test_sdk_trial_k_sends_seed_k(bundle, tmp_path, monkeypatch):
    """sciencearena-review 2026-11-09: the seed fix (exporter v4) had no behavioural test."""
    root, tasks, answers = bundle
    monkeypatch.setenv("MSA_TRIALS", "3")
    mod = _import_task(root, tmp_path, monkeypatch)
    by_prompt = {t["prompt"]: t["task_id"] for t in tasks}
    m = _SeedModel(lambda p: json.dumps(_perfect(answers[by_prompt[p]])))
    assert float(mod.msa_arena.run(m).result) == 1.0
    per_task: dict = {}
    for p, s in m.seeds:
        per_task.setdefault(p, []).append(s)
    assert per_task and all(sorted(v) == [0, 1, 2] for v in per_task.values()), per_task


def test_task_text_states_which_models_drop_the_seed():
    """sciencearena-review 2026-11-09 (MAJOR): kaggle-benchmarks 0.6.2 drops `seed` for google/*,
    several openai/* and newer grok models (proxy_openai._should_remove_seed), so "repeated
    trials are distinct requests" was false for them. The task text and MANIFEST must say so."""
    assert "distinct requests" not in export_kaggle._TASK_PY
    assert "drops the seed" in export_kaggle._TASK_PY
    src = inspect.getsource(export_kaggle)
    assert "0.6.1" not in src.split("\"model_call\"")[1].split("\"failure_policy\"")[0]
    assert "drops the seed" in src.split("\"model_call\"")[1].split("\"failure_policy\"")[0]


# 2026-11-12 consult (Sonnet, docs/consults/2026-11-12-quote-locate, finding 2): a scorer that
# locates quotes in the task input gets that input beside the key in answers.json. An answer
# entry without it (an answers.json older than the scorer) must refuse, never score 0.0.
def test_a_quote_locating_bundle_refuses_an_answer_entry_without_the_task_input(tmp_path):
    arena = "significance-language-v1"
    out = tmp_path / "kb"
    # The prompt is named, not inferred: significance-language-v1 binds none in arena.yaml and
    # the run files the inference reads are not in the public mirror. This test is about the
    # answer-entry shape, so the prompt the site's players use is passed deliberately.
    tpl = REPO / "players" / "prompts" / "significance_language.txt"
    assert export_kaggle.export_arena(arena, export_kaggle.current_task_set(arena), out,
                                      prompt_template=tpl) > 0
    root = next(p for p in out.iterdir() if p.is_dir())
    ans_file = next((root / "data").glob("*.revealed.answers.json"))
    answers = json.loads(ans_file.read_text(encoding="utf-8"))
    tid, entry = next(iter(answers.items()))
    assert "__msa_task_input__" in entry and "ground_truth" in entry
    score_reply = _load_score_reply(root)
    gold = entry["ground_truth"]
    perfect = {"flags": [{**f, "confidence": 1.0} for f in gold.get("flags", [])]}
    assert score_reply(json.dumps(perfect), entry)["primary"] == 1.0
    with pytest.raises(OSError):
        score_reply(json.dumps(perfect), gold)          # the stale shape: key alone


# --- d-1c0c10: Kaggle launch prerequisites that are code ------------------------------------

@pytest.mark.parametrize("arena_id", LAUNCH_ARENAS)
def test_a_launch_arena_binds_its_prompt_to_its_current_task_set(arena_id):
    """The prompt a bundle carries is declared, not inferred from run files the public mirror
    never ships; where run files exist the declaration must equal what the site's players used."""
    from framework import prompt_binding
    from framework.discovery import load_arena
    ts = export_kaggle.current_task_set(arena_id)
    bound = prompt_binding.bound_prompt(load_arena(ARENAS / arena_id)["manifest"], ts)
    assert bound, f"{arena_id} {ts}: arena.yaml task_set_versions[].prompt is not declared"
    assert (REPO / bound).is_file(), bound
    if (ARENAS / arena_id / "runs").is_dir():  # private repository only
        try:  # the current set's own runs decide where they name a template ...
            played = export_kaggle.played_template(arena_id, ts)
        except export_kaggle.ExportRefused:
            # ... sprite-plausibility-v1 v2's runs name none (a multi-player batch file and a
            # non-model player), so the arena's runs across sets are the evidence there.
            played = export_kaggle.played_template(arena_id)
        assert played.resolve() == (REPO / bound).resolve()


def test_a_generated_private_split_is_not_called_held_out(tmp_path):
    label, sentence = export_kaggle.private_split_nature(ARENA)
    assert label == "fresh draw" and "not held-out data" in sentence
    py = export_kaggle._write_task(tmp_path, arena_id=ARENA, task_set="v1", split="private",
                                   n_tasks=9, trials=1, filename="task_private.py", floors={})
    text = py.read_text(encoding="utf-8")
    assert "private (fresh draw)" in text and "private (held-out)" not in text


def test_a_real_holdout_dir_with_material_is_called_held_out(tmp_path, monkeypatch):
    arena = tmp_path / "arenas" / "x-v1"
    (arena / "task_sets" / "v1" / "_held_out").mkdir(parents=True)
    (arena / "arena.yaml").write_text("benchmark_splits:\n  private: {seed_source: secret_file, "
                                      "real_holdout_dir: task_sets/v1/_held_out}\n", encoding="utf-8")
    monkeypatch.setattr(export_kaggle, "arenas_root", lambda: tmp_path / "arenas")
    monkeypatch.setattr(export_kaggle, "load_arena", lambda d: {"manifest": __import__("yaml").safe_load(
        (Path(d) / "arena.yaml").read_text(encoding="utf-8"))})
    assert export_kaggle.private_split_nature("x-v1")[0] == "fresh draw"  # empty dir: nothing held out
    (arena / "task_sets" / "v1" / "_held_out" / "a.json").write_text("{}", encoding="utf-8")
    assert export_kaggle.private_split_nature("x-v1")[0] == "held-out"


def test_the_manifest_states_the_failure_policy_and_known_limitations(bundle):
    root, _, _ = bundle
    m = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    assert "= 0.0" in m["failure_policy"] and "left out" in m["failure_policy"]
    assert m["known_limitations"] and any("self-attested" in x for x in m["known_limitations"])
    assert any("fresh draw" in x for x in m["known_limitations"])
