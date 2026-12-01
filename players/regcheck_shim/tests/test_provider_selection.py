"""Tests for RegcheckShimAdapter provider selection (groq / deepseek / openai).

These cover the 2026-07-02 multi-provider wiring — one adapter class serving three
distinct players via the registry fields `regcheck_client` / `regcheck_model` —
WITHOUT starting regcheck or hitting any network. We stub out the shim server so
prepare() exercises only the client-resolution + key-validation logic.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from framework.player_adapter import build_adapter
from players.adapters import regcheck_shim
from players.adapters.regcheck_shim import RegcheckShimAdapter
from players.regcheck_shim import regcheck_to_runrecords as rr

# The public mirror leaves out arenas it does not publish, prereg-deviation-fullpaper-v1
# among them. Tests that play a full-paper task need its catalog; there they skip, naming
# the file. The shim itself refuses without it (test_a_missing_or_empty_catalog_is_refused).
needs_fullpaper = pytest.mark.skipif(
    not rr.FULLPAPER_DIMENSIONS_YAML.is_file(),
    reason=f"needs {rr.FULLPAPER_DIMENSIONS_YAML.as_posix()}, absent from this checkout "
           "(the public mirror does not publish prereg-deviation-fullpaper-v1)")


@pytest.fixture(autouse=True)
def _no_server(monkeypatch, tmp_path):
    """Stop prepare() from actually binding a socket / starting a thread."""
    class _FakeServer:
        server_address = ("127.0.0.1", 65535)

        def serve_forever(self):  # never called (thread is stubbed)
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(regcheck_shim.openai_shim, "make_server", lambda port=0: _FakeServer())

    class _FakeThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(regcheck_shim.threading, "Thread", _FakeThread)
    # A REGCHECK_DIR with a backend/cli.py so prepare() passes its path check.
    rc = tmp_path / "regcheck"
    (rc / "backend").mkdir(parents=True)
    (rc / "backend" / "cli.py").write_text("# stub\n", encoding="utf-8")
    monkeypatch.setenv("REGCHECK_DIR", str(rc))
    monkeypatch.setenv("REGCHECK_PYTHON", str(tmp_path / "python.exe"))
    # load_dimension_kinds reads the real catalog; keep it working by no-op patch.
    monkeypatch.setattr(regcheck_shim, "load_dimension_kinds", lambda *a, **k: {})


def _adapter(**registry_extra):
    entry = {
        "player_id": registry_extra.pop("player_id", "regcheck-x"),
        "player_version": "regcheck-test",
        "player_type": "tool",
        "adapter_class": "RegcheckShimAdapter",
        "confidence_strategy": "native",
        "deterministic": False,
        "cli_effort": registry_extra.pop("cli_effort", "low"),
        **registry_extra,
    }
    return build_adapter(entry)


def test_registry_client_overrides_env(monkeypatch):
    # env says groq, registry pins deepseek -> deepseek wins.
    monkeypatch.setenv("REGCHECK_CLIENT", "groq")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    a = _adapter(regcheck_client="deepseek", regcheck_model="deepseek-chat")
    assert isinstance(a, RegcheckShimAdapter)
    a.prepare()
    assert a._client == "deepseek"
    assert a._registry_model == "deepseek-chat"


def test_deepseek_requires_its_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    a = _adapter(regcheck_client="deepseek")
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        a.prepare()


def test_groq_requires_its_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    a = _adapter(regcheck_client="groq")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        a.prepare()


def test_openai_needs_no_provider_key(monkeypatch):
    # openai routes through the codex shim -> no provider key required to prepare().
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-5.5")
    a.prepare()  # must not raise
    assert a._client == "openai"


def test_a_codex_players_effort_never_carries_over_to_the_next(monkeypatch):
    # 2026-11-01: the shim keeps the effort in a module global; a player without one
    # must be refused, not run at the previous player's level.
    from players.regcheck_shim import openai_shim
    monkeypatch.delenv("REGCHECK_SHIM_CODEX_EFFORT", raising=False)
    monkeypatch.setattr(openai_shim, "CODEX_EFFORT", None)
    _adapter(regcheck_client="openai", regcheck_model="gpt-5.5", cli_effort="high").prepare()
    assert openai_shim.CODEX_EFFORT == "high"
    with pytest.raises(RuntimeError, match="needs cli_effort"):
        _adapter(regcheck_client="openai", regcheck_model="gpt-5.5", cli_effort=None).prepare()


def test_a_codex_players_model_never_carries_over_to_the_next(monkeypatch):
    # 2026-11-26: the model sat in the same module global as the effort but was set only
    # when the registry named one, so a player without a model ran the previous player's.
    # Found when the public-mirror suite first ran in shards and test_shim lost the model
    # an earlier test file had left behind.
    from players.regcheck_shim import openai_shim
    monkeypatch.delenv("REGCHECK_SHIM_CODEX_MODEL", raising=False)
    monkeypatch.setattr(openai_shim, "CODEX_MODEL", "")
    _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna").prepare()
    assert openai_shim.CODEX_MODEL == "gpt-6-luna"
    with pytest.raises(RuntimeError, match="needs regcheck_model"):
        _adapter(regcheck_client="openai").prepare()
    monkeypatch.setenv("REGCHECK_SHIM_CODEX_MODEL", "gpt-5.5")
    _adapter(regcheck_client="openai").prepare()
    assert openai_shim.CODEX_MODEL == "gpt-5.5"


def test_three_players_are_distinct_and_load():
    # Sanity: the three registry ids build distinct adapters of the same class.
    ids = {"regcheck-groq": "groq", "regcheck-deepseek": "deepseek", "regcheck-openai": "openai"}
    built = {pid: _adapter(player_id=pid, regcheck_client=c) for pid, c in ids.items()}
    assert all(isinstance(a, RegcheckShimAdapter) for a in built.values())
    assert len({id(a) for a in built.values()}) == 3
    assert {a.player_id for a in built.values()} == set(ids)


# ---- 2026-10-30: pinned RegCheck versions and the Groq-for-GPUStack route ----------

def _clone(tmp_path, monkeypatch, sha):
    import subprocess
    home = tmp_path / "rc_home"
    d = home / f"regcheck-{sha[:7]}"
    (d / "backend").mkdir(parents=True)
    (d / "backend" / "cli.py").write_text("# stub\n", encoding="utf-8")
    real_run = subprocess.run

    def fake_run(argv, *a, **kw):
        if list(argv[:2]) == ["git", "-C"] and "rev-parse" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=sha + "\n", stderr="")
        return real_run(argv, *a, **kw)

    monkeypatch.setattr(regcheck_shim.subprocess, "run", fake_run)
    monkeypatch.setenv("REGCHECK_HOME", str(home))
    return d


def test_a_pinned_commit_resolves_its_own_clone(monkeypatch, tmp_path):
    d = _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-5.5", regcheck_commit="50c8017")
    a.prepare()
    assert a._regcheck_dir == d


def test_a_clone_at_another_commit_is_refused(monkeypatch, tmp_path):
    # The label must name the RegCheck that actually ran (no pretending).
    _clone(tmp_path, monkeypatch, "bdb961d0000000000000000000000000000000000")
    (tmp_path / "rc_home" / "regcheck-bdb961d").rename(tmp_path / "rc_home" / "regcheck-50c8017")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-5.5", regcheck_commit="50c8017")
    with pytest.raises(RuntimeError, match="50c8017"):
        a.prepare()


def test_groq_gpustack_requires_the_groq_key(monkeypatch, tmp_path):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    a = _adapter(regcheck_client="groq-gpustack", regcheck_commit="50c8017")
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        a.prepare()


def test_groq_gpustack_points_regchecks_gpustack_client_at_groq(monkeypatch, tmp_path):
    import json
    import subprocess
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    a = _adapter(regcheck_client="groq-gpustack", regcheck_model="openai/gpt-oss-120b",
                 regcheck_commit="50c8017")
    a.prepare()
    seen = {}

    def fake_cli(argv, *args, **kw):
        if "general" in argv:
            seen.update(argv=list(argv), env=kw["env"])
            if "--dimensions-csv" in argv:
                seen["csv"] = Path(argv[argv.index("--dimensions-csv") + 1]).read_text(
                    encoding="utf-8")
            out = argv[argv.index("--output") + 1]
            Path(out).write_text(json.dumps(_ONE_JUDGED), encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        raise AssertionError(argv)

    monkeypatch.setattr(regcheck_shim.subprocess, "run", fake_cli)
    a.play_task({"arena_id": "prereg-deviation-v1", "input": {
        "preregistration": "p", "paper": "q", "dimensions": ["hypotheses"]}}, timeout_s=30)
    argv, env = seen["argv"], seen["env"]
    assert argv[argv.index("--client") + 1] == "gpustack"
    assert env["GPUSTACK_BASE_URL"] == "https://api.groq.com/openai/v1"
    assert env["GPUSTACK_API_KEY"] == "gsk-test" and "gsk-test" not in argv
    assert env["GPUSTACK_MODEL"] == "openai/gpt-oss-120b"
    assert env["EMBEDDINGS_BASE_URL"].startswith("http://127.0.0.1:")


def test_openai_registry_model_selects_the_codex_model(monkeypatch, tmp_path):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setattr(regcheck_shim.openai_shim, "CODEX_MODEL", "")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", regcheck_commit="50c8017")
    a.prepare()
    assert regcheck_shim.openai_shim.CODEX_MODEL == "gpt-6-luna"


def test_nvidia_gpustack_points_regchecks_gpustack_client_at_nvidia_nim(monkeypatch, tmp_path):
    # 2026-10-30: Groq's free tier caps every chat model at <= 8000 tokens/minute, below one
    # full-paper RegCheck request (8260 measured), so the free route moves to NVIDIA NIM.
    import json
    import subprocess
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="nvidia-gpustack", regcheck_model="openai/gpt-oss-20b",
                 regcheck_commit="50c8017")
    a.prepare()
    seen = {}

    def fake_cli(argv, *args, **kw):
        if "general" in argv:
            seen.update(argv=list(argv), env=kw["env"])
            if "--dimensions-csv" in argv:
                seen["csv"] = Path(argv[argv.index("--dimensions-csv") + 1]).read_text(
                    encoding="utf-8")
            out = argv[argv.index("--output") + 1]
            Path(out).write_text(json.dumps(_ONE_JUDGED), encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        raise AssertionError(argv)

    monkeypatch.setattr(regcheck_shim.subprocess, "run", fake_cli)
    a.play_task({"arena_id": "prereg-deviation-v1", "input": {
        "preregistration": "p", "paper": "q", "dimensions": ["hypotheses"]}}, timeout_s=30)
    argv, env = seen["argv"], seen["env"]
    assert argv[argv.index("--client") + 1] == "gpustack"
    assert env["GPUSTACK_BASE_URL"] == "https://integrate.api.nvidia.com/v1"
    assert env["GPUSTACK_API_KEY"] == "nvapi-test" and "nvapi-test" not in argv
    assert env["GPUSTACK_MODEL"] == "openai/gpt-oss-20b"


def test_nvidia_gpustack_requires_the_nvidia_key(monkeypatch, tmp_path):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    a = _adapter(regcheck_client="nvidia-gpustack", regcheck_commit="50c8017")
    with pytest.raises(RuntimeError, match="NVIDIA_NIM_API_KEY"):
        a.prepare()


_ONE_JUDGED = {"items": [{"dimension": "hypotheses", "deviation_judgement": "no"}]}


def _capture_cli(monkeypatch, payload=None, returncode=0, stderr="", during=None):
    import json
    import subprocess
    seen = {}

    def fake_cli(argv, *args, **kw):
        if "general" in argv:
            seen.update(argv=list(argv), env=kw["env"])
            if "--dimensions-csv" in argv:
                seen["csv"] = Path(argv[argv.index("--dimensions-csv") + 1]).read_text(
                    encoding="utf-8")
            if during:
                during(seen)  # runs while "RegCheck" is running, e.g. to make shim calls
            out = argv[argv.index("--output") + 1]
            Path(out).write_text(json.dumps(_ONE_JUDGED if payload is None else payload),
                                 encoding="utf-8")
            return subprocess.CompletedProcess(argv, returncode, stdout="", stderr=stderr)
        raise AssertionError(argv)

    monkeypatch.setattr(regcheck_shim.subprocess, "run", fake_cli)
    return seen


@pytest.mark.parametrize("client,model", [("openai", "gpt-6-luna"),
                                          ("nvidia-gpustack", "openai/gpt-oss-20b")])
def test_nim_embeddings_replace_the_hashing_stand_in(monkeypatch, tmp_path, client, model):
    # 2026-10-30 smoke: with the shim's hashing pseudo-embeddings RegCheck's retrieval scored
    # 0.00-0.22 relevance, i.e. near-random passages. A player may pin real embeddings.
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client=client, regcheck_model=model, regcheck_commit="50c8017",
                 regcheck_embeddings="nvidia-nim")
    a.prepare()
    seen = _capture_cli(monkeypatch)
    a.play_task({"arena_id": "prereg-deviation-v1", "input": {
        "preregistration": "p", "paper": "q", "dimensions": ["hypotheses"]}}, timeout_s=30)
    argv, env = seen["argv"], seen["env"]
    assert env["EMBEDDINGS_BASE_URL"] == "https://integrate.api.nvidia.com/v1"
    assert env["EMBEDDINGS_API_KEY"] == "nvapi-test" and "nvapi-test" not in argv
    assert argv[argv.index("--embedding-model") + 1] == "nvidia/nemotron-3-embed-1b"


def test_nim_embeddings_require_the_nvidia_key(monkeypatch, tmp_path):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-5.5", regcheck_commit="50c8017", regcheck_embeddings="nvidia-nim")
    with pytest.raises(RuntimeError, match="NVIDIA_NIM_API_KEY"):
        a.prepare()


def test_an_unknown_embeddings_route_is_refused(monkeypatch, tmp_path):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    with pytest.raises(ValueError, match="regcheck_embeddings"):
        _adapter(regcheck_client="openai", regcheck_model="gpt-5.5", regcheck_commit="50c8017", regcheck_embeddings="magic")


# d-6ea3b2: NIM answered 410 Gone for a retired model and RegCheck still wrote a
# result.json; the adapter scored 8 tasks as "0 deviations". Every way a RegCheck run can
# fail without a judgement must raise (an errored record), never return an empty output.
_DEGRADED = {"dimension": "Hypotheses", "deviation_judgement": "Insufficient evidence",
             "deviation_information": "RegCheck couldn’t parse the model’s response "
                                      "for this dimension, so no judgement was made."}


@pytest.mark.parametrize("arena_id", [
    "prereg-deviation-v1", pytest.param("prereg-deviation-fullpaper-v1", marks=needs_fullpaper)])
@pytest.mark.parametrize("case,payload,returncode,stderr", [
    ("no items", {"items": []}, 0, ""),
    ("not a dict", [], 0, ""),
    ("every dimension degraded", {"items": [_DEGRADED, dict(_DEGRADED, dimension="Sample size")]},
     0, "openai.APIStatusError: Error code: 410 - Gone"),
    ("unknown verdicts only", {"items": [{"dimension": "Hypotheses", "deviation_judgement": ""}]},
     0, ""),
    ("non-zero exit with a result", _ONE_JUDGED, 1, "Traceback: provider failed"),
])
def test_a_failed_regcheck_run_raises_instead_of_scoring_empty(
        monkeypatch, tmp_path, arena_id, case, payload, returncode, stderr):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="nvidia-gpustack", regcheck_model="openai/gpt-oss-20b",
                 regcheck_commit="50c8017")
    a.prepare()
    _capture_cli(monkeypatch, payload=payload, returncode=returncode, stderr=stderr)
    with pytest.raises(RuntimeError, match="regcheck"):
        a.play_task({"arena_id": arena_id, "input": {
            "preregistration": "p", "paper": "q", "dimensions": ["hypotheses", "sample_size"]}},
            timeout_s=30)


@needs_fullpaper
def test_a_partly_judged_run_is_still_scored(monkeypatch, tmp_path):
    # One genuine verdict is a real (partial) answer: scored, the other dimension missed.
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="nvidia-gpustack", regcheck_model="openai/gpt-oss-20b",
                 regcheck_commit="50c8017")
    a.prepare()
    _capture_cli(monkeypatch, payload={"items": [
        {"dimension": "Hypotheses", "deviation_judgement": "yes"}, _DEGRADED]})
    out = a.play_task({"arena_id": "prereg-deviation-fullpaper-v1", "input": {
        "preregistration": "p", "paper": "q", "dimensions": ["hypotheses", "sample_size"]}},
        timeout_s=30)
    assert [d["dimension"] for d in out["deviations"]] == ["hypotheses"]


# Review 2026-11-28 (sciencearena-review, finding 1): the "judged none" guard counted raw
# RegCheck items, but the full-paper output keeps only items that map to a requested arena
# dimension. A run whose only verdicts are for dimensions the task did not ask about (a
# preset's Transformations / an unrequested one) or for unmappable names scored as a clean
# "0 deviations". The class: every path where raw verdicts exist but none survive mapping.
@needs_fullpaper
@pytest.mark.parametrize("dimension_set,items", [
    ("psychology", [{"dimension": "Transformations", "deviation_judgement": "yes"}, _DEGRADED]),
    ("psychology", [{"dimension": "Sample size", "deviation_judgement": "no"}]),   # not asked
    (None, [{"dimension": "Something RegCheck invented", "deviation_judgement": "yes"}]),
])
def test_a_run_with_no_verdict_on_a_requested_dimension_raises(
        monkeypatch, tmp_path, dimension_set, items):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", regcheck_commit="50c8017",
                 regcheck_embeddings="nvidia-nim", regcheck_dimension_set=dimension_set)
    a.prepare()
    _capture_cli(monkeypatch, payload={"items": items})
    with pytest.raises(RuntimeError, match="requested dimension"):
        a.play_task({"arena_id": _FP, "input": {"preregistration": "p", "paper": "q",
                     "dimensions": ["hypotheses", "data_exclusion"]}}, timeout_s=30)


# d-420574 ablations: RegCheck's own psychology preset, and keywords borrowed from its
# presets for the dimensions its name index misses. Separate players; the published
# RegCheck-Luna row (neither field) is unchanged.
_FP = "prereg-deviation-fullpaper-v1"


def _keyword_clone(tmp_path, monkeypatch):
    import json
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    import os
    rc = Path(os.environ["REGCHECK_HOME"]) / "regcheck-50c8017"
    (rc / "backend" / "data").mkdir(parents=True, exist_ok=True)
    sets = {"psychology": {"dimensions": [
                {"dimension": "Inclusion and exclusion criteria", "keywords": ["exclud", "attention check"]}]},
            "economics": {"dimensions": [
                {"dimension": "Inference & multiple-hypothesis testing", "keywords": ["bonferroni"]}]},
            "clinical": {"dimensions": [
                {"dimension": "Method of randomisation and allocation", "keywords": ["randomi"]}]}}
    (rc / "backend" / "data" / "discipline_dimensions.json").write_text(
        json.dumps({"order": list(sets), "sets": sets}), encoding="utf-8")
    return rc


@needs_fullpaper
def test_the_published_luna_player_sends_the_arena_csv_through_regchecks_own_cli(monkeypatch, tmp_path):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", regcheck_commit="50c8017",
                 regcheck_embeddings="nvidia-nim")
    a.prepare()
    seen = _capture_cli(monkeypatch)
    a.play_task({"arena_id": _FP, "input": {"preregistration": "p", "paper": "q",
                                            "dimensions": ["hypotheses", "data_exclusion"]}}, timeout_s=30)
    argv = seen["argv"]
    assert argv[1:3] == ["-m", "backend.cli"] and "--dimension-set" not in argv
    assert seen["csv"].splitlines()[0] == "dimension,definition"


@needs_fullpaper
def test_the_psychology_preset_player_uses_regchecks_preset_and_maps_it_back(monkeypatch, tmp_path):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", regcheck_commit="50c8017",
                 regcheck_embeddings="nvidia-nim", regcheck_dimension_set="psychology")
    a.prepare()
    seen = _capture_cli(monkeypatch, payload={"items": [
        {"dimension": "Inclusion and exclusion criteria", "deviation_judgement": "yes"},
        {"dimension": "Hypotheses", "deviation_judgement": "no"},
        {"dimension": "Transformations", "deviation_judgement": "no"},      # no arena dimension
        {"dimension": "Sample size", "deviation_judgement": "missing"},     # not asked
    ]})
    out = a.play_task({"arena_id": _FP, "input": {"preregistration": "p", "paper": "q",
                       "dimensions": ["hypotheses", "data_exclusion", "randomization"]}}, timeout_s=30)
    argv = seen["argv"]
    assert argv[argv.index("--dimension-set") + 1] == "psychology"
    assert "--dimensions-csv" not in argv
    got = {d["dimension"]: d["judgement"] for d in out["deviations"]}
    assert got == {"data_exclusion": "deviation", "hypotheses": "no_deviation"}


@needs_fullpaper
def test_the_keyword_player_borrows_regchecks_preset_keywords(monkeypatch, tmp_path):
    _keyword_clone(tmp_path, monkeypatch)
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", regcheck_commit="50c8017",
                 regcheck_embeddings="nvidia-nim", regcheck_keywords="borrowed")
    a.prepare()
    seen = _capture_cli(monkeypatch)
    a.play_task({"arena_id": _FP, "input": {"preregistration": "p", "paper": "q", "dimensions": [
        "hypotheses", "data_exclusion", "inference_criteria", "randomization", "indices"]}},
        timeout_s=30)
    argv = seen["argv"]
    assert argv[1].endswith("cli_with_keywords.py") and argv[2] == "general"
    import csv as _csv
    import io
    rows = {r["dimension"]: r["keywords"] for r in _csv.DictReader(io.StringIO(seen["csv"]))}
    assert rows == {"Hypotheses": "", "Data exclusion": "exclud|attention check",
                    "Inference criteria": "bonferroni", "Randomization": "randomi", "Indices": ""}


def test_a_keyword_source_missing_from_the_clone_is_refused(monkeypatch, tmp_path):
    rc = _keyword_clone(tmp_path, monkeypatch)
    (rc / "backend" / "data" / "discipline_dimensions.json").write_text(
        '{"order": [], "sets": {}}', encoding="utf-8")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", regcheck_commit="50c8017",
                 regcheck_embeddings="nvidia-nim", regcheck_keywords="borrowed")
    a.prepare()
    _capture_cli(monkeypatch)
    with pytest.raises(ValueError, match="no keywords"):
        a.play_task({"arena_id": _FP, "input": {"preregistration": "p", "paper": "q",
                                                "dimensions": ["data_exclusion"]}}, timeout_s=30)


@pytest.mark.parametrize("extra,match", [
    ({"regcheck_dimension_set": "astrology"}, "regcheck_dimension_set"),
    ({"regcheck_keywords": "invented"}, "regcheck_keywords"),
    ({"regcheck_dimension_set": "psychology", "regcheck_keywords": "borrowed"}, "separate"),
])
def test_unknown_or_combined_ablations_are_refused(extra, match):
    with pytest.raises(ValueError, match=match):
        _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", **extra)


def test_the_keyword_wrapper_adds_csv_keywords_to_regchecks_own_loader(tmp_path, monkeypatch):
    # A stand-in RegCheck clone: its loader keeps dimension + definition only, like 50c8017's.
    import importlib.util
    import sys
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "backend" / "cli.py").write_text(
        "import csv\n"
        "SEEN = {}\n"
        "def _load_dimensions_from_csv(p):\n"
        "    with open(p, newline='', encoding='utf-8') as fh:\n"
        "        return [{'dimension': r['dimension'], 'definition': r.get('definition', '')}\n"
        "                for r in csv.DictReader(fh)]\n"
        "def main(argv=None):\n"
        "    SEEN['dims'] = _load_dimensions_from_csv(argv[-1])\n", encoding="utf-8")
    dims_csv = tmp_path / "dims.csv"
    dims_csv.write_text("dimension,definition,keywords\nData exclusion,d,exclud|attention check\n"
                        "Hypotheses,h,\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "backend", raising=False)
    monkeypatch.delitem(sys.modules, "backend.cli", raising=False)
    spec = importlib.util.spec_from_file_location(
        "cli_with_keywords",
        Path(regcheck_shim.__file__).parents[1] / "regcheck_shim" / "cli_with_keywords.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        mod.main(["general", "--dimensions-csv", str(dims_csv)])
        seen = sys.modules["backend.cli"].SEEN["dims"]
    finally:
        sys.modules.pop("backend.cli", None)
        sys.modules.pop("backend", None)
    assert seen == [{"dimension": "Data exclusion", "definition": "d",
                     "keywords": ["exclud", "attention check"]},
                    {"dimension": "Hypotheses", "definition": "h"}]


# d-c4f975: the nvidia-nim-3.5 route sends RegCheck's embeddings to the local shim, which
# forwards them to nemotron-3.5-embed-1b with the input_type that model requires.
@needs_fullpaper
def test_the_nim_35_route_forwards_embeddings_through_the_shim(monkeypatch, tmp_path):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", regcheck_commit="50c8017",
                 regcheck_embeddings="nvidia-nim-3.5")
    a.prepare()
    seen = _capture_cli(monkeypatch)
    a.play_task({"arena_id": _FP, "input": {"preregistration": "p", "paper": "q",
                                            "dimensions": ["hypotheses"]}}, timeout_s=30)
    argv, env = seen["argv"], seen["env"]
    assert env["EMBEDDINGS_BASE_URL"] == "http://127.0.0.1:65535/v1"
    assert env["EMBEDDINGS_API_KEY"] == "dummy-local-shim"
    assert "nvapi-test" not in argv
    assert argv[argv.index("--embedding-model") + 1] == "nvidia/nemotron-3.5-embed-1b"
    assert regcheck_shim.openai_shim.EMBED_FORWARD == {
        "url": "https://integrate.api.nvidia.com/v1", "api_key": "nvapi-test",
        "model": "nvidia/nemotron-3.5-embed-1b", "input_type": "query"}


@pytest.mark.parametrize("route", [None, "nvidia-nim"])
def test_a_player_without_the_forward_route_never_inherits_it(monkeypatch, tmp_path, route):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    monkeypatch.setattr(regcheck_shim.openai_shim, "EMBED_FORWARD", {"stale": True})
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", regcheck_commit="50c8017",
                 **({"regcheck_embeddings": route} if route else {}))
    a.prepare()
    assert regcheck_shim.openai_shim.EMBED_FORWARD is None


def test_the_ablation_players_share_one_new_embeddings_baseline():
    import yaml
    reg = {p["player_id"]: p for p in yaml.safe_load(
        (Path(regcheck_shim.__file__).parents[2] / "players" / "registry.yaml").read_text(
            encoding="utf-8"))}
    base = "regcheck-50c8017-codex-gpt-6-luna"
    # the published row keeps the record of what it ran (now retired by NIM)
    assert reg[base]["regcheck_embeddings"] == "nvidia-nim"
    arms = [f"{base}-nim35", f"{base}-psych-preset", f"{base}-kw-borrowed"]
    for pid in arms:
        p = reg[pid]
        assert p["regcheck_embeddings"] == "nvidia-nim-3.5", pid
        assert "nemotron-3.5-embed-1b" in p["player_version"], pid
        assert p.get("quarantine"), pid  # ablation arms stay off the board
        for k in ("regcheck_commit", "regcheck_client", "regcheck_model", "cli_effort"):
            assert p[k] == reg[base][k], (pid, k)
    assert not {"regcheck_dimension_set", "regcheck_keywords"} & set(reg[arms[0]])


# Consult 2026-11-27 round 1 (Sonnet), finding 1: RegCheck swallows a failed embeddings call
# in places (its targeted semantic search degrades to a literal scan), so a forward
# failure could still yield judgements. Any forward failure during a task must error it.
def _nim35(tmp_path, monkeypatch):
    _clone(tmp_path, monkeypatch, "50c80178e8baa3858760cf0d3d04786e23a8602b")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    a = _adapter(regcheck_client="openai", regcheck_model="gpt-6-luna", regcheck_commit="50c8017",
                 regcheck_embeddings="nvidia-nim-3.5")
    a.prepare()
    return a


def _fp_task():
    return {"arena_id": _FP, "input": {"preregistration": "p", "paper": "q",
                                       "dimensions": ["hypotheses"]}}


@needs_fullpaper
def test_a_swallowed_embeddings_failure_still_errors_the_task(monkeypatch, tmp_path):
    a = _nim35(tmp_path, monkeypatch)
    shim = regcheck_shim.openai_shim

    def regcheck_swallows_one_failure(seen):
        monkeypatch.setattr(shim, "_nim_post", lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("HTTP 429")))
        monkeypatch.setattr(shim, "_FORWARD_BACKOFF_S", (0, 0))
        with pytest.raises(RuntimeError):
            shim.forward_embeddings(["x"], shim.EMBED_FORWARD)   # RegCheck logs it, carries on

    _capture_cli(monkeypatch, during=regcheck_swallows_one_failure)  # still writes a judgement
    with pytest.raises(RuntimeError, match="embeddings"):
        a.play_task(_fp_task(), timeout_s=30)


@needs_fullpaper
def test_failures_from_an_earlier_task_do_not_error_the_next(monkeypatch, tmp_path):
    a = _nim35(tmp_path, monkeypatch)
    monkeypatch.setattr(regcheck_shim.openai_shim, "EMBED_FAILURES", 3)
    _capture_cli(monkeypatch)
    assert a.play_task(_fp_task(), timeout_s=30)["deviations"]


def test_a_transient_forward_failure_is_retried(monkeypatch):
    shim = regcheck_shim.openai_shim
    calls = []

    def flaky(url, payload, api_key):
        calls.append(1)
        if len(calls) < 3:
            import urllib.error
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
        return {"data": [{"index": 0, "embedding": [1.0]}]}

    monkeypatch.setattr(shim, "_nim_post", flaky)
    monkeypatch.setattr(shim, "_FORWARD_BACKOFF_S", (0, 0))
    monkeypatch.setattr(shim, "EMBED_FAILURES", 0)
    vecs, _ = shim.forward_embeddings(["x"], {"url": "u", "api_key": "k", "model": "m",
                                              "input_type": "query"})
    assert vecs == [[1.0]] and len(calls) == 3 and shim.EMBED_FAILURES == 0


# Finding 4: the runner prepares every adapter before playing any (framework/runner.py), so
# per-player shim settings must be applied when a task is played, not only in prepare().
@needs_fullpaper
def test_each_player_plays_with_its_own_shim_settings(monkeypatch, tmp_path):
    a = _nim35(tmp_path, monkeypatch)
    b = _adapter(player_id="regcheck-y", regcheck_client="openai", regcheck_model="gpt-other",
                 regcheck_commit="50c8017", cli_effort="high")
    b.prepare()  # prepared after a: the module now holds b's settings
    shim = regcheck_shim.openai_shim
    got = {}
    _capture_cli(monkeypatch, during=lambda s: got.update(
        fwd=shim.EMBED_FORWARD, model=shim.CODEX_MODEL, effort=shim.CODEX_EFFORT))
    a.play_task(_fp_task(), timeout_s=30)
    assert got["fwd"] and got["fwd"]["model"] == "nvidia/nemotron-3.5-embed-1b"
    assert (got["model"], got["effort"]) == ("gpt-6-luna", "low")
    b.play_task(_fp_task(), timeout_s=30)
    assert got["fwd"] is None and (got["model"], got["effort"]) == ("gpt-other", "high")


# Finding 7: on the forward route RegCheck needs no NIM key, so its environment gets none.
@needs_fullpaper
def test_the_forward_route_keeps_the_nim_key_out_of_regchecks_environment(monkeypatch, tmp_path):
    a = _nim35(tmp_path, monkeypatch)
    seen = _capture_cli(monkeypatch)
    a.play_task(_fp_task(), timeout_s=30)
    assert "nvapi-test" not in seen["env"].values()


@needs_fullpaper
def test_a_failed_judge_call_errors_the_task(monkeypatch, tmp_path):
    a = _nim35(tmp_path, monkeypatch)
    shim = regcheck_shim.openai_shim

    def one_chat_failure(seen):
        with shim._CALL_LOCK:
            shim.CHAT_FAILURES += 1

    _capture_cli(monkeypatch, during=one_chat_failure)
    with pytest.raises(RuntimeError, match="judge"):
        a.play_task(_fp_task(), timeout_s=30)


# 2026-11-29: the public mirror does not carry prereg-deviation-fullpaper-v1, so its
# catalog is absent there. Every loader must refuse by naming the file, never return an
# empty dimension list (a run with no dimensions would be scored as "0 deviations").
_LOADERS = [
    ("load_dimension_kinds", lambda c: rr.load_dimension_kinds(c)),
    ("load_fullpaper_dimensions", lambda c: rr.load_fullpaper_dimensions(c)),
    ("fullpaper_dimension_rows", lambda c: rr.fullpaper_dimension_rows(["hypotheses"], c)),
    ("_name_to_id", lambda c: rr._name_to_id(c)),
]


@pytest.mark.parametrize("state", ["missing", "empty", "not a list", "entry without id"])
@pytest.mark.parametrize("loader", [f for _, f in _LOADERS], ids=[n for n, _ in _LOADERS])
def test_a_missing_or_empty_catalog_is_refused(tmp_path, loader, state):
    catalog = tmp_path / "catalogs" / "dimensions.yaml"
    if state != "missing":
        catalog.parent.mkdir(parents=True)
        catalog.write_text({"empty": "", "not a list": "id: x\n",
                            "entry without id": "- name: Hypotheses\n"}[state], encoding="utf-8")
    with pytest.raises(rr.CatalogUnavailable) as exc:
        loader(catalog)
    assert catalog.as_posix() in str(exc.value)


def test_the_full_paper_catalog_is_present_wherever_its_arena_is():
    """`needs_fullpaper` skips when the catalog is absent, which is right only where the
    whole arena is absent (the public mirror). A checkout that has the arena but lost its
    catalog must fail here, not quietly skip the full-paper tests."""
    arena = rr.FULLPAPER_DIMENSIONS_YAML.parents[1]
    if not arena.is_dir():
        pytest.skip(f"{arena.as_posix()} is not in this checkout (public mirror)")
    assert rr.FULLPAPER_DIMENSIONS_YAML.is_file(), rr.FULLPAPER_DIMENSIONS_YAML.as_posix()
