"""Debt bundle S3 (2026-12-05): one test per fixed member of each defect class."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from framework import timeouts
from framework.answer_parse import extract_json_value
from framework.audit import transport_error_counts
from framework.container import _reraise_child_error
from framework.registry import retired_problem
from framework.runner import is_cloud_player

REPO = Path(__file__).resolve().parents[2]
REGISTRY = yaml.safe_load((REPO / "players" / "registry.yaml").read_text(encoding="utf-8"))
DEAD_NIM = {"nvidia/nemotron-3-super-120b-a12b", "nvidia/nvidia-nemotron-nano-9b-v2",
            "openai/gpt-oss-20b", "meta/llama-3.2-90b-vision-instruct"}


@pytest.mark.parametrize("entry", [e for e in REGISTRY if e.get("openai_model") in DEAD_NIM],
                         ids=lambda e: e["player_id"])
def test_nim_models_that_answer_410_are_retired(entry):  # d-3072a9, d-8a86cd
    assert retired_problem(entry) is None and entry.get("retired")


@pytest.mark.parametrize("entry", [e for e in REGISTRY if e.get("openai_api_key_env") == "MISTRAL_API_KEY"
                                   or e.get("openai_api_key_env") == "MISTRAL_API_KEY"],
                         ids=lambda e: e["player_id"])
def test_mistral_players_are_retired_while_the_key_has_zero_quota(entry):  # d-fe3b78
    assert entry.get("retired")


def test_every_regcheck_shim_player_is_classified_cloud():  # d-8815d5
    shims = [e for e in REGISTRY if e.get("adapter_class") == "RegcheckShimAdapter"]
    assert shims and all(is_cloud_player(e) for e in shims)


def test_json_reply_quoting_a_close_tag_is_not_cut():  # d-6fe73b
    assert extract_json_value('{"result": "see </think> done", "n": 1}') == {"result": "see </think> done", "n": 1}
    assert extract_json_value('<think>draft {"a": 0}</think>{"a": 1}') == {"a": 1}


def test_container_error_keeps_the_child_type_once():  # d-eaf9df
    e = _reraise_child_error("ProxyError: x: y")
    assert f"{type(e).__name__}: {e}" == "ProxyError: x: y" and isinstance(e, RuntimeError)
    p = _reraise_child_error("plain message")
    assert type(p) is RuntimeError


@pytest.mark.parametrize("err", ["RunnerContainerFailed: exit 125: docker daemon",
                                 "RunRecordValidationError: invalid usage: x"])
def test_infrastructure_failures_are_transport_failures(err):  # d-fdb92e
    assert timeouts.is_transport_failure(err)
    assert timeouts.is_transport_failure("RuntimeError: " + err)  # one container re-wrap


def test_transport_failures_in_a_run_file_are_counted():  # d-467a45
    recs = [{"player_id": "a", "score": {"breakdown": {"error": "ConnectionError: x"}}},
            {"player_id": "a", "score": {"primary": 1.0}}, {"player_id": "b", "score": {"primary": 0.0}}]
    assert transport_error_counts(recs) == {"a": (1, 2)}


def test_regcheck_mostly_degraded_run_errors():  # d-f56108
    from types import SimpleNamespace
    from players.adapters.regcheck_shim import _refuse_failed_run
    ok = {"deviation_judgement": "yes"}
    bad = {"deviation_judgement": "Insufficient evidence"}
    proc = SimpleNamespace(returncode=0, stderr="")
    _refuse_failed_run(proc, [ok, ok, bad], 3)  # one of three degraded: partial answer
    with pytest.raises(RuntimeError, match="degraded 2 of 3"):
        _refuse_failed_run(proc, [ok, bad, bad], 3)


def test_open_defect_gates_list_the_current_scorer_formula_id():  # d-9a6cd3 (class: every arena with a gate)
    import importlib.util
    for arena_yaml in (REPO / "arenas").glob("*/arena.yaml"):
        cfg = yaml.safe_load(arena_yaml.read_text(encoding="utf-8")) or {}
        scorer = arena_yaml.parent / "scorer.py"
        if not scorer.exists():
            continue
        spec = importlib.util.spec_from_file_location("_s3_" + arena_yaml.parent.name.replace("-", "_"), scorer)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:
            continue
        fid = getattr(mod, "FORMULA_ID", None)
        for ver in cfg.get("task_sets", cfg.get("versions", [])) or []:
            for d in (ver.get("known_defects") or []) if isinstance(ver, dict) else []:
                ids = d.get("formula_ids")
                if fid and ids and d.get("fixed_in") is None:
                    assert fid in ids, f"{arena_yaml.parent.name}: {d.get('id')} omits {fid}"
