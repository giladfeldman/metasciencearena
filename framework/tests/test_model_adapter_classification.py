"""Every adapter class is classified: does it call a model, and how is its call observed? (d-1a39e4)

MECHANISM. The run gate (framework.preflight.spends / record_problems), the fallback clock check
(framework.timeouts.undeclared_clock_players) and the containment fallback
(framework.hermetic.containment_state) decided "is this a model player?" by EXACT class-name
membership. A subclass of a model-calling class (CodexCliAdapter < SubprocessCliAdapter, 16
players) and a model-calling class nobody listed (I4RPipelineAdapter) were therefore treated as
local tools: three idv1 Codex runs passed the gate that refused the other ten (2026-11-16).

CLASS MEMBERS, one test each:
  * preflight.spends                   - subclass of a listed class; unlisted model class
  * preflight.record_problems          - the call evidence checks for the same two shapes
  * timeouts.undeclared_clock_players  - same membership test, raw adapter_class spelling
  * hermetic.CLI_ADAPTER_CLASSES       - Codex absent from the containment fallback list
  * the registry as a whole            - every adapter class in players/registry.yaml must be
                                         classified model / not-model, so a new class cannot
                                         silently fall through again.
"""
from __future__ import annotations

from pathlib import Path

import yaml

import framework.runner  # noqa: F401 - loads every adapter class
from framework import hermetic, preflight, timeouts

REPO_ROOT = Path(__file__).resolve().parents[2]


def _registry_classes() -> set[str]:
    data = yaml.safe_load((REPO_ROOT / "players" / "registry.yaml").read_text(encoding="utf-8"))
    players = data["players"] if isinstance(data, dict) else data
    return {str(p["adapter_class"]).rsplit(".", 1)[-1]
            for p in players if isinstance(p, dict) and p.get("adapter_class")}


def test_subclass_of_a_cli_model_class_spends():
    assert preflight.spends({"adapter_class": "CodexCliAdapter"})


def test_unlisted_model_pipeline_spends():
    assert preflight.spends({"adapter_class": "I4RPipelineAdapter"})


def test_local_tools_do_not_spend():
    for cls in ("RCliAdapter", "StatsPipelineAdapter", "GrobidTextAdapter", "HttpAdapter",
                "ScimetoReplicationApiAdapter", "MetacheckDevAdapter", "PdftotextSubprocessAdapter"):
        assert not preflight.spends({"adapter_class": cls}), cls


def test_codex_record_without_call_evidence_is_a_problem():
    rec = {"env_sha": "e" * 64, "status": "ok", "model_call": None}
    probs = preflight.record_problems(rec, {"player_id": "p", "adapter_class": "CodexCliAdapter"},
                                      request_sent=True)
    assert "no call_config_sha256" in probs
    assert any("model_call" in p for p in probs)


def test_i4r_record_without_call_config_is_a_problem():
    rec = {"env_sha": "e" * 64, "status": "ok"}
    probs = preflight.record_problems(rec, {"player_id": "p", "adapter_class": "I4RPipelineAdapter"},
                                      request_sent=True)
    assert "no call_config_sha256" in probs


def test_undeclared_clock_catches_codex():
    entry = {"player_id": "codex-x", "adapter_class": "CodexCliAdapter"}
    assert timeouts.undeclared_clock_players([entry], None) == ["codex-x"]


def test_codex_is_a_declared_cli_class_for_containment():
    assert "CodexCliAdapter" in hermetic.CLI_ADAPTER_CLASSES
    assert hermetic.containment_state({"provenance": {"adapter_class": "CodexCliAdapter"}}) == \
        hermetic.CONTAINMENT_UNCONTROLLED


def test_every_registered_subclass_of_a_cli_class_is_declared():
    """A subclass of a declared CLI adapter must be declared too (the site build reads the
    name list, not the class tree)."""
    from framework.player_adapter import _ADAPTER_CLASSES
    by_name = dict(_ADAPTER_CLASSES)
    missing = sorted(
        name for name, cls in by_name.items()
        if name not in hermetic.CLI_ADAPTER_CLASSES
        and any(b.__name__ in hermetic.CLI_ADAPTER_CLASSES for b in cls.__mro__[1:])
    )
    assert not missing, f"CLI adapter subclasses missing from hermetic.CLI_ADAPTER_CLASSES: {missing}"


def test_every_registry_adapter_class_is_classified():
    unclassified = sorted(c for c in _registry_classes()
                          if not preflight.is_model_class(c) and c not in preflight.NON_MODEL_ADAPTER_CLASSES)
    assert not unclassified, (
        "adapter classes in players/registry.yaml that are neither model-calling nor declared in "
        f"preflight.NON_MODEL_ADAPTER_CLASSES: {unclassified}")


def test_non_model_list_never_overlaps_a_model_class():
    overlap = sorted(c for c in preflight.NON_MODEL_ADAPTER_CLASSES if preflight.is_model_class(c))
    assert not overlap, overlap
