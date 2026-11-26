"""A retired player is not selectable for a run (d-0ceabc, d-b07546).

WHY. Quarantine means "published, not yet audited"; it never stopped `framework run`
from selecting a player whose route is gone or excluded (a discontinued CLI, an
unrenewed subscription, a hosted pool barred by the 2026-10-29 no-cloud directive).
`retired: {since, reason}` keeps the entry for its published records and makes the
runner refuse it before any adapter is built.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from framework.registry import RegistryError, load_registry, refuse_retired
from framework.runner import run_tournament

ROOT = Path(__file__).resolve().parents[2]

#: The routes d-b07546 names. Each must stay retired until an owner decision lifts it.
RETIRED_ROUTES = {"gemini-pro-3-1", "cursor-grok-4-6-low-esconvert",
                  "antigravity-gemini-3-6-flash-low-replication",
                  "antigravity-gemini-3-6-flash-low-siglang",
                  "nemotron-nano-9b-grim", "nemotron-nano-9b-siglang"}


def test_the_excluded_routes_are_retired_in_the_registry():
    entries = {e["player_id"]: e for e in load_registry(ROOT / "players" / "registry.yaml")}
    missing = sorted(p for p in RETIRED_ROUTES if not entries[p].get("retired"))
    assert not missing, f"not retired: {missing}"


def test_refuse_retired_names_every_retired_entry_with_its_reason():
    entries = [{"player_id": "a", "retired": {"since": "2026-11-16", "reason": "gone"}},
               {"player_id": "b"}]
    with pytest.raises(RegistryError, match=r"a \(retired 2026-11-16: gone\)"):
        refuse_retired(entries)
    refuse_retired([{"player_id": "b"}])  # nothing retired: no error


def test_a_retired_entry_needs_a_reason_and_a_date(tmp_path):
    base = yaml.safe_load((ROOT / "framework" / "tests" / "fixtures" / "fake_registry.yaml")
                          .read_text(encoding="utf-8"))
    base[0]["retired"] = {"since": "soon", "reason": "x"}
    p = tmp_path / "r.yaml"
    p.write_text(yaml.safe_dump(base), encoding="utf-8")
    with pytest.raises(RegistryError, match="retired.since"):
        load_registry(p)


def test_the_runner_refuses_a_retired_player_before_playing(tmp_path, fake_arena_dir,
                                                           fake_registry_path):
    entries = yaml.safe_load(fake_registry_path.read_text(encoding="utf-8"))
    for e in entries:
        if e["player_id"] == "stub-pass":
            e["retired"] = {"since": "2026-11-16", "reason": "route excluded"}
    reg = tmp_path / "registry.yaml"
    reg.write_text(yaml.safe_dump(entries), encoding="utf-8")
    out = tmp_path / "runs.jsonl"
    with pytest.raises(RegistryError, match="stub-pass"):
        run_tournament(arena_dir=fake_arena_dir, task_set_version="v1", registry_path=reg,
                       player_ids=["stub-pass"], output_path=out, trials=1)
    assert not out.exists()


def test_quarantine_released_reads_the_documented_on_key():
    """`quarantine_released: {on: ...}` is the documented form; YAML 1.1 parses a bare
    `on` as True, which made every documented release fail validation."""
    from framework.registry import quarantine_problem
    entry = yaml.safe_load('quarantine_released: {on: "2026-11-16", by: "owner"}')
    assert quarantine_problem(entry) is None
