"""Each task set is bound to its prompt version (d-3b0683, d-810dab; 2026-11-12).

MECHANISM: a registry player names ONE prompt file, but an arena's task sets are keyed
against different prompt versions. A run of a new task set therefore sent the old prompt
and graded the answers against a key that prompt contradicts (stats v7 keys a missing df
"unverifiable"; the v1-era prompt said to flag it). All 142 registry players of the five
arenas below pointed at the v1-era prompt.

Members tested: the bound prompt is used for the new set; the current set keeps its prompt;
a player whose prompt is not one of the arena's bound prompts is refused (it would play an
unknown wording against the key); a bound prompt file must exist; the runner applies the
binding before any adapter is built.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import yaml

from framework import prompt_binding as pbind
from framework.publish import IN_PUBLIC_MIRROR

ROOT = Path(__file__).resolve().parents[2]

#: arena -> (new task set, its prompt, current task set, its prompt), as bound 2026-11-12.
BOUND = {
    "stats-extraction-v1": ("v7", "players/prompts/stats_extraction_v2.txt", "v6", "players/prompts/stats_extraction.txt"),
    "reference-integrity-v1": ("v2", "players/prompts/reference_integrity_v3.txt", "v1", "players/prompts/reference_integrity.txt"),
    "replication-target-lookup-v1": ("v2", "players/prompts/replication_lookup_model_v2.txt", "v1", "players/prompts/replication_lookup_model.txt"),
    "reporting-completeness-v1": ("v2", "players/prompts/reporting_completeness_v3.txt", "v1", "players/prompts/reporting_completeness.txt"),
    "code-translation-r-v1": ("v2", "players/prompts/code_translation_r_v2.txt", "v1", "players/prompts/code_translation_r.txt"),
}


def _manifest(arena):
    return yaml.safe_load((ROOT / "arenas" / arena / "arena.yaml").read_text(encoding="utf-8"))


def _registry():
    return yaml.safe_load((ROOT / "players" / "registry.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("arena", [
    pytest.param(a, marks=pytest.mark.skipif(
        IN_PUBLIC_MIRROR and not (ROOT / "arenas" / a).is_dir(),
        reason=f"{a} is not in the public mirror -- NOT verified here"))
    for a in sorted(BOUND)])
def test_every_player_of_the_arena_gets_the_prompt_of_the_task_set_it_plays(arena):
    new, new_prompt, cur, cur_prompt = BOUND[arena]
    m = _manifest(arena)
    assert pbind.bound_prompt(m, new) == new_prompt
    assert pbind.bound_prompt(m, cur) == cur_prompt
    players = [p for p in _registry() if p.get("prompt_template_path") == cur_prompt]
    assert players, f"control: no registry player of {arena} uses {cur_prompt}"
    for p in players:
        assert pbind.bind(p, m, new, arena)["prompt_template_path"] == new_prompt, p["player_id"]
        assert pbind.bind(p, m, cur, arena)["prompt_template_path"] == cur_prompt, p["player_id"]
        assert p["prompt_template_path"] == cur_prompt, "bind must not mutate the registry entry"


def test_a_player_with_a_foreign_prompt_is_refused():
    m = _manifest("stats-extraction-v1")
    stray = {"player_id": "x", "prompt_template_path": "players/prompts/reporting_completeness.txt"}
    with pytest.raises(pbind.PromptMismatch, match="stats_extraction_v2"):
        pbind.bind(stray, m, "v7", "stats-extraction-v1")


def test_a_player_without_a_prompt_is_untouched():
    tool = {"player_id": "statcheck", "adapter_class": "x"}
    assert pbind.bind(tool, _manifest("stats-extraction-v1"), "v7", "stats-extraction-v1") is tool


def test_an_arena_that_binds_nothing_leaves_players_alone():
    p = {"player_id": "x", "prompt_template_path": "players/prompts/whatever.txt"}
    assert pbind.bind(p, {"task_set_versions": [{"version": "v1"}]}, "v1", "a") is p


def test_every_bound_prompt_exists():
    for arena_yaml in (ROOT / "arenas").glob("*/arena.yaml"):
        m = yaml.safe_load(arena_yaml.read_text(encoding="utf-8"))
        for v in m.get("task_set_versions") or []:
            if isinstance(v, dict) and v.get("prompt"):
                assert (ROOT / v["prompt"]).is_file(), f"{arena_yaml.parent.name} {v['version']}: {v['prompt']}"


def test_the_runner_binds_before_building_adapters():
    from framework import runner
    src = inspect.getsource(runner.run_tournament)
    assert "prompt_binding.bind(" in src
    assert src.index("prompt_binding.bind(") < src.index("build_adapter(entry)")


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not all((ROOT / "arenas" / a).is_dir() for a in BOUND),
                    reason="a bound arena is not in the public mirror -- NOT verified here")
def test_the_kaggle_export_uses_the_prompt_bound_to_the_task_set():
    """Same mechanism, another surface: the export took the prompt of the players that have
    run files (the old prompt), whatever task set it exported."""
    from framework.export_kaggle import ExportRefused, resolve_site_prompt
    for arena, (new, new_prompt, cur, cur_prompt) in BOUND.items():
        assert resolve_site_prompt(arena, new).as_posix().endswith(new_prompt), arena
        assert resolve_site_prompt(arena, cur).as_posix().endswith(cur_prompt), arena
    with pytest.raises(ExportRefused, match="bound"):
        resolve_site_prompt("stats-extraction-v1", "v7", explicit=ROOT / "players/prompts/stats_extraction.txt")


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (ROOT / "scripts").is_dir(),
                    reason="scripts/ is not in the public mirror -- NOT verified here")
@pytest.mark.parametrize("script", ["antigravity_pilot.py", "free_tier_pilot.py", "gen_local_player_entries.py"])
def test_player_generating_scripts_name_a_prompt_the_runner_can_bind(script):
    """Same class, the scripts that mint registry entries: each names one prompt per arena.
    The runner rebinds a bound prompt to the task set's prompt and refuses any other, so a
    script prompt outside the bound set would make every pilot of that arena refuse."""
    import re
    text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
    seen = 0
    for arena in BOUND:
        m = re.search(rf'"{re.escape(arena)}":\s*(?:\("\w+",\s*)?"([\w.]+\.txt)"', text)
        assert m, f"{script}: no prompt for {arena}"
        bound = {pbind.bound_prompt(_manifest(arena), v["version"]) for v in _manifest(arena)["task_set_versions"]}
        assert f"players/prompts/{m.group(1)}" in bound, (script, arena, m.group(1))
        seen += 1
    assert seen == len(BOUND)
