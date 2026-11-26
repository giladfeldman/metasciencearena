"""Bind each task set to the prompt version its key was checked against (d-3b0683, d-810dab).

A registry player names one prompt file (`prompt_template_path`). An arena whose task sets
are keyed against different prompt versions declares the prompt on each task-set entry in
arena.yaml (`task_set_versions[].prompt`). Before any adapter is built the runner calls
`bind`: a player using one of the arena's bound prompts plays the prompt bound to the task
set it is playing; a player using any other prompt is refused, because its answers would be
graded against a key no one checked that wording against. Players without a prompt (tools)
and arenas that bind nothing are untouched.
"""
from __future__ import annotations


class PromptMismatch(ValueError):
    """A prompt-driven player would play a task set under a prompt it is not bound to."""


def _versions(manifest: dict) -> list[dict]:
    return [v for v in (manifest.get("task_set_versions") or []) if isinstance(v, dict)]


def bound_prompt(manifest: dict, task_set: str) -> str | None:
    return next((v.get("prompt") for v in _versions(manifest) if v.get("version") == task_set), None)


def bind(entry: dict, manifest: dict, task_set: str, arena_id: str) -> dict:
    """The registry entry to play `task_set` with (a copy when the prompt changes)."""
    want = bound_prompt(manifest, task_set)
    have = entry.get("prompt_template_path")
    if not want or not have or have == want:
        return entry
    if have in {v.get("prompt") for v in _versions(manifest)}:
        return {**entry, "prompt_template_path": want}
    raise PromptMismatch(
        f"{entry.get('player_id')} would play {arena_id} task set {task_set} with {have}, but that "
        f"task set is bound to {want} (arena.yaml task_set_versions). Use the bound prompt or bind "
        "this one to the task set after checking the key against it.")
