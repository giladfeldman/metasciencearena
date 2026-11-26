"""Every real arena.yaml must load under the manifest schema (debt-100, 2026-11-17).

`discover_arenas` only logs a warning for a broken manifest, so an arena whose arena.yaml stops
validating silently drops out of the runner, pass bars and export, while the leaderboard build (which
parses YAML itself) still publishes it. That happened when `known_defects` gained `formula_ids` and
`evidence` in the JS build but not in the Python schema: the full suite stayed green. This test loads
each manifest strictly, so a schema/manifest disagreement fails here.
"""
from pathlib import Path

import pytest

from framework.discovery import load_arena

ARENAS = Path(__file__).resolve().parents[2] / "arenas"
MANIFESTS = sorted(ARENAS.glob("*/arena.yaml"))


def test_there_are_arenas_to_check():
    assert len(MANIFESTS) >= 10, f"found only {len(MANIFESTS)} arena.yaml files under {ARENAS}"


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda p: p.parent.name)
def test_every_arena_manifest_loads_strictly(manifest: Path):
    load_arena(manifest.parent)
