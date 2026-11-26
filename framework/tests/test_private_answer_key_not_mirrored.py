"""An arena that keeps its answer key on the server must not be mirrored (2026-11-16).

image-duplication-v1 declares `answer_key_public: false` so a student sees feedback only after
answering. It also has a `.private_seed` and no real-paper gold marker, so the seed rule alone
classified it publishable: the public mirror would have shipped its generator and
`tools/real_sources.json`, which together are the answer key. The class: every route by which an
arena reaches the mirror (published_arena_ids, public_manifest) must honour the declaration.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from framework.publish import public_manifest, published_arena_ids, withheld_arena_ids
import pytest

from framework.publish import IN_PUBLIC_MIRROR

ROOT = Path(__file__).resolve().parents[2]


def _private_key_arenas() -> list[str]:
    out = []
    for m in sorted((ROOT / "arenas").glob("*/arena.yaml")):
        if (yaml.safe_load(m.read_text(encoding="utf-8")) or {}).get("answer_key_public") is False:
            out.append(m.parent.name)
    return out


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (ROOT / "arenas" / "image-duplication-v1").is_dir(),
                    reason="image-duplication-v1 (a private-key arena) is not in the public mirror -- NOT verified here")
def test_image_duplication_declares_a_private_key():
    assert "image-duplication-v1" in _private_key_arenas()


def test_private_key_arenas_are_withheld():
    withheld = withheld_arena_ids(ROOT / "arenas")
    assert set(_private_key_arenas()) <= set(withheld)


def test_private_key_arenas_are_not_listed_as_published():
    assert not set(_private_key_arenas()) & set(published_arena_ids(ROOT / "arenas"))


def test_no_file_of_a_private_key_arena_is_mirrored():
    mirrored = [p.as_posix() for p in public_manifest(ROOT)]
    leaked = [p for p in mirrored for a in _private_key_arenas() if p.startswith(f"arenas/{a}/")]
    assert not leaked, leaked


def test_a_planted_private_key_arena_is_withheld(tmp_path):
    arena = tmp_path / "planted-key-v1"
    (arena / "task_sets" / "v1").mkdir(parents=True)
    (arena / "task_sets" / "v1" / ".private_seed").write_text("1", encoding="utf-8")
    (arena / "arena.yaml").write_text("arena_id: planted-key-v1\nanswer_key_public: false\n", encoding="utf-8")
    assert "planted-key-v1" in withheld_arena_ids(tmp_path)
