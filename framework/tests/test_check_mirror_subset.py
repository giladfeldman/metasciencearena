"""The pre-push mirror subset picks the published tests a change can reach (scripts/check_mirror_subset.py).

The three misses it exists for (2026-11-29/30) were all NEW published test files reading a
file the mirror leaves out, plus a module change whose sibling tests broke in the mirror.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_SUBJECT = Path(__file__).resolve().parents[2] / "scripts" / "check_mirror_subset.py"

# `scripts/` is not in the public manifest; see test_mirror_sync_tree.py.
pytestmark = pytest.mark.skipif(
    not _SUBJECT.is_file(),
    reason="scripts/check_mirror_subset.py is not part of the public package",
)

if _SUBJECT.is_file():
    sys.path.insert(0, str(_SUBJECT.parent))
    import check_mirror_subset as cms  # noqa: E402

PUBLISHED = {
    "framework/pdfforge/render.py",
    "framework/pdfforge/tests/test_alias_font_timestamp.py",
    "framework/pdfforge/tests/test_other.py",
    "framework/tests/test_player_identity.py",
    "framework/runner.py",
    "players/adapters/tests/test_pdf_text_input.py",
}


def test_a_changed_published_test_file_is_selected():
    assert cms.select_tests(["players/adapters/tests/test_pdf_text_input.py"], PUBLISHED) == [
        "players/adapters/tests/test_pdf_text_input.py"]


def test_a_changed_module_selects_the_tests_beside_it():
    assert cms.select_tests(["framework/pdfforge/render.py"], PUBLISHED) == [
        "framework/pdfforge/tests/test_alias_font_timestamp.py",
        "framework/pdfforge/tests/test_other.py"]


def test_unpublished_changes_select_nothing():
    # An unpublished arena's files and a private test never enter the mirror run.
    assert cms.select_tests(["arenas/stats-from-pdf-v1/prompts/v1-text.md",
                             "framework/tests/test_private_only.py"], PUBLISHED) == []


def test_a_non_python_published_change_selects_nothing_by_itself():
    assert cms.select_tests(["TODO.md"], PUBLISHED | {"TODO.md"}) == []


def test_a_changed_data_file_selects_the_published_tests_that_name_it(tmp_path):
    (tmp_path / "framework/tests").mkdir(parents=True)
    (tmp_path / "framework/tests/test_reads_registry.py").write_text('open("players/registry.yaml")')
    (tmp_path / "framework/tests/test_unrelated.py").write_text("pass")
    pub = {"players/registry.yaml", "framework/tests/test_reads_registry.py",
           "framework/tests/test_unrelated.py"}
    assert cms.select_tests(["players/registry.yaml"], pub, tmp_path) == [
        "framework/tests/test_reads_registry.py"]
    assert cms.select_tests(["players/registry.yaml"], pub) == []  # without repo: the old, partial rule


def test_a_module_imported_from_another_tests_folder_is_selected(tmp_path):
    (tmp_path / "players/adapters/tests").mkdir(parents=True)
    (tmp_path / "players/adapters/tests/test_x.py").write_text("from framework.pdfforge import render")
    pub = {"framework/pdfforge/render.py", "players/adapters/tests/test_x.py"}
    assert cms.select_tests(["framework/pdfforge/render.py"], pub, tmp_path) == [
        "players/adapters/tests/test_x.py"]


def test_a_deleted_or_renamed_away_file_selects_the_published_tests_that_still_name_it(tmp_path):
    (tmp_path / "framework/tests").mkdir(parents=True)
    (tmp_path / "framework/tests/test_old.py").write_text('read("framework/old_name.yaml")')
    pub = {"framework/tests/test_old.py"}  # framework/old_name.yaml no longer exists anywhere
    assert cms.select_tests(["framework/old_name.yaml"], pub, tmp_path) == ["framework/tests/test_old.py"]


def test_a_changed_unpublished_file_selects_the_published_tests_that_read_it(tmp_path):
    # The 2026-11-30 case: a published test reading an unpublished arena's prompt.
    (tmp_path / "arenas/private-v1/prompts").mkdir(parents=True)
    (tmp_path / "arenas/private-v1/prompts/v1.md").write_text("x")
    (tmp_path / "players/adapters/tests").mkdir(parents=True)
    (tmp_path / "players/adapters/tests/test_p.py").write_text('p = "arenas/private-v1/prompts/v1.md"')
    pub = {"players/adapters/tests/test_p.py"}
    assert cms.select_tests(["arenas/private-v1/prompts/v1.md"], pub, tmp_path) == [
        "players/adapters/tests/test_p.py"]
