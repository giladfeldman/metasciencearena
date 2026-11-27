"""The mirror sync must delete what we withdrew and NOTHING else.

WHY THIS TEST EXISTS
--------------------
This is the step that writes the public repository. It is irreversible in the
sense that matters — a wrong deletion is published and then has to be noticed.

Two real defects motivated it, both found on 2026-08-19:

1. The step it replaces used `rsync -a --delete`, and **rsync does not exist on
   this machine**. The sync therefore failed at the copy step on every run,
   AFTER the leak gate had passed and printed its success — which is why the
   public mirror sat at 56% drift (227 of 497 files missing) while the repo
   believed it had a working local sync path.
2. The replacement's first version deleted the public repo's `.gitignore`,
   because no manifest entry produces it. Without that file the public repo
   starts tracking `__pycache__/` and `.venv/`. Caught by reading a dry run's
   output, not by any automated check — hence this test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SUBJECT = REPO_ROOT / "scripts" / "mirror_sync_tree.py"

# `scripts/` is NOT part of the public manifest but `framework/tests/` is, so in
# the mirrored (public-package) run this file exists and its subject does not.
# Skipping is right here — the sync tool is an operator script for the machine
# that owns the corpora, and a public consumer neither has it nor needs it.
# Collected-but-unrunnable would abort the whole public suite, which is exactly
# the "a smaller green run" failure this repo has shipped before.
pytestmark = pytest.mark.skipif(
    not _SUBJECT.is_file(),
    reason="scripts/mirror_sync_tree.py is not part of the public package",
)

if _SUBJECT.is_file():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from mirror_sync_tree import sync  # noqa: E402


def _write(root: Path, rel: str, text: str = "x") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def test_withdrawn_files_are_deleted(tmp_path):
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "framework/keep.py", "new")
    _write(dest, "framework/keep.py", "old")
    _write(dest, "framework/tests/test_audit.py", "withdrawn")

    sync(stage, dest)

    assert (dest / "framework/keep.py").read_text(encoding="utf-8") == "new"
    assert not (dest / "framework/tests/test_audit.py").exists(), (
        "a file removed from the manifest must disappear from the public repo, "
        "or a withdrawn file is published forever"
    )


def test_the_public_repos_own_gitignore_survives(tmp_path):
    """No manifest entry produces it, and deleting it makes the repo track junk."""
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "LICENSE", "MIT")
    _write(dest, ".gitignore", "__pycache__/\n.venv/\n")

    sync(stage, dest)

    assert (dest / ".gitignore").exists(), ".gitignore was deleted from the public repo"
    assert (dest / ".gitignore").read_text(encoding="utf-8") == "__pycache__/\n.venv/\n"


def test_git_is_never_touched_and_github_is_copy_only(tmp_path):
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, ".github/workflows/ci.yml", "ours")
    # a REAL checkout since d-9c761c: an unreadable `.git` now refuses the sync
    _git_repo(dest, {".github/FUNDING.yml": "theirs"})
    head = (dest / ".git/HEAD").read_bytes()

    sync(stage, dest)

    assert (dest / ".git/HEAD").read_bytes() == head, ".git must never be touched"
    assert (dest / ".github/FUNDING.yml").exists(), (
        ".github is copy-only — the public repo may keep things there we do not own"
    )
    assert (dest / ".github/workflows/ci.yml").read_text(encoding="utf-8") == "ours"


def test_unchanged_files_are_not_rewritten(tmp_path):
    """Only real changes should move mtimes, so git's dirty check stays meaningful."""
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "same")
    _write(dest, "a.py", "same")
    _write(stage, "b.py", "new")

    written, deleted, unchanged = sync(stage, dest)
    assert (written, deleted, unchanged) == (1, 0, 1)


def test_directories_left_empty_are_pruned(tmp_path):
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "keep.py", "x")
    _write(dest, "keep.py", "x")
    _write(dest, "gone/deep/old.py", "x")

    sync(stage, dest)

    assert not (dest / "gone").exists(), "an emptied directory should not linger"


# --- d-9c761c (2026-11-27): in a git checkout, delete only what git TRACKS ---------------------
# A dry run deleted another session's gitignored plan ledger (communications/plans/*) from the
# public checkout: every file the stage lacked was "withdrawn", tracked or not. A withdrawn file is
# by definition one we once PUBLISHED, so only tracked files qualify; ignored local files are not
# ours, and an untracked, un-ignored stray is exactly what a later `git add -A` would publish.

import subprocess  # noqa: E402


def _git_repo(dest: Path, tracked: dict[str, str], gitignore: str = "") -> None:
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    if gitignore:
        _write(dest, ".gitignore", gitignore)
    for rel, text in tracked.items():
        _write(dest, rel, text)
    subprocess.run(["git", "-C", str(dest), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(dest), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-q", "--no-verify", "-m", "init"], check=True)


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_gitignored_local_files_in_a_git_checkout_survive(tmp_path):
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "framework/keep.py", "new")
    _git_repo(dest, {"framework/keep.py": "old", "framework/tests/test_audit.py": "withdrawn"},
              gitignore="TODO.md\ncommunications/\n")
    _write(dest, "TODO.md", "another session's debt store")
    _write(dest, "communications/plans/ledger.json", "{}")

    sync(stage, dest)

    assert not (dest / "framework/tests/test_audit.py").exists(), "a withdrawn TRACKED file must go"
    assert (dest / "TODO.md").exists(), "a gitignored local file was deleted"
    assert (dest / "communications/plans/ledger.json").exists(), "a gitignored local file was deleted"


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_an_untracked_unignored_stray_refuses_the_sync(tmp_path):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _git_repo(dest, {"a.py": "x"})
    _write(dest, "notes.md", "local, not ignored")

    with pytest.raises(StrayFiles) as e:
        sync(stage, dest)
    assert "notes.md" in str(e.value)
    assert (dest / "notes.md").exists(), "a refused sync must not delete anything"


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_an_unreadable_git_dir_refuses_instead_of_deleting(tmp_path):
    import subprocess as sp
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _write(dest, ".git/HEAD", "not a repository")
    _write(dest, "local.md", "must survive")

    with pytest.raises(sp.CalledProcessError):
        sync(stage, dest)
    assert (dest / "local.md").exists()


# Review of d-9c761c (2026-11-27, consult seat Sonnet + probes): the same class, "the sync deletes
# or publishes destination files it does not own", had more members than the first fix covered.


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_an_untracked_stray_under_github_also_refuses(tmp_path):
    # .github is copy-only for DELETION, but `git add -A` publishes an untracked file there all
    # the same, so it is a stray like any other.
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _git_repo(dest, {"a.py": "x"})
    _write(dest, ".github/draft.yml", "local draft")
    with pytest.raises(StrayFiles) as e:
        sync(stage, dest)
    assert ".github/draft.yml" in str(e.value)


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_uncommitted_edits_to_tracked_files_refuse(tmp_path):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _git_repo(dest, {"a.py": "x", "b.txt": "committed"})
    _write(dest, "b.txt", "an edit nobody committed")
    with pytest.raises(StrayFiles) as e:
        sync(stage, dest)
    assert "b.txt" in str(e.value)
    assert (dest / "b.txt").read_text(encoding="utf-8") == "an edit nobody committed"


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_a_staged_file_the_destination_ignores_refuses(tmp_path):
    # Written, but `git add -A` would skip it: the sync would report success for a file that
    # never reaches the public repo.
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _write(stage, "build/out.json", "{}")
    _git_repo(dest, {"a.py": "x"}, gitignore="build/\n")
    with pytest.raises(StrayFiles) as e:
        sync(stage, dest)
    assert "build/out.json" in str(e.value)
    assert not (dest / "build/out.json").exists(), "a refused sync must write nothing"


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_a_case_only_stray_is_not_mistaken_for_the_staged_file(tmp_path):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "Readme.md", "ours")
    _git_repo(dest, {"a.py": "x"})
    _write(dest, "README.md", "a local file")
    with pytest.raises(StrayFiles):
        sync(stage, dest)
    assert (dest / "README.md").read_text(encoding="utf-8") == "a local file"


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_a_stage_carrying_a_git_dir_refuses(tmp_path):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _write(stage, ".git/HEAD", "ref: refs/heads/main")
    _git_repo(dest, {"a.py": "x"})
    before = (dest / ".git/HEAD").read_bytes()
    with pytest.raises(StrayFiles):
        sync(stage, dest)
    assert (dest / ".git/HEAD").read_bytes() == before


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_main_reports_an_unreadable_git_dir_as_refused_not_a_traceback(tmp_path, capsys):
    import mirror_sync_tree
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _write(dest, ".git/HEAD", "not a repository")
    _write(dest, "local.md", "must survive")
    sys.argv = ["mirror_sync_tree.py", str(stage), str(dest)]
    assert mirror_sync_tree.main() == 3
    assert "REFUSED" in capsys.readouterr().err
    assert (dest / "local.md").exists()


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_main_refuses_a_non_git_destination_unless_told(tmp_path):
    import mirror_sync_tree
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _write(dest, "local.md", "would be deleted as withdrawn")
    sys.argv = ["mirror_sync_tree.py", str(stage), str(dest)]
    assert mirror_sync_tree.main() == 3
    assert (dest / "local.md").exists()
    sys.argv = ["mirror_sync_tree.py", str(stage), str(dest), "--allow-non-git"]
    assert mirror_sync_tree.main() == 0
    assert not (dest / "local.md").exists()


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_a_symlink_in_the_stage_refuses(tmp_path):
    import os
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    outside = _write(tmp_path, "outside/secret.txt", "not in the manifest")
    _write(stage, "a.py", "x")
    try:
        os.symlink(outside, stage / "link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot create symlinks")
    _git_repo(dest, {"a.py": "x"})
    with pytest.raises(StrayFiles):
        sync(stage, dest)
    assert not (dest / "link.txt").exists()


# Second review round (2026-11-27, consult seat Sonnet, each REPRODUCED by probe): the first fix's
# refusals were too blunt (a dry run then --push refused its own output) and missed members.
# The rule now: every path the sync writes or deletes must currently hold either what was last
# PUBLISHED (the HEAD blob) or exactly what the sync is about to write. Anything else is local.


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_a_dry_run_then_push_rerun_is_not_refused(tmp_path):
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "new")
    _write(stage, "added.py", "added")
    _git_repo(dest, {"a.py": "old", "gone.py": "withdrawn"})
    assert sync(stage, dest) == (2, 1, 0)       # the dry run leaves dest dirty
    assert sync(stage, dest) == (0, 0, 2)       # the --push re-run must accept its own output


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_an_untracked_local_file_at_a_staged_path_is_not_overwritten(tmp_path):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "local.md", "staged")
    _git_repo(dest, {"a.py": "x"})
    _write(dest, "local.md", "MY NOTES")
    with pytest.raises(StrayFiles):
        sync(stage, dest)
    assert (dest / "local.md").read_text(encoding="utf-8") == "MY NOTES"


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_an_assume_unchanged_edit_is_still_refused(tmp_path):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.txt", "staged")
    _git_repo(dest, {"a.txt": "committed"})
    subprocess.run(["git", "-C", str(dest), "update-index", "--assume-unchanged", "a.txt"], check=True)
    _write(dest, "a.txt", "hidden local edit")
    with pytest.raises(StrayFiles):
        sync(stage, dest)
    assert (dest / "a.txt").read_text(encoding="utf-8") == "hidden local edit"


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
@pytest.mark.parametrize("stage_files,dest_files", [
    ({"a": "file"}, {"a/x": "dir child"}),       # staged file where dest has a directory
    ({"a/b": "nested"}, {"a": "a file"}),        # staged path under what dest has as a file
])
def test_a_file_directory_collision_refuses_before_writing(tmp_path, stage_files, dest_files):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    for rel, text in stage_files.items():
        _write(stage, rel, text)
    _write(stage, "0first.py", "sorted first")
    _git_repo(dest, dest_files)
    with pytest.raises(StrayFiles):
        sync(stage, dest)
    assert not (dest / "0first.py").exists(), "nothing may be written before the refusal"


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
@pytest.mark.parametrize("rel", ["a/.git", "a/.gitignore"])
def test_a_nested_git_entry_in_the_stage_refuses(tmp_path, rel):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a/f.py", "x")
    _write(stage, rel, "k.py\n")
    _git_repo(dest, {"z.py": "x"})
    with pytest.raises(StrayFiles):
        sync(stage, dest)


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_pruning_keeps_empty_directories_the_sync_did_not_empty(tmp_path):
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _git_repo(dest, {"a.py": "x", "old/gone.py": "withdrawn"})
    (dest / "communications" / "plans").mkdir(parents=True)
    sync(stage, dest)
    assert not (dest / "old").exists(), "a directory the deletion emptied is pruned"
    assert (dest / "communications" / "plans").is_dir(), "an unrelated empty dir was pruned"


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_an_empty_stage_refuses(tmp_path):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    stage.mkdir()
    _git_repo(dest, {"a.py": "x"})
    with pytest.raises(StrayFiles):
        sync(stage, dest)
    assert (dest / "a.py").exists()


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_a_dest_whose_git_dir_belongs_to_a_parent_repo_refuses(tmp_path):
    from mirror_sync_tree import StrayFiles
    stage, outer = tmp_path / "stage", tmp_path / "outer"
    _write(stage, "a.py", "x")
    _git_repo(outer, {"keep.txt": "outer"})
    dest = outer / "dest"
    (dest / ".git").mkdir(parents=True)          # an empty .git dir: git resolves to `outer`
    _write(dest, "local.md", "must survive")
    with pytest.raises((StrayFiles, subprocess.CalledProcessError)):
        sync(stage, dest)
    assert (dest / "local.md").exists()


# Third review round (2026-11-27, consult seat Sonnet, REPRODUCED by probe5): the ignore check read
# the destination's OLD .gitignore while the same sync replaces it, and the .git guard compared
# exact case on a case-insensitive filesystem.


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_the_ignore_check_uses_the_gitignore_this_sync_publishes(tmp_path):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, ".gitignore", "new/\n")
    _write(stage, "new/a.txt", "would never be published")
    _git_repo(dest, {"z.py": "x"}, gitignore="x\n")
    with pytest.raises(StrayFiles) as e:
        sync(stage, dest)
    assert "new/a.txt" in str(e.value)


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_a_gitignore_change_that_unignores_a_staged_path_is_not_refused(tmp_path):
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, ".gitignore", "x\n")
    _write(stage, "new/a.txt", "now published")
    _git_repo(dest, {"z.py": "x"}, gitignore="new/\n")
    sync(stage, dest)
    assert (dest / "new/a.txt").exists()


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
def test_local_info_exclude_rules_still_count_for_the_ignore_check(tmp_path):
    # The real mirror keeps TODO.md and communications/ out through .git/info/exclude, which
    # `git add -A` honours, so a staged path matching it would also never be published.
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a.py", "x")
    _write(stage, "communications/note.md", "staged")
    _git_repo(dest, {"a.py": "x"})
    _write(dest, ".git/info/exclude", "communications/\n")
    with pytest.raises(StrayFiles):
        sync(stage, dest)


@pytest.mark.skipif(not _SUBJECT.is_file(), reason="operator script")
@pytest.mark.parametrize("rel", [".GIT/hooks/pre-commit", "a/.Git", "a/.GitIgnore"])
def test_the_git_guards_ignore_case(tmp_path, rel):
    from mirror_sync_tree import StrayFiles
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "a/f.py", "x")
    _write(stage, rel, "#!/bin/sh\n")
    _git_repo(dest, {"z.py": "x"})
    with pytest.raises(StrayFiles):
        sync(stage, dest)
    assert not (dest / ".git" / "hooks" / "pre-commit").exists()
