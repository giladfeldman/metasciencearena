"""The mirror sync may delete only what the destination's git TRACKS (d-9c761c).

WHY THIS TEST EXISTS
--------------------
On 2026-11-27 `scripts/mirror_sync_tree.py` deleted another session's plan
ledger from the public checkout. The file was listed in the checkout's
`.git/info/exclude`: a local, gitignored file that was never going to be
published. The sync computed "stale" as *every file on disk the stage lacks*,
so anything local to that checkout was fair game.

The mechanism, stated generally: **a deletion rule scoped by what is on disk,
not by what the repository owns, removes files that belong to someone else.**
Every member of that class has a test here:

* a tracked file the manifest withdrew is deleted (the behaviour we keep);
* a file ignored by ``.gitignore`` is kept;
* a file ignored by ``.git/info/exclude`` is kept (the 2026-11-27 incident);
* an ignored directory is never pruned, even when empty;
* an untracked file that is NOT ignored is a stray: the publish step runs
  ``git add -A``, which would publish it, so the sync refuses, lists every
  stray, and writes nothing;
* an untracked file the stage itself supplies is not a stray;
* nested directories and names with spaces or non-ASCII letters, because
  git quotes such paths unless asked for ``-z`` output;
* a tracked file already missing from disk does not crash the sync;
* a destination that is not a git checkout is refused outright (by `main`,
  unless `--allow-non-git`), because without git there is no way to tell ours
  from theirs.

Ported 2026-11-27 onto main's implementation (one refusal type, `StrayFiles`);
the members main's version still let through are fixed there (d-a303c2).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SUBJECT = REPO_ROOT / "scripts" / "mirror_sync_tree.py"

pytestmark = pytest.mark.skipif(
    not _SUBJECT.is_file(),
    reason="scripts/mirror_sync_tree.py is not part of the public package",
)

if _SUBJECT.is_file():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import mirror_sync_tree as mst  # noqa: E402


def _write(root: Path, rel: str, text: str = "x") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _git(dest: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(dest), *args], check=True,
                   capture_output=True)


def _git_out(dest: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(dest), *args], check=True,
                          capture_output=True, text=True).stdout


def _commit(dest: Path) -> None:
    """Commit the index in a throwaway fixture repo, with no hooks.

    The fixture repo's hooks path points at an empty directory so the
    machine's global pre-commit (which runs the whole contamination suite)
    does not fire on a test fixture.
    """
    nohooks = dest.parent / "nohooks"
    nohooks.mkdir(exist_ok=True)
    _git(dest, "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", f"core.hooksPath={nohooks}", "-c", "commit.gpgsign=false",
         "commit", "-q", "-m", "base")


def _commit_all(dest: Path) -> None:
    _git(dest, "add", "-A")
    if _git_out(dest, "status", "--porcelain"):
        _commit(dest)


def _repo(tmp_path: Path, *, tracked=(), ignored_rules="", exclude_rules="",
          untracked=()) -> tuple[Path, Path]:
    """A stage and a destination git checkout; tracked = added to the index."""
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    stage.mkdir()
    dest.mkdir()
    _git(dest, "init", "-q")
    if ignored_rules:
        _write(dest, ".gitignore", ignored_rules)
        _git(dest, "add", ".gitignore")
    if exclude_rules:
        _write(dest, ".git/info/exclude", exclude_rules)
    for rel in tracked:
        _write(dest, rel, "tracked")
        _git(dest, "add", "--", rel)
    if _git_out(dest, "ls-files"):
        _commit(dest)
    for rel in untracked:
        _write(dest, rel, "untracked")
    return stage, dest


def test_tracked_file_withdrawn_upstream_is_deleted(tmp_path):
    stage, dest = _repo(tmp_path, tracked=["framework/keep.py", "framework/gone.py"])
    _write(stage, "framework/keep.py", "new")

    mst.sync(stage, dest)

    assert (dest / "framework/keep.py").read_text(encoding="utf-8") == "new"
    assert not (dest / "framework/gone.py").exists()


def test_gitignored_file_is_kept(tmp_path):
    stage, dest = _repo(tmp_path, ignored_rules="local_paths.yaml\n")
    _write(dest, "local_paths.yaml", "mine")
    _write(stage, "README.md")

    mst.sync(stage, dest)

    assert (dest / "local_paths.yaml").read_text(encoding="utf-8") == "mine"


def test_info_exclude_file_is_kept(tmp_path):
    """The 2026-11-27 incident: a plan ledger listed in .git/info/exclude."""
    stage, dest = _repo(tmp_path, exclude_rules="TODO.md\ncommunications/\n")
    _write(dest, "TODO.md", "another session's plan ledger")
    _write(dest, "communications/ask.md", "local")
    _write(stage, "README.md")

    mst.sync(stage, dest)

    assert (dest / "TODO.md").exists(), "an excluded local file was deleted"
    assert (dest / "communications/ask.md").exists()


def test_ignored_directory_is_never_pruned(tmp_path):
    stage, dest = _repo(tmp_path, tracked=["cache/old.py"], ignored_rules="scratch/\n")
    (dest / "scratch" / "empty").mkdir(parents=True)
    _write(stage, "README.md")

    mst.sync(stage, dest)

    assert (dest / "scratch" / "empty").is_dir(), "an ignored directory was pruned"
    assert not (dest / "cache").exists(), "a directory emptied by our own deletion should go"


def test_untracked_not_ignored_stray_refuses_and_writes_nothing(tmp_path, capsys):
    stage, dest = _repo(tmp_path, tracked=["a.py", "withdrawn.py"],
                        untracked=["stray.txt", "notes/also.md"])
    _write(stage, "a.py", "changed")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)

    assert all(x in str(exc.value) for x in ["notes/also.md", "stray.txt"])
    out = capsys.readouterr().out + str(exc.value)
    assert "stray.txt" in out and "notes/also.md" in out, "every stray must be listed"
    # Refusal happens before any write or delete.
    assert (dest / "a.py").read_text(encoding="utf-8") == "tracked"
    assert (dest / "withdrawn.py").exists()
    assert (dest / "stray.txt").exists()


def test_untracked_file_the_stage_supplies_is_not_a_stray(tmp_path):
    """Same content as the stage: a previous dry run's own output."""
    stage, dest = _repo(tmp_path, untracked=["new.py"])
    _write(stage, "new.py", "untracked")

    mst.sync(stage, dest)

    assert (dest / "new.py").read_text(encoding="utf-8") == "untracked"


def test_untracked_file_with_other_content_at_a_staged_path_is_refused(tmp_path):
    stage, dest = _repo(tmp_path, untracked=["notes.md"])
    _write(stage, "notes.md", "published")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)
    assert "notes.md" in str(exc.value)
    assert (dest / "notes.md").read_text(encoding="utf-8") == "untracked"


def test_nested_directories(tmp_path):
    stage, dest = _repo(
        tmp_path,
        tracked=["a/b/c/withdrawn.py", "a/b/keep.py"],
        exclude_rules="a/b/local/\n",
    )
    _write(dest, "a/b/local/deep/plan.md", "local")
    _write(stage, "a/b/keep.py", "tracked")

    mst.sync(stage, dest)

    assert not (dest / "a/b/c").exists()
    assert (dest / "a/b/keep.py").exists()
    assert (dest / "a/b/local/deep/plan.md").exists()


def test_names_with_spaces_and_non_ascii(tmp_path):
    stage, dest = _repo(
        tmp_path,
        tracked=["my dir/old file.py", "café/résumé.md", "keep me.py"],
        exclude_rules="notes dir/\n",
    )
    _write(dest, "notes dir/my plan.md", "local")
    _write(stage, "keep me.py", "tracked")

    mst.sync(stage, dest)

    assert not (dest / "my dir/old file.py").exists()
    assert not (dest / "café/résumé.md").exists()
    assert (dest / "keep me.py").exists()
    assert (dest / "notes dir/my plan.md").exists()


def test_stray_with_space_is_listed_by_its_real_name(tmp_path):
    stage, dest = _repo(tmp_path, untracked=["new notes/a b.md"])
    _write(stage, "README.md")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)

    assert "new notes/a b.md" in str(exc.value)


def test_tracked_file_already_missing_from_disk(tmp_path):
    stage, dest = _repo(tmp_path, tracked=["gone.py"])
    (dest / "gone.py").unlink()
    _write(stage, "README.md")

    mst.sync(stage, dest)  # must not raise


def test_destination_that_is_not_a_git_checkout_is_refused(tmp_path):
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    _write(stage, "README.md")
    _write(dest, "anything.txt")

    r = subprocess.run([sys.executable, str(_SUBJECT), str(stage), str(dest)],
                       capture_output=True, text=True)
    assert r.returncode == 3, r.stderr
    assert (dest / "anything.txt").exists()


@pytest.mark.parametrize("tracked, staged", [
    ("Foo.py", "foo.py"),            # file name
    ("Docs/a.md", "docs/a.md"),      # directory name
])
def test_case_only_rename(tmp_path, tracked, staged):
    """Case-insensitive checkout: the tracked `Foo.py` IS the staged `foo.py`,
    so copying would publish new content under the OLD spelling and deleting
    would remove what was just written. Refuse before writing; `git mv` first.
    Case-sensitive checkout: two files; the withdrawn one is deleted."""
    stage, dest = _repo(tmp_path, tracked=[tracked])
    _write(stage, staged, "published")

    if _git_out(dest, "config", "--get", "core.ignorecase").strip() == "true":
        with pytest.raises(mst.StrayFiles):
            mst.sync(stage, dest)
        assert (dest / tracked).read_text(encoding="utf-8") == "tracked"
    else:
        mst.sync(stage, dest)
        assert (dest / staged).read_text(encoding="utf-8") == "published"
        assert not (dest / tracked).exists()


def test_git_alias_names_are_recognised():
    """Names Windows resolves to `.git`: any case, the 8.3 short name `GIT~1`,
    trailing dots/spaces, an NTFS stream suffix. (Not all can be created as
    real stage files on every disk, so the predicate is tested directly.)"""
    for part in [".git", ".GIT", "GIT~1", "git~2", ".git.", ".git ", ".git::$INDEX_ALLOCATION"]:
        assert mst._is_git_name(part), part
    for part in [".github", "git", ".gitignore", "digit~1", ".git-blame-ignore-revs"]:
        assert not mst._is_git_name(part), part


@pytest.mark.parametrize("name", [".GIT/config", "sub/.Git/HEAD", ".git/config", "GIT~1/config"])
def test_git_internals_in_the_stage_are_refused_in_any_case(tmp_path, name):
    """`.GIT/config` and `GIT~1/config` resolve to `.git/config` on Windows."""
    stage, dest = _repo(tmp_path)
    _write(stage, "README.md")
    _write(stage, name, "[core]\n")
    before = (dest / ".git/config").read_text(encoding="utf-8")

    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)

    assert (dest / ".git/config").read_text(encoding="utf-8") == before
    assert not (dest / "sub").exists()


def test_protected_names_match_in_any_case(tmp_path):
    """A tracked `.GitHub/...` or `.GitIgnore` is the protected tree/file on a
    case-insensitive disk and must not be deleted because the stage lacks it."""
    stage, dest = _repo(tmp_path, tracked=[".GitHub/FUNDING.yml", ".GitIgnore"])
    _write(stage, "README.md")

    mst.sync(stage, dest)

    assert (dest / ".GitHub/FUNDING.yml").exists()
    assert (dest / ".GitIgnore").exists()


# --- members found by the 2026-11-27 cross-model review (Sonnet) -------------


def test_staged_path_that_the_destination_ignores_is_refused(tmp_path):
    """Copying over an ignored local file loses it, and `git add -A` would not
    even publish the copy."""
    stage, dest = _repo(tmp_path, exclude_rules="local_paths.yaml\n")
    _write(dest, "local_paths.yaml", "mine")
    _write(stage, "local_paths.yaml", "ours")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)

    assert "local_paths.yaml" in str(exc.value)
    assert (dest / "local_paths.yaml").read_text(encoding="utf-8") == "mine"


def test_tracked_file_with_uncommitted_edits_is_refused(tmp_path):
    stage, dest = _repo(tmp_path, tracked=["edited.py", "withdrawn.py", "keep.py"])
    _write(dest, "withdrawn.py", "local work")   # withdrawn upstream, edited here
    _write(dest, "edited.py", "local work")      # supplied by stage, edited here
    _write(stage, "edited.py", "ours")
    _write(stage, "keep.py", "tracked")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)

    assert all(x in str(exc.value) for x in ["edited.py", "withdrawn.py"])
    assert (dest / "withdrawn.py").read_text(encoding="utf-8") == "local work"
    assert (dest / "edited.py").read_text(encoding="utf-8") == "local work"


def test_added_but_never_committed_file_is_refused(tmp_path):
    stage, dest = _repo(tmp_path, tracked=["base.py"])
    _write(dest, "new.py", "work in progress")
    _git(dest, "add", "new.py")
    _write(stage, "base.py", "tracked")

    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)
    assert (dest / "new.py").exists()


def test_a_previous_runs_own_changes_do_not_block_a_rerun(tmp_path):
    """The documented flow is a dry run, read the list, then `--push`: the
    second run meets the first run's uncommitted writes and deletions."""
    stage, dest = _repo(tmp_path, tracked=["a.py", "withdrawn.py"])
    _write(stage, "a.py", "changed")

    mst.sync(stage, dest)
    written, deleted, unchanged = mst.sync(stage, dest)

    assert (written, deleted, unchanged) == (0, 0, 1)
    assert not (dest / "withdrawn.py").exists()


def test_stray_exposed_by_the_new_gitignore_stops_the_sync(tmp_path):
    """The stage's .gitignore drops a rule: a file that WAS ignored is now
    something `git add -A` would publish."""
    stage, dest = _repo(tmp_path, ignored_rules="secret.txt\n")
    _write(dest, "secret.txt", "local")
    _write(stage, ".gitignore", "__pycache__/\n")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)
    assert "secret.txt" in str(exc.value)
    assert (dest / "secret.txt").exists()


def test_withdrawn_nested_gitignore_exposing_a_stray_stops_the_sync(tmp_path):
    stage, dest = _repo(tmp_path, tracked=["docs/.gitignore"])
    _write(dest, "docs/.gitignore", "draft.md\n")
    _git(dest, "add", "docs/.gitignore")
    _commit(dest)
    _write(dest, "docs/draft.md", "local")
    _write(stage, "README.md")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)
    assert "docs/draft.md" in str(exc.value)
    assert (dest / "docs/draft.md").exists()


def test_global_excludes_file_is_honoured(tmp_path):
    stage, dest = _repo(tmp_path)
    excludes = _write(tmp_path, "global-excludes", "scratch.md\n")
    _git(dest, "config", "core.excludesFile", str(excludes))
    _write(dest, "scratch.md", "local")
    _write(stage, "README.md")

    mst.sync(stage, dest)
    assert (dest / "scratch.md").exists()


def test_stray_under_github_and_nested_repo_are_refused(tmp_path):
    stage, dest = _repo(tmp_path)
    _write(dest, ".github/local-notes.md", "local")
    nested = dest / "vendor" / "other"
    nested.mkdir(parents=True)
    _git(nested, "init", "-q")
    _write(nested, "x.py")
    _write(stage, "README.md")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)
    assert ".github/local-notes.md" in str(exc.value)
    assert "vendor/other" in str(exc.value)


def test_stage_git_internals_are_never_copied(tmp_path):
    stage, dest = _repo(tmp_path)
    _write(stage, "README.md")
    _write(stage, ".git/config", "[core]\n\tbare = true\n")
    _write(stage, "sub/.git/HEAD", "junk")
    before = (dest / ".git/config").read_text(encoding="utf-8")

    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)

    assert (dest / ".git/config").read_text(encoding="utf-8") == before
    assert not (dest / "sub/.git").exists()


def test_submodule_gitlink_in_destination_is_refused(tmp_path):
    stage, dest = _repo(tmp_path)
    sha = "0123456789abcdef0123456789abcdef01234567"
    _git(dest, "update-index", "--add", "--cacheinfo", f"160000,{sha},sub")
    _write(stage, "README.md")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)
    assert "sub" in str(exc.value)


def test_deleted_count_only_counts_files_that_existed(tmp_path):
    stage, dest = _repo(tmp_path, tracked=["gone.py", "here.py"])
    (dest / "gone.py").unlink()
    _write(stage, "README.md")

    written, deleted, unchanged = mst.sync(stage, dest)
    assert deleted == 1


def test_main_exit_codes(tmp_path):
    import subprocess as sp
    stage, dest = _repo(tmp_path, untracked=["stray.txt"])
    _write(stage, "README.md")
    run = lambda d: sp.run([sys.executable, str(_SUBJECT), str(stage), str(d)],
                           capture_output=True, text=True)
    assert run(dest).returncode == 3
    plain = tmp_path / "plain"
    plain.mkdir()
    assert run(plain).returncode == 3  # not a git checkout: refused
    assert sp.run([sys.executable, str(_SUBJECT), str(tmp_path / "no-stage"), str(dest)],
                  capture_output=True).returncode == 2
    (dest / "stray.txt").unlink()
    assert run(dest).returncode == 0


# --- members found by the second cross-model round (2026-11-27) --------------


def test_no_commit_yet_index_only_file_is_local_work(tmp_path):
    stage, dest = tmp_path / "stage", tmp_path / "dest"
    stage.mkdir()
    dest.mkdir()
    _git(dest, "init", "-q")
    _write(dest, "a.py", "only in the index")
    _git(dest, "add", "a.py")
    _write(stage, "README.md")

    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)
    assert (dest / "a.py").exists()


def test_directory_where_the_manifest_has_a_file_is_refused(tmp_path):
    stage, dest = _repo(tmp_path, exclude_rules="thing/\n")
    _write(dest, "thing/local.md", "local")
    _write(stage, "thing", "a file now")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)
    assert "thing" in str(exc.value)
    assert (dest / "thing/local.md").exists()


def test_file_where_the_manifest_needs_a_directory_is_refused(tmp_path):
    stage, dest = _repo(tmp_path, exclude_rules="thing\n")
    _write(dest, "thing", "local file")
    _write(stage, "thing/inner.py")

    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)
    assert (dest / "thing").read_text(encoding="utf-8") == "local file"


def test_symlink_on_a_staged_path_is_refused(tmp_path):
    stage, dest = _repo(tmp_path)
    outside = _write(tmp_path, "outside/target.txt", "not ours")
    try:
        (dest / "link.txt").symlink_to(outside)
    except OSError:
        pytest.skip("this account cannot create symlinks")
    _git(dest, "add", "link.txt")
    _commit(dest)
    _write(stage, "link.txt", "published")

    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)
    assert outside.read_text(encoding="utf-8") == "not ours"


def test_local_edits_to_a_protected_file_the_stage_does_not_supply_are_fine(tmp_path):
    stage, dest = _repo(tmp_path, tracked=[".github/FUNDING.yml"],
                        ignored_rules="x\n")
    _write(dest, ".github/FUNDING.yml", "edited locally")
    _write(dest, ".gitignore", "x\ny\n")
    _write(stage, "README.md")

    mst.sync(stage, dest)  # never touched, so nothing at risk: no refusal
    assert (dest / ".github/FUNDING.yml").read_text(encoding="utf-8") == "edited locally"


# --- members found by the /release review phase (2026-11-27) ----------------


def test_same_size_same_mtime_rewrite_is_not_a_false_stop(tmp_path):
    """filecmp caches by (size, mtime); copy2 copies the mtime, so a cached
    pre-write "different" answer must not be reused after the write."""
    import os
    stage, dest = _repo(tmp_path, tracked=["a.py"])
    _write(dest, "a.py", "old!")
    _commit_all(dest)
    src = _write(stage, "a.py", "new!")
    st = (dest / "a.py").stat()
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns))

    def commit_rehashed():
        # git itself misses a same-size, same-mtime edit (its stat cache); re-add so the
        # fixture's commit really holds what is on disk.
        _git(dest, "rm", "--cached", "-q", "a.py")
        _commit_all(dest)

    for _ in range(3):  # a cache is per process: one run can hide it
        mst.sync(stage, dest)
        commit_rehashed()
        _write(dest, "a.py", "old!")
        os.utime(dest / "a.py", ns=(st.st_atime_ns, st.st_mtime_ns))
        commit_rehashed()
    assert (dest / "a.py").read_text(encoding="utf-8") == "old!"


def test_staged_path_hidden_by_the_destinations_ignore_rules_is_refused(tmp_path):
    """Not on disk yet, so nothing local is lost, but `git add -A` would never
    publish it: a silent gap in the published mirror."""
    stage, dest = _repo(tmp_path, ignored_rules="*.log\n")
    _write(stage, ".gitignore", "*.log\n")
    _write(stage, "build.log", "published?")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)
    assert "build.log" in str(exc.value)
    assert not (dest / "build.log").exists()


@pytest.mark.parametrize("flag", ["--skip-worktree", "--assume-unchanged"])
def test_tracked_file_hidden_from_git_status_is_refused(tmp_path, flag):
    """Edits to a skip-worktree / assume-unchanged file do not show in
    `git status`, so the dirty check cannot see local work there."""
    stage, dest = _repo(tmp_path, tracked=["cfg.py", "keep.py"])
    _git(dest, "update-index", flag, "cfg.py")
    _write(dest, "cfg.py", "local settings")
    _write(stage, "keep.py", "tracked")

    with pytest.raises(mst.StrayFiles) as exc:
        mst.sync(stage, dest)
    assert "cfg.py" in str(exc.value)
    assert (dest / "cfg.py").read_text(encoding="utf-8") == "local settings"


# --- members main's version still let through, fixed for d-a303c2 (2026-11-27) ---


def test_symlinked_directory_on_a_staged_path_is_refused(tmp_path):
    """A tracked directory symlink sends the write outside the checkout."""
    stage, dest = _repo(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (dest / "docs").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create symlinks")
    _git(dest, "add", "docs")
    _commit(dest)
    _write(stage, "docs/a.md", "published")

    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)
    assert not (outside / "a.md").exists()


def test_junction_on_a_staged_path_is_refused(tmp_path):
    if sys.platform != "win32" or not hasattr(Path, "is_junction"):
        pytest.skip("junctions are a Windows feature (Python 3.12+ to detect)")
    stage, dest = _repo(tmp_path, exclude_rules="jn\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    subprocess.run(["cmd", "/c", "mklink", "/J", str(dest / "jn"), str(outside)],
                   check=True, capture_output=True)
    _write(stage, "jn/f.txt", "published")

    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)
    assert not (outside / "f.txt").exists()


def test_info_exclude_of_a_worktree_destination_is_found(tmp_path):
    """In a linked worktree `.git` is a file; the exclude rules live in the main repo."""
    main = tmp_path / "main"
    main.mkdir()
    _git(main, "init", "-q")
    _write(main, "README.md")
    _git(main, "add", "README.md")
    _commit(main)
    dest = tmp_path / "dest"
    _git(main, "worktree", "add", "-q", "--detach", str(dest))
    common = Path(_git_out(dest, "rev-parse", "--path-format=absolute",
                           "--git-path", "info/exclude").strip())
    common.parent.mkdir(parents=True, exist_ok=True)
    common.write_text("plans/\n", encoding="utf-8")
    _write(dest, "plans/ledger.md", "another session's")
    stage = tmp_path / "stage"
    _write(stage, "README.md", "x")

    mst.sync(stage, dest)
    assert (dest / "plans/ledger.md").exists()


def test_nested_gitignore_the_sync_keeps_still_counts(tmp_path):
    """`.github/` is never deleted from, so its .gitignore survives and its rules
    still hide a local file there: no false refusal."""
    stage, dest = _repo(tmp_path, tracked=[".github/.gitignore"])
    _write(dest, ".github/.gitignore", "notes.md\n")
    _commit_all(dest)
    _write(dest, ".github/notes.md", "local")
    _write(stage, "README.md")

    mst.sync(stage, dest)
    assert (dest / ".github/notes.md").exists()


def test_staged_name_with_a_line_break_is_refused(tmp_path):
    stage, dest = _repo(tmp_path)
    _write(stage, "README.md")
    try:
        _write(stage, "odd\nname.md")
    except OSError:
        pytest.skip("this filesystem cannot hold a line break in a name")
    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)
    assert not (dest / "README.md").exists()


def test_autocrlf_checkout_is_not_mistaken_for_local_edits(tmp_path):
    """HEAD holds LF, the working file CRLF (core.autocrlf=true): that is the same
    published content, and hash-object's clean filter must keep it so. Comparing
    with --no-filters would refuse every untouched CRLF checkout (d-a303c2)."""
    stage, dest = _repo(tmp_path)
    _git(dest, "config", "core.autocrlf", "true")
    (dest / "a.txt").write_bytes(b"one\ntwo\n")
    _git(dest, "add", "a.txt")
    _commit(dest)
    (dest / "a.txt").unlink()
    _git(dest, "checkout", "--", "a.txt")
    assert b"\r\n" in (dest / "a.txt").read_bytes() or sys.platform != "win32"
    (stage / "a.txt").parent.mkdir(parents=True, exist_ok=True)
    (stage / "a.txt").write_bytes(b"three\n")

    mst.sync(stage, dest)
    assert (dest / "a.txt").read_bytes() == b"three\n"

    # a real local edit in a CRLF checkout is still refused
    _git(dest, "add", "a.txt")
    _commit(dest)
    (dest / "a.txt").write_bytes(b"edited\r\n")
    (stage / "a.txt").write_bytes(b"four\n")
    with pytest.raises(mst.StrayFiles):
        mst.sync(stage, dest)
