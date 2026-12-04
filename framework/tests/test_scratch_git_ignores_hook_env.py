"""Git calls aimed at ANOTHER repository must not inherit a git hook's repository variables.

Incident 2026-12-03 (release of aca9522f): inside `git push`, git runs the pre-push hook with
GIT_DIR (and friends) pointing at the private repository. The hook runs
`build_public_mirror.py --check`, whose public-repo-guard step builds a scratch repository with
`git -C <scratch> init` / `add -A`. GIT_DIR beats `-C`, so `init` re-initialised the REAL repository
and wrote `core.bare = true` into its shared config: every git command in the main checkout and in
every worktree then failed ("must be run in a work tree"). The guard step reported NOT RUN, and the
hook still printed "OK — both halves of the leak gate passed".

The class: a git subprocess pointed at another repository (`-C <dir>`, `cwd=<dir>`, `init <dir>`)
while repository-local GIT_* variables are set. Members covered here:
  * build_public_mirror.guard_manifest  (scratch init + add)
  * build_public_mirror._stage_for_tests (staged-mirror init + add, cwd= form; added 2026-12-04)
  * build_public_mirror.mirrored_suite_env (the mirrored pytest run; the mirror has no root conftest)
  * mirror_sync_tree._git_z / _head_blobs / _ignored_after_sync (the public checkout, a scratch repo)
  * the test suite itself (root conftest strips the variables; the pre-commit hook runs pytest)
and the second defect: a guard that could not run must fail `--check`, never read as a pass.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = REPO_ROOT / "scripts"
_GUARD = Path.home() / ".claude" / "skills" / "_shared" / "bin" / "public-repo-guard.py"

#: Both operator scripts this file imports; `scripts/` is not published, so in the public mirror the
#: whole module skips. Each is checked by name before it is imported (mirror read guard, 2026-12-04).
_SUBJECTS = (_SCRIPTS / "build_public_mirror.py", _SCRIPTS / "mirror_sync_tree.py")
_PRESENT = all(p.is_file() for p in _SUBJECTS)

pytestmark = pytest.mark.skipif(not _PRESENT, reason="scripts/ is not part of the public package")

if _PRESENT:
    sys.path.insert(0, str(_SCRIPTS))
    import build_public_mirror as bpm  # noqa: E402
    import mirror_sync_tree as mst  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True, env=env).stdout


@pytest.fixture
def hook_repo(tmp_path, monkeypatch):
    """A stand-in for the repository whose hook is running, with git's hook variables set."""
    real = tmp_path / "real"
    real.mkdir()
    _git(real, "init", "-q")
    (real / "only_in_real.txt").write_text("real\n", encoding="utf-8")
    _git(real, "add", "-A")
    _git(real, "commit", "-qm", "real")
    monkeypatch.setenv("GIT_DIR", str(real / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(real / ".git" / "index"))
    return real


def _bare(real: Path) -> str:
    return _git(real, "config", "--get", "core.bare").strip()


@pytest.mark.skipif(not _GUARD.is_file(), reason="public-repo-guard.py is not installed on this machine")
def test_guard_manifest_inside_a_hook_leaves_the_hook_repo_alone(hook_repo, tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "framework").mkdir(parents=True)
    (src / "framework" / "ok.py").write_text("print('fine')\n", encoding="utf-8")
    monkeypatch.setattr(bpm, "REPO", src)

    verdict, detail = bpm.guard_manifest([Path("framework/ok.py")])

    assert _bare(hook_repo) == "false", "the scratch `git init` re-initialised the hook's repository"
    assert verdict == "PASS", detail


def test_mirror_sync_reads_the_destination_not_the_hook_repo(hook_repo, tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    _git(dest, "init", "-q")
    (dest / "published.txt").write_text("pub\n", encoding="utf-8")
    _git(dest, "add", "-A")
    _git(dest, "commit", "-qm", "pub")

    assert mst._git_z(dest, "ls-files", "-z") == ["published.txt"]
    assert set(mst._head_blobs(dest)) == {"published.txt"}
    assert _bare(hook_repo) == "false"


def test_ignored_after_sync_scratch_repo_leaves_the_hook_repo_alone(hook_repo, tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    _git(dest, "init", "-q")
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / ".gitignore").write_text("*.log\n", encoding="utf-8")

    ignored = mst._ignored_after_sync(stage, dest, ["a.log", "b.txt"])

    assert ignored == ["a.log"]
    assert _bare(hook_repo) == "false"


def test_staging_the_mirror_for_its_suite_leaves_the_hook_repo_alone(hook_repo, tmp_path, monkeypatch):
    """`_stage_for_tests` runs `git init` / `add -A` with cwd=<staged mirror>; cwd loses to GIT_DIR
    exactly as `-C` does (found 2026-12-04 while sweeping the class after the 4d8992ec fix)."""
    src = tmp_path / "src"
    (src / "framework").mkdir(parents=True)
    (src / "framework" / "ok.py").write_text("print('fine')\n", encoding="utf-8")
    monkeypatch.setattr(bpm, "REPO", src)
    staged = tmp_path / "staged"

    bpm._stage_for_tests([Path("framework/ok.py")], staged)

    assert _bare(hook_repo) == "false", "the staging `git init` re-initialised the hook's repository"
    assert (staged / ".git").is_dir(), "the staged mirror must be its own git checkout"


def test_a_guard_that_could_not_run_fails_the_check(monkeypatch, capsys):
    monkeypatch.setattr(bpm.publish, "classify_arenas", lambda _d: [])
    monkeypatch.setattr(bpm.publish, "public_manifest", lambda _r: [Path("README.md")])
    monkeypatch.setattr(bpm.publish, "scan_for_leaks", lambda *_a, **_k: [])
    monkeypatch.setattr(bpm, "uncommitted_manifest_paths", lambda *_a: [])
    monkeypatch.setattr(bpm, "guard_manifest",
                        lambda *_a, **_k: ("ERROR", "public-repo-guard ERROR: git init failed in scratch"))
    monkeypatch.setattr(sys, "argv", ["build_public_mirror.py", "--check", "--quiet"])

    assert bpm.main() != 0
    assert "ERROR" in capsys.readouterr().err


def test_a_scratch_git_failure_is_an_error_not_not_run(monkeypatch, tmp_path):
    # NOT_RUN is kept for "the guard is not installed here"; a broken run is an ERROR, which fails.
    if not _GUARD.is_file():
        pytest.skip("public-repo-guard.py is not installed on this machine")
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(bpm, "REPO", src)
    real_run = subprocess.run

    def failing_init(cmd, *a, **k):
        if cmd[:1] == ["git"] and "init" in cmd:
            return subprocess.CompletedProcess(cmd, 128, b"", b"fatal: simulated")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(bpm.subprocess, "run", failing_init)
    verdict, detail = bpm.guard_manifest([Path("a.txt")])
    assert verdict == "ERROR", (verdict, detail)


def test_the_test_session_runs_without_hook_git_variables():
    # The pre-commit hook runs pytest inside git's hook environment; tests that create scratch
    # repositories (`git init <tmp>`) would otherwise re-initialise the real one.
    leaked = sorted(k for k in os.environ if k in {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
                                                   "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_PREFIX"})
    assert leaked == []


def test_the_mirrored_suite_runs_without_hook_git_variables(monkeypatch, tmp_path):
    """The mirror ships no root conftest, so nothing strips GIT_* inside the mirrored suite: its
    env must come without them, or a test that asks git about the staged checkout would read the
    hook's repository (review 2026-12-04, residual class member)."""
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "hook" / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "hook" / ".git" / "index"))

    env = bpm.mirrored_suite_env(tmp_path / "staged")

    assert not [k for k in env if k.upper().startswith("GIT_")]
    assert env["PYTHONPATH"] == str(tmp_path / "staged")
