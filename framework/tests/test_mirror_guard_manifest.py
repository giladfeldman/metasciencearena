"""`build_public_mirror --check` runs the public-repo-guard over the manifest (d-31ddb2).

On 2026-11-27 the mirror sync passed every private-repo gate and then the PUBLIC repo's
pre-commit hook blocked two lines in two files (a portfolio path and a plan-document name).
The guard patterns are the public repo's own rule; they must fail in the private repo, before
a sync stages anything. The guard resolves "is this repo public?" from the repo it runs in,
and the private repo answers "private, nothing to check", so the check stages the manifest
into a scratch git repo and forces the PUBLIC verdict for the mirror's own slug.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_SUBJECT = REPO_ROOT / "scripts" / "build_public_mirror.py"
_GUARD = Path.home() / ".claude" / "skills" / "_shared" / "bin" / "public-repo-guard.py"

# `scripts/` is not in the public manifest; see test_mirror_sync_tree.py. The guard lives in the
# operator's home directory, so a machine without it skips instead of failing.
pytestmark = [
    pytest.mark.skipif(not _SUBJECT.is_file(), reason="scripts/build_public_mirror.py is not part of the public package"),
    pytest.mark.skipif(not _GUARD.is_file(), reason="public-repo-guard.py is not installed on this machine"),
]

if _SUBJECT.is_file():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from build_public_mirror import guard_manifest  # noqa: E402

# Built from pieces so this file does not itself carry the pattern it tests for.
_PORTFOLIO_PATH = "/".join(["", "Users", "fil" + "in", "Vibe"])


def _tree(root: Path, files: dict[str, str]) -> list[Path]:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return [Path(r) for r in files]


def test_a_portfolio_path_in_a_manifest_file_is_blocked_in_the_private_repo(tmp_path, monkeypatch):
    monkeypatch.setitem(guard_manifest.__globals__, "REPO", tmp_path)  # the module guard_manifest reads
    files = _tree(tmp_path, {
        "framework/ok.py": "print('fine')\n",
        "framework/bad.py": f"ROOT = '{_PORTFOLIO_PATH}'\n",
    })

    verdict, detail = guard_manifest(files)

    assert verdict == "BLOCK", detail
    assert "framework/bad.py" in detail
    assert "framework/ok.py:" not in detail, "the clean file must not be named as a finding"


def test_a_clean_manifest_passes_and_says_what_it_ran(tmp_path, monkeypatch):
    # The two-sided control: a zero must be a real zero, with the scan's own line count as proof.
    monkeypatch.setitem(guard_manifest.__globals__, "REPO", tmp_path)  # the module guard_manifest reads
    files = _tree(tmp_path, {"framework/ok.py": "print('fine')\n", "README.md": "Meta Science Arena\n"})

    verdict, detail = guard_manifest(files)

    assert verdict == "PASS", detail
    assert "PUBLIC" in detail and "2 path(s)" in detail


def test_an_ambient_private_override_cannot_mute_the_check(tmp_path, monkeypatch):
    monkeypatch.setenv("PUBLIC_REPO_GUARD_VISIBILITY", "private")
    monkeypatch.setitem(guard_manifest.__globals__, "REPO", tmp_path)  # the module guard_manifest reads
    files = _tree(tmp_path, {"framework/bad.py": f"ROOT = '{_PORTFOLIO_PATH}'\n"})

    verdict, _ = guard_manifest(files)

    assert verdict == "BLOCK"


def test_a_missing_guard_is_reported_not_run_never_pass(tmp_path, monkeypatch):
    monkeypatch.setitem(guard_manifest.__globals__, "REPO", tmp_path)  # the module guard_manifest reads
    files = _tree(tmp_path, {"framework/ok.py": "x\n"})

    verdict, detail = guard_manifest(files, guard=tmp_path / "no-such-guard.py")

    assert verdict == "NOT_RUN"
    assert "NOT RUN" in detail
