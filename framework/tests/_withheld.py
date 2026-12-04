"""Skip a test's private-data part where the public mirror withholds the file it needs.

The public mirror ships only `contract/public_manifest.txt`. A mirrored test that
needs a file the mirror withholds (a private arena's gold, a catalog, a stored run,
`scripts/`, a private seed) calls `withheld(path)` before reading it:

  * in the PUBLIC MIRROR with the file absent: the test SKIPS, and the reason names
    the file ("... is not in the public mirror"), so "did not run" never reads as
    "passed";
  * in the PRIVATE repo: the path is returned and registered (a missing file then
    fails loudly at the read), so the
    private suite's mirror read guard (`scripts/mirror_read_guard.py`, d-58aa5a)
    accepts the read.

Never wrap a read in try/except-and-pass instead: that is a silent pass in the mirror.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

#: Normalised absolute paths (files or folders) the running test has declared. The
#: private suite's guard clears it around every test.
ALLOWED: set[str] = set()


def _short(p: Path) -> str:
    name = p.as_posix()
    for marker in ("/arenas/", "/framework/", "/scripts/", "/players/", "/runs/", "/contract/"):
        if marker in name:
            return name[name.index(marker) + 1:]
    return name


def withheld(path: str | os.PathLike, why: str = "") -> Path:
    """Return `path`; in the public mirror, skip the calling test instead when it is absent.

    The skip fires ONLY in the public mirror (`framework.publish.IN_PUBLIC_MIRROR`): in
    the private repo a missing file must fail loudly at the read, never skip (consult
    2026-11-25, framework/tests/test_mirror_skips_fire_only_in_mirror.py).
    """
    from framework.publish import IN_PUBLIC_MIRROR

    p = Path(path)
    if IN_PUBLIC_MIRROR and not p.exists():
        suffix = f" ({why})" if why else ""
        pytest.skip(f"{_short(p)} is not in the public mirror{suffix} -- NOT verified here")
    ALLOWED.add(os.path.normcase(os.path.abspath(p)))
    return p


def local_secret(path: str | os.PathLike, why: str = "") -> Path:
    """Like `withheld`, for a GITIGNORED secret (a `.private_seed`): skip wherever it is absent.

    A private seed is legitimately missing from the mirror, a clean clone and a fresh
    worktree alike, so its absence is not a defect anywhere; the skip names the file.
    """
    p = Path(path)
    if not p.exists():
        suffix = f" ({why})" if why else ""
        pytest.skip(f"{_short(p)} absent on this machine (a gitignored secret, never "
                    f"mirrored){suffix} -- NOT verified here")
    ALLOWED.add(os.path.normcase(os.path.abspath(p)))
    return p
