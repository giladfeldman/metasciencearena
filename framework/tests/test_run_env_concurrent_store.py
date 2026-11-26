"""run_env._store is safe when several runs start at once (d-4da5c1).

2026-10-15: four framework runs started within one second all stored the same env; the
store wrote `<sha>.tmp` (one shared name) and `os.replace` raised PermissionError
(WinError 32) in the losers. A content-addressed store whose target already holds the
identical content has succeeded, whoever wrote it.
"""
from __future__ import annotations

import os
import threading

from framework import run_env


def test_many_concurrent_stores_of_one_env_all_succeed(tmp_path):
    env = {"isolation": "container", "x": list(range(2000))}
    errors, shas = [], []

    def go():
        try:
            for _ in range(15):
                shas.append(run_env.store_env(env, tmp_path))
        except Exception as exc:  # noqa: BLE001 - the test reports any failure
            errors.append(repr(exc))

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(set(shas)) == 1
    assert list((tmp_path / "envs").glob("*.tmp")) == []


def test_a_replace_that_loses_to_an_identical_writer_is_success(tmp_path, monkeypatch):
    env = {"isolation": "container", "y": 1}
    sha = run_env.canonical_sha256(env)
    real_replace = os.replace

    def lose(src, dst):
        # another process put the identical file in place first and holds it open
        real_replace(src, str(dst) + ".winner")
        os.rename(str(dst) + ".winner", dst)
        raise PermissionError(32, "The process cannot access the file because it is being used")
    monkeypatch.setattr(run_env.os, "replace", lose)
    assert run_env.store_env(env, tmp_path) == sha
    assert (tmp_path / "envs" / f"{sha}.json").exists()
    assert list((tmp_path / "envs").glob("*.tmp")) == []
