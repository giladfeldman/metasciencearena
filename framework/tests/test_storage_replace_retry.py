"""framework.storage._replace_with_retry: a transient PermissionError is retried, a persistent one raises."""
from pathlib import Path

import pytest

from framework import storage


def test_transient_lock_is_retried(tmp_path, monkeypatch):
    src, dest = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    src.write_text("x", encoding="utf-8")
    real, calls = Path.replace, []

    def flaky(self, target):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(32, "in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", flaky)
    storage._replace_with_retry(src, dest, wait_s=0)
    assert dest.read_text(encoding="utf-8") == "x" and len(calls) == 3


def test_persistent_lock_raises(tmp_path, monkeypatch):
    src = tmp_path / "a.jsonl"
    src.write_text("x", encoding="utf-8")
    monkeypatch.setattr(Path, "replace", lambda self, t: (_ for _ in ()).throw(PermissionError(32, "in use")))
    with pytest.raises(PermissionError):
        storage._replace_with_retry(src, tmp_path / "b.jsonl", attempts=3, wait_s=0)
