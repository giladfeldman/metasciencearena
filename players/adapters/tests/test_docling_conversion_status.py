"""d-54e783: the in-process Docling path must not score a PARTIAL_SUCCESS as complete.

`convert` raises on FAILURE but returns PARTIAL_SUCCESS (failed pages, a document
timeout) as an ordinary result. The 2.135 worker already refuses it; the in-process
path (`convert_bytes`, used by docling-text/-tables/-sections) did not. No docling
import needed: the status check is duck-typed.
"""
from __future__ import annotations

import enum
import sys
import types

import pytest

from players.adapters import _docling_common as dc


class _Status(enum.Enum):   # mirrors docling.datamodel.base_models.ConversionStatus values
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILURE = "failure"


class _Err:
    error_message = "page 3 timed out"


class _Result:
    def __init__(self, status):
        self.status = status
        self.document = object()
        self.errors = [_Err()] if status is not _Status.SUCCESS else []


def test_success_returns_the_document():
    r = _Result(_Status.SUCCESS)
    assert dc.require_success(r) is r.document


@pytest.mark.parametrize("status", [_Status.PARTIAL_SUCCESS, _Status.FAILURE, "partial_success", None])
def test_anything_but_success_raises(status):
    with pytest.raises(RuntimeError, match="not 'success'"):
        dc.require_success(_Result(status))


def test_convert_bytes_refuses_a_partial_conversion(monkeypatch):
    # Stand in for docling.datamodel.base_models so the test runs without docling.
    mod = types.ModuleType("docling.datamodel.base_models")
    mod.DocumentStream = lambda name, stream: (name, stream)
    for name in ("docling", "docling.datamodel"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "docling.datamodel.base_models", mod)

    class _Conv:
        def convert(self, stream):
            return _Result(_Status.PARTIAL_SUCCESS)

    with pytest.raises(RuntimeError, match="partial_success"):
        dc.convert_bytes(_Conv(), b"%PDF")
