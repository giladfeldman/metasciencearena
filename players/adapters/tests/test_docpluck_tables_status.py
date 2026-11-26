"""docpluck >= 2.4.160 `tables_status`: a failed table pass is not an empty answer.

Before 2.4.160 `tables == []` meant both "this paper prints no table" and "the table
pass crashed" (docpluck letter 2026-11-16). Scored as an answer, a crash on a paper
with tables reads as a total miss, and a crash on a no-table control reads as a
perfect true negative. The adapter now:

* `ok`                         -> the list is docpluck's answer (empty included);
* `failed:*` / `not_run:*`     -> raises: the record is errored, never scored;
* `partial:*` with tables      -> emits them (what the tool returned), status recorded;
* `partial:*` with no tables   -> raises (an empty list from an incomplete pass);
* key absent or null (the pinned 2.4.158, or an older library behind the service)
                               -> unchanged behaviour, recorded as `tables_status=unknown`.

Both shapes are tested: the 2.4.158 result (no key) and the 2.4.160 result.
"""
from __future__ import annotations

import pytest

from players.adapters.docpluck_tables import DocpluckTablesAdapter


class _FakeDocpluck:
    def __init__(self, result):
        self._result = result

    def extract_pdf_structured(self, pdf_bytes, **kw):
        return self._result


def _run(result):
    a = DocpluckTablesAdapter.__new__(DocpluckTablesAdapter)
    a._dp = _FakeDocpluck(result)
    return a._extract(b"%PDF")


_T = {"id": "t1", "label": "Table 1", "caption": "Table 1. Means", "page": 2, "kind": "structured",
      "n_rows": 1, "n_cols": 1, "header_rows": 0, "caption_status": "matched",
      "cells": [{"r": 0, "c": 0, "rowspan": 1, "colspan": 1, "text": "x", "is_header": False}]}


# --- 2.4.158 shape: no `tables_status` key -> behaviour unchanged, status unknown ----

def test_legacy_shape_empty_list_is_still_an_answer_and_status_is_unknown():
    out = _run({"tables": [], "table_extraction_version": "2.4.17"})
    assert out["tables"] == []
    assert "tables_status=unknown" in out["player_strategy_notes"]


def test_legacy_shape_tables_unchanged():
    out = _run({"tables": [_T], "table_extraction_version": "2.4.17"})
    assert [t["label"] for t in out["tables"]] == ["Table 1"]
    assert "tables_status=unknown" in out["player_strategy_notes"]


def test_null_status_is_unknown_not_ok():
    out = _run({"tables": [], "tables_status": None})
    assert out["tables"] == [] and "tables_status=unknown" in out["player_strategy_notes"]


# --- 2.4.160 shape ---------------------------------------------------------------

def test_ok_empty_is_a_real_absence():
    out = _run({"tables": [], "tables_status": "ok"})
    assert out["tables"] == []
    assert "tables_status=ok" in out["player_strategy_notes"]


@pytest.mark.parametrize("status", ["failed:structured_exception", "failed:camelot_crash",
                                    "not_run:no_text_layer"])
@pytest.mark.parametrize("tables", [[], [_T]])
def test_failed_or_not_run_pass_raises(status, tables):
    with pytest.raises(RuntimeError, match="tables_status"):
        _run({"tables": tables, "tables_status": status})


def test_partial_with_tables_emits_them_and_records_status():
    out = _run({"tables": [_T], "tables_status": "partial:table_candidate_rejected_as_partial_grid"})
    assert [t["label"] for t in out["tables"]] == ["Table 1"]
    assert "tables_status=partial:table_candidate_rejected_as_partial_grid" in out["player_strategy_notes"]


def test_partial_with_no_tables_raises():
    with pytest.raises(RuntimeError, match="tables_status"):
        _run({"tables": [], "tables_status": "partial:x"})


def test_unrecognised_status_raises():
    """A status value docpluck has not documented is not read as `ok`."""
    with pytest.raises(RuntimeError, match="tables_status"):
        _run({"tables": [], "tables_status": "weird"})
