"""Independent sources come from a declared source map, not from task ids (debt d-d500e8).

Mechanism under test: a count of independent units (families, paired-test units, attack folds) must
read the task set's declared `source_map.json` when there is one, say which basis it used, and refuse
a map that does not fit the task set instead of falling back silently.
"""
from __future__ import annotations

import json

import pytest
import yaml

from framework import headroom as hr
from framework import source_map as sm


def _map(sources, rule="own-source"):
    return sm.parse({"schema": sm.SCHEMA, "basis": "test", "held_out": {"rule": rule, "why": "test"},
                     "caveat": None, "sources": sources}, path="test-map")


# --------------------------------------------------------------------------- the id heuristic (fallback)

def test_a_twin_pair_with_a_letter_suffixed_recipe_counts_once():
    # pu1-iso-R05a / pu1-twin-R05a: the id regex required <letter><digits>$ and counted five such
    # pairs of the PDF universe as ten sources
    assert hr.source_family("pu1-iso-R05a") == hr.source_family("pu1-twin-R05a")
    assert hr.family_count(["pu1-iso-R05a", "pu1-twin-R05a", "pu1-iso-B01", "pu1-twin-B01"]) == 2
    assert hr.source_family("pu1-iso-R05a") != hr.source_family("pu1-iso-R05c")


# --------------------------------------------------------------------------- a declared map

def test_a_declared_map_collapses_two_ids_to_one_source():
    m = _map({"gen-a-0": "template-a", "gen-a-1": "template-a", "gen-b-0": "template-b"})
    assert hr.family_count(["gen-a-0", "gen-a-1", "gen-b-0"]) == 3          # ids alone: three
    assert hr.family_count(["gen-a-0", "gen-a-1", "gen-b-0"], source_map=m) == 2


def test_paired_gap_averages_within_a_declared_source():
    m = _map({"a0": "s1", "a1": "s1", "b0": "s2", "c0": "s3"})
    a = {"a0": 1.0, "a1": 0.0, "b0": 0.5, "c0": 0.4}
    b = {k: 0.0 for k in a}
    g = hr.paired_gap(a, b, source_map=m)
    assert g["n_units"] == 3 and g["n_tasks"] == 4
    assert g["mean_diff"] == pytest.approx((0.5 + 0.5 + 0.4) / 3)


def test_held_out_tasks_not_listed_are_each_their_own_source():
    m = _map({"p0": "s1", "p1": "s1"})
    assert hr.family_count(["p0", "p1", "h-x", "h-y"], source_map=m, public={"p0", "p1"}) == 3


def test_a_public_task_the_map_does_not_declare_is_refused():
    m = _map({"p0": "s1"})
    with pytest.raises(sm.SourceMapError, match="not declared"):
        hr.family_count(["p0", "p-new"], source_map=m, public={"p0", "p-new"})


def test_a_map_naming_a_task_not_in_the_set_is_refused():
    m = _map({"p0": "s1", "ghost": "s2"})
    with pytest.raises(sm.SourceMapError, match="not in the task set"):
        m.check_names_only({"p0", "p1"})


@pytest.mark.parametrize("doc", [
    {"schema": "source-map-v0", "basis": "x", "held_out": {"rule": "own-source"}, "sources": {"a": "b"}},
    {"schema": sm.SCHEMA, "basis": "", "held_out": {"rule": "own-source"}, "sources": {"a": "b"}},
    {"schema": sm.SCHEMA, "basis": "x", "held_out": {"rule": "guess"}, "sources": {"a": "b"}},
    {"schema": sm.SCHEMA, "basis": "x", "held_out": {"rule": "own-source"}, "sources": {}},
])
def test_a_malformed_map_is_refused_not_ignored(doc):
    with pytest.raises(sm.SourceMapError):
        sm.parse(doc)


# --------------------------------------------------------------------------- the report row says its basis

def _arena(tmp_path, *, smap=None, extra_ids=()):
    adir = tmp_path / "toy-arena"
    (adir / "runs" / "v1").mkdir(parents=True)
    (adir / "arena.yaml").write_text(yaml.safe_dump({"arena_id": "toy-arena", "task_set_versions": [
        {"version": "v1", "status": "current", "n_tasks": 4}]}), encoding="utf-8")
    rows = []
    for p, base in (("p1", 0.9), ("p2", 0.4)):
        for i, t in enumerate(["g-a-0", "g-a-1", "g-b-0", "g-c-0", *extra_ids]):
            rows.append({"player_id": p, "player_version": "1", "player_type": "ai-model", "task_id": t,
                         "task_visibility": "public", "score": {"primary": base - 0.1 * (i % 2)}})
    (adir / "runs" / "v1" / "r.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    if smap is not None:
        (adir / "task_sets" / "v1").mkdir(parents=True)
        (adir / "task_sets" / "v1" / sm.FILENAME).write_text(json.dumps(smap), encoding="utf-8")
    return tmp_path


def _doc(sources):
    return {"schema": sm.SCHEMA, "basis": "toy", "held_out": {"rule": "own-source", "why": "toy"},
            "caveat": None, "sources": sources}


def test_without_a_map_the_row_falls_back_to_ids_and_says_so(tmp_path):
    root = _arena(tmp_path)
    (row,) = hr.rows_for_arena("toy-arena", arenas_dir=root)
    assert row["families"] == 4
    assert row["families_basis"] == "id-heuristic"


def test_with_a_map_the_row_counts_declared_sources_and_says_so(tmp_path):
    root = _arena(tmp_path, smap=_doc({"g-a-0": "a", "g-a-1": "a", "g-b-0": "b", "g-c-0": "c"}))
    (row,) = hr.rows_for_arena("toy-arena", arenas_dir=root)
    assert row["families"] == 3
    assert row["families_basis"] == "source-map"
    assert row["gap"]["n_units"] == 3


def test_a_map_naming_a_task_the_records_never_saw_stops_the_report(tmp_path):
    root = _arena(tmp_path, smap=_doc({"g-a-0": "a", "g-a-1": "a", "g-b-0": "b", "g-c-0": "c", "g-zz-9": "z"}))
    with pytest.raises(sm.SourceMapError, match="not in the task set"):
        hr.rows_for_arena("toy-arena", arenas_dir=root)


# --------------------------------------------------------------------------- the committed maps

# the PDF arenas are not in the public mirror: there these two tests have nothing to read
_MAPS_PRESENT = (sm.REPO / "arenas" / "pdf-text-fidelity-v1" / "task_sets" / "v3").is_dir()
needs_maps = pytest.mark.skipif(not _MAPS_PRESENT, reason="arenas/pdf-text-fidelity-v1/task_sets/v3 absent (public mirror)")


@needs_maps
def test_every_pdf_universe_task_set_declares_the_map_its_generator_gives():
    want = sm.universe_document()
    from framework.pdfforge import universe
    revealed = {s.task_key for s in universe.task_specs("v1", include_private=False)}
    assert set(want["sources"]) == revealed
    for arena, v in sm.UNIVERSE_TASK_SETS:
        got = sm.load(sm.REPO / "arenas" / arena, v)
        assert got is not None, f"{arena} {v}: no source_map.json"
        assert got.sources == want["sources"], f"{arena} {v}: stale map (python -m framework.source_map --write)"
        assert got.source_of("pu1-twin-R05a") == got.source_of("pu1-iso-R05a")
        assert len(set(got.sources.values())) == 196   # 146 isolation papers (+ twins), 48 house, 2 controls


@needs_maps
def test_committed_maps_name_no_held_out_task():
    for arena, v in sm.UNIVERSE_TASK_SETS:
        got = sm.load(sm.REPO / "arenas" / arena, v)
        assert all(t.startswith(("pu1-iso-", "pu1-twin-", "pu1-house-", "pu1-ctrl-")) for t in got.sources), arena
