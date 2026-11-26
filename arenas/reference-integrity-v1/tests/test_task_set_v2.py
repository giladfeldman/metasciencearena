"""Task set v2 (2026-11-12): the fixes for d-e05f73 and d-4010ed, tested as classes.

Each test names the MECHANISM it guards and covers every member of that class in this
arena, on BOTH splits (the private split is drawn here from a fixed throwaway seed, never
the secret one, so no held-out task is materialised by the test suite).

(a) A record presented as correct does not match the registry record its DOI resolves to.
    Members: every main-catalog entry, every clean control, every known replication, and
    every reference the generator renders clean from them.
(b) The input carries a non-evidence surface feature that predicts the gold label.
    Members: the reference_id (catalog id, `cc_` prefix, slot suffix), literal marker
    strings in authors/title ("Mismatch, X.", " (revised)"), list position, marker
    order, field order, author count.
(c) Gold keys a reference clean although the defining condition of a kind holds for it:
    an original listed without its known replication.
    Members: a clean-filler render of an original, a render of an original under any
    OTHER kind, catalog originals with no declared replication status, and a declared
    "replication" that is not one.

Each test was run against the v1 behaviour first and watched fail (see CHANGELOG v2).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from framework.publish import IN_PUBLIC_MIRROR
import yaml

ARENA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location("_reference_integrity_generator_v2", ARENA_DIR / "generator.py")
generator = importlib.util.module_from_spec(_SPEC)
sys.modules["_reference_integrity_generator_v2"] = generator
_SPEC.loader.exec_module(generator)

V2 = "v2"
#: A throwaway private-split seed: same code path as the real private split, no secret.
TEST_PRIVATE_SEED = 424242
CATALOG_V2 = ARENA_DIR / "catalogs" / "references_v2.yaml"
CONTROLS_V2 = ARENA_DIR / "catalogs" / "clean_controls_v2.yaml"
CROSSREF_V2 = ARENA_DIR / "catalogs" / "crossref_v2.json"
PROMPT_V3 = REPO_ROOT / "players" / "prompts" / "reference_integrity_v3.txt"


def _tasks(version=V2):
    """(envelope, gold) for the revealed split (seed 0) and a throwaway private split."""
    out = []
    for split, seed in (("revealed", 0), ("private", TEST_PRIVATE_SEED)):
        for env in generator.generate(version, seed, split=split):
            out.append((env, generator.ground_truth(env["task_id"])))
    return out


def _records(catalog: list | dict) -> list[dict]:
    """Every bibliographic record of a catalog: entries, controls and known replications."""
    entries = catalog if isinstance(catalog, list) else [e for pool in catalog.values() for e in pool]
    out = []
    for e in entries:
        out.append(e)
        if e.get("known_replication"):
            out.append(e["known_replication"])
    return out


def _load(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# (a) every record presented as correct is its DOI's registry record
# --------------------------------------------------------------------------------------

def _crossref_by_doi():
    data = json.loads(CROSSREF_V2.read_text(encoding="utf-8"))
    return {r["doi"]: r for r in data["results"]}


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (ARENA_DIR / "catalogs" / "crossref_v2.json").is_file(),
                    reason="catalogs/crossref_v2.json is not in the public mirror -- NOT verified here")
def test_every_v2_catalog_record_matches_its_crossref_record():
    """Members: main entries, clean controls, known replications. Two-sided: the Crossref
    snapshot holds exactly the catalog's DOIs, so an unchecked record cannot slip in and a
    stale snapshot entry cannot vouch for a record that is gone."""
    records = _records(_load(CATALOG_V2)) + _records(_load(CONTROLS_V2))
    snap = _crossref_by_doi()
    assert {r["doi"] for r in records} == set(snap)
    bad = []
    for r in records:
        s = snap[r["doi"]]
        if not (s.get("resolved") and s.get("ok") and s["title"] == r["title"]
                and s["first_author"] == r["authors"][0] and s["year"] == r["year"]):
            bad.append((r["doi"], s.get("crossref_first_family"), s.get("crossref_title")))
    assert not bad, f"catalog records that are not their DOI's registry record: {bad}"


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (ARENA_DIR / "catalogs" / "crossref_v2.json").is_file(),
                    reason="catalogs/crossref_v2.json is not in the public mirror -- NOT verified here")
def test_every_clean_rendered_reference_is_a_verified_catalog_record():
    """Member: the rendering path. Every reference keyed clean in a v2 task carries a
    verified record's authors, year, title, DOI and venue unaltered."""
    verified = {}
    for r in _records(_load(CATALOG_V2)) + _records(_load(CONTROLS_V2)):
        verified[r["doi"]] = (list(r["authors"]), r["year"], r["title"], r["venue"])
    snap = _crossref_by_doi()
    n = 0
    for env, gold in _tasks():
        clean = {g["reference_id"] for g in gold["references"] if not g["flagged"]}
        for ref in env["input"]["references"]:
            if ref["reference_id"] in clean:
                n += 1
                assert ref["doi"] in verified and snap[ref["doi"]]["ok"], ref
                assert (ref["authors"], ref["year"], ref["title"], ref["venue"]) == verified[ref["doi"]], ref
    assert n > 100  # positive control: the loop saw the clean references


# --------------------------------------------------------------------------------------
# (b) no surface cue outside the defined evidence predicts the label
# --------------------------------------------------------------------------------------

def _cue_features(env: dict) -> list[tuple[str, dict]]:
    """(reference_id, cue features) for every listed reference.

    Only NON-evidence features. The evidence a kind is defined by (a retraction marker
    in the DOI, a malformed DOI, the venue, the title's wording, cited_in_text, a marker
    with no reference) is deliberately left out: reading it is the task. A reference
    absent from the markers gets marker_position "n/a" (that absence IS evidence).
    """
    refs = env["input"]["references"]
    markers = env["input"]["in_text_marker_ids"]
    out = []
    for pos, ref in enumerate(refs):
        rid = ref["reference_id"]
        stem = rid.split("__")[0]
        out.append((rid, {
            "id_shape": "".join("9" if c.isdigit() else c for c in rid),
            "id_prefix": stem.split("_")[0] if "_" in stem else stem[:1],
            "id_stem": stem,
            "id_suffix": rid.split("__")[1] if "__" in rid else "",
            "position": pos,
            "marker_position": markers.index(rid) if rid in markers else "n/a",
            "key_order": ",".join(ref.keys()),
            "author_marker": any("mismatch" in a.lower() for a in ref["authors"]),
            "title_marker": "(revised)" in ref["title"].lower(),
            "n_authors": len(ref["authors"]),
        }))
    return out


def _rows(version, seeds, split):
    rows = []
    for seed in seeds:
        for env in generator.generate(version, seed, split=split):
            gold = {g["reference_id"]: g["issue_kind"] for g in generator.ground_truth(env["task_id"])["references"]}
            for rid, feats in _cue_features(env):
                rows.append((feats, gold[rid]))
    return rows


#: Learn cues on the revealed split plus four throwaway private seeds; test them on five
#: other throwaway private seeds (none is the secret seed).
_TRAIN = (("revealed", (0,)), ("private", (1001, 1002, 1003, 1004)))
_TEST = ("private", (2001, 2002, 2003, 2004, 2005))


def _cue_findings(version) -> dict:
    """A cue-only classifier, both directions.

    flag cues : a feature value whose training items are >= 75% flagged (n >= 3); on the
                test seeds it is a finding if the items it fires on are flagged more often
                than the test base rate + 0.15.
    clean cues: a feature value with >= 30 training items, none flagged; a finding if it
                again covers >= 30 test items and none is flagged (the v1 `cc_` prefix).
    """
    train = [r for split, seeds in _TRAIN for r in _rows(version, seeds, split)]
    test = _rows(version, _TEST[1], _TEST[0])
    tab = defaultdict(lambda: defaultdict(Counter))
    for feats, kind in train:
        for name, v in feats.items():
            tab[name][v][kind is not None] += 1
    flag_rules, clean_rules = set(), set()
    for name, vals in tab.items():
        for v, c in vals.items():
            n = c[True] + c[False]
            if v == "n/a":
                continue
            if n >= 3 and c[True] / n >= 0.75:
                flag_rules.add((name, v))
            if c[True] == 0 and c[False] >= 30:
                clean_rules.add((name, v))
    base = sum(1 for _, k in test if k) / len(test)
    fired = [k is not None for feats, k in test if any((n, v) in flag_rules for n, v in feats.items())]
    precision = sum(fired) / len(fired) if fired else None
    held_clean = []
    for rule in clean_rules:
        hits = [k for feats, k in test if feats[rule[0]] == rule[1]]
        if len(hits) >= 30 and not any(hits):
            held_clean.append(rule)
    return {"base": base, "flag_rules": sorted(flag_rules, key=str), "n_fired": len(fired),
            "precision": precision, "clean_cues": sorted(held_clean, key=str)}


def test_a_surface_cue_classifier_cannot_beat_chance_on_v2():
    """Measured 2026-11-12. v1: flag cues `author_marker` and `title_marker` fire on 19
    test items at precision 1.0 (base 0.22), and `id_prefix == "cc"` marks 60 test items
    clean without exception. v2: no flag cue, no clean cue."""
    got = _cue_findings(V2)
    assert got["precision"] is None or got["precision"] <= got["base"] + 0.15, got
    assert not got["clean_cues"], got


@pytest.mark.parametrize("member", ["catalog_id", "cc_prefix", "slot_suffix"])
def test_reference_ids_are_opaque(member):
    """Members of the id cue: the catalog id, the `cc_` prefix of clean controls, and the
    `__r<slot>` suffix (with the tier, the slot fixes the injected kind)."""
    catalog_ids = {e["id"] for e in _load(CATALOG_V2)} | {e["id"] for p in _load(CONTROLS_V2).values() for e in p}
    for env, gold in _tasks():
        ids = [r["reference_id"] for r in env["input"]["references"]] + env["input"]["in_text_marker_ids"]
        ids += [g["reference_id"] for g in gold["references"]]
        for rid in ids:
            assert rid.startswith("R") and rid[1:].isdigit() and len(rid) == 3, rid
            if member == "catalog_id":
                assert not any(c in rid for c in catalog_ids)
            elif member == "cc_prefix":
                assert "cc_" not in rid
            else:
                assert "__" not in rid


@pytest.mark.parametrize("marker", ["Mismatch, X.", "(revised)"])
def test_no_literal_answer_marker_in_any_field(marker):
    """Members: the author-list marker and the title marker metadata_mismatch wrote in v1."""
    n_mismatch = 0
    for env, gold in _tasks():
        n_mismatch += sum(1 for g in gold["references"] if g["issue_kind"] == "metadata_mismatch")
        assert marker not in json.dumps(env["input"], ensure_ascii=False)
    assert n_mismatch > 0  # positive control: v2 still injects metadata_mismatch


def test_metadata_mismatch_still_differs_from_the_canonical_record():
    """Removing the marker must not remove the defect: the listed record is wrong."""
    seen = Counter()
    for env, gold in _tasks():
        refs = {r["reference_id"]: r for r in env["input"]["references"]}
        for g in gold["references"]:
            if g["issue_kind"] != "metadata_mismatch":
                continue
            ref, canon = refs[g["reference_id"]], g["canonical"]
            seen[g["mismatch_field"]] += 1
            assert ref["title"] == canon["title"] and ref["doi"] == canon["doi"]
            if g["mismatch_field"] == "authors":
                assert ref["authors"][0] != canon["authors"][0]
                assert ref["authors"][0].split(",")[0] != canon["authors"][0].split(",")[0]
            else:
                assert ref["year"] != canon["year"]
    assert set(seen) == {"authors", "year"}


def test_field_order_is_the_same_for_every_reference():
    orders = {tuple(r.keys()) for env, _ in _tasks() for r in env["input"]["references"]}
    assert len(orders) == 1, orders


# --------------------------------------------------------------------------------------
# (c) an original is never keyed clean while its known replication is missing
# --------------------------------------------------------------------------------------

def test_every_listed_original_has_its_replication_unless_keyed_replication_uncited():
    """Members: the clean-filler render and the render under every other kind. Checked on
    the rendered input (by DOI), not on the generator's own bookkeeping."""
    originals = {e["doi"]: e["known_replication"]["doi"] for e in _load(CATALOG_V2) if e.get("known_replication")}
    seen = Counter()
    for env, gold in _tasks():
        kind = {g["reference_id"]: g["issue_kind"] for g in gold["references"]}
        listed = {r["doi"] for r in env["input"]["references"]}
        for ref in env["input"]["references"]:
            if ref["doi"] in originals:
                has_rep = originals[ref["doi"]] in listed
                k = kind[ref["reference_id"]]
                seen[k] += 1
                assert has_rep != (k == "replication_uncited"), (env["task_id"], ref["doi"], k)
    assert seen[None] > 0 and seen["replication_uncited"] > 0
    assert len([k for k in seen if k not in (None, "replication_uncited")]) >= 2  # other kinds reached


def test_every_catalog_record_declares_its_replication_status():
    """Member: catalog originals with a real replication but no record of it (v1's
    facial feedback, priming, ego depletion...). Every v2 record is either paired with a
    replication or says why none applies."""
    for e in _load(CATALOG_V2) + [e for p in _load(CONTROLS_V2).values() for e in p]:
        has_rep = bool(e.get("known_replication"))
        declared = str(e.get("replication", "")).startswith("not applicable: ")
        assert has_rep != declared, e["id"]


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (ARENA_DIR / "catalogs" / "crossref_v2.json").is_file(),
                    reason="catalogs/crossref_v2.json is not in the public mirror -- NOT verified here")
def test_every_known_replication_is_called_a_replication_by_its_own_record():
    """Member: a "replication" that is not one (v1 paired grit and the glucose model
    with meta-analyses). The evidence phrase must say "replicat" and was found by the
    Crossref check in the replication's own title or abstract."""
    snap = _crossref_by_doi()
    for e in _load(CATALOG_V2):
        rep = e.get("known_replication")
        if not rep:
            continue
        assert "replicat" in rep["evidence"].lower(), e["id"]
        assert snap[rep["doi"]].get("evidence_source") in {"crossref-title", "crossref-abstract",
                                                          "openalex-abstract"}, e["id"]


# --------------------------------------------------------------------------------------
# shape, versioning, prompt
# --------------------------------------------------------------------------------------

def test_v2_keeps_the_v1_matrix_and_covers_every_kind_on_both_splits():
    for split, seed in (("revealed", 0), ("private", TEST_PRIVATE_SEED)):
        v1 = list(generator.generate("v1", seed, split=split))
        v2 = list(generator.generate(V2, seed, split=split))
        assert Counter(t["difficulty"]["tier"] for t in v1) == Counter(t["difficulty"]["tier"] for t in v2)
        assert [t["difficulty"]["n_issues"] for t in v1] == [t["difficulty"]["n_issues"] for t in v2]
        kinds = set()
        for t in v2:
            kinds |= set(generator.ground_truth(t["task_id"])["mistake_kinds"])
            assert t["task_set_version"] == V2
        assert kinds == set(generator.ISSUE_KINDS)


def test_v2_task_ids_never_collide_with_v1_and_private_ids_carry_no_seed():
    v1_ids = {t["task_id"] for t in generator.generate("v1", 0)}
    v2_ids = {t["task_id"] for t in generator.generate(V2, 0)}
    assert not v1_ids & v2_ids
    priv = [t["task_id"] for t in generator.generate(V2, TEST_PRIVATE_SEED, split="private")]
    assert all(str(TEST_PRIVATE_SEED) not in tid and tid.endswith("-private") for tid in priv)


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (ARENA_DIR / "task_sets" / "v1" / "_ground_truth.json").is_file(),
                    reason="the committed v1 _ground_truth.json is not in the public mirror -- NOT verified here")
def test_v1_committed_gold_still_regenerates_byte_for_byte():
    committed = (ARENA_DIR / "task_sets" / "v1" / "_ground_truth.json").read_text(encoding="utf-8")
    regen = {env["task_id"]: {"envelope": env, "ground_truth": generator.ground_truth(env["task_id"])}
             for env in generator.generate("v1", 0, split="revealed")}
    assert json.dumps(regen, indent=2, sort_keys=True) == committed


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (ARENA_DIR / "task_sets" / "v2" / "_ground_truth.json").is_file(),
                    reason="the committed v2 _ground_truth.json is not in the public mirror -- NOT verified here")
def test_v2_committed_gold_is_the_revealed_split_only_and_regenerates():
    path = ARENA_DIR / "task_sets" / V2 / "_ground_truth.json"
    committed = path.read_text(encoding="utf-8")
    regen = {env["task_id"]: {"envelope": env, "ground_truth": generator.ground_truth(env["task_id"])}
             for env in generator.generate(V2, 0, split="revealed")}
    assert json.dumps(regen, indent=2, sort_keys=True) == committed
    assert all(v["envelope"]["split"] == "revealed" for v in json.loads(committed).values())


def test_every_v2_gold_kind_is_in_the_output_schema_and_the_v3_prompt():
    schema = json.loads((ARENA_DIR / "schemas" / "output.schema.json").read_text(encoding="utf-8"))
    enum = set(schema["properties"]["records"]["items"]["properties"]["issue_kind"]["enum"]) - {None}
    prompt = PROMPT_V3.read_text(encoding="utf-8")
    kinds = {g["issue_kind"] for _, gold in _tasks() for g in gold["references"] if g["flagged"]}
    assert kinds == set(generator.ISSUE_KINDS) <= enum
    assert all(k in prompt for k in kinds)
    # The prompt's examples of a VALID unusual DOI must be one the v2 catalog shows clean.
    assert "10.1016/S0079-7421(08)60452-1" in prompt
    assert "(SICI)1522-2594" not in prompt  # v1's example DOI does not resolve
