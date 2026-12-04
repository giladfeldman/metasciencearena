"""Task set v3 (2026-11-28): registry-checked predatory twins and long-named clean venues.

Mechanism (d-d13661, class): a value the generator INVENTS as a defect coincides with a real
record, so the key calls a correct reference wrong. Members checked against registries on
2026-11-28 (scratch check, reported in the CHANGELOG v3 entry), each with a control that came
out the other way:
  predatory_venue names     -> 1 of v2's 2 is a real journal (OpenAlex + Crossref)   FIXED here
  invalid_doi corruptions   -> 0 of every corruption the generator can draw resolves (doi.org)
  metadata_mismatch year    -> 0 shifted years equal a registry date of the work (Crossref)
  metadata_mismatch author  -> 0 substituted first authors are authors of the work (Crossref)
  tortured_title            -> 1 of 3 ("Profound learning") is also a real, unrelated title:
                               the reference is still wrong at its DOI; a kind ambiguity only
Second mechanism (floor card): a surface feature of the venue (its length) separated the
predatory twin from clean venues, because there were two twins and one was the only
79-character venue.

Every v2 check (tests/test_task_set_v2.py) reruns here on v3 through a second copy of that
module, pointed at the v3 catalogs and key; the private split is drawn from throwaway seeds,
never the secret one.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from framework.publish import IN_PUBLIC_MIRROR
from framework.tests._withheld import withheld

ARENA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
V3 = "v3"
CAT = ARENA_DIR / "catalogs"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t2 = _load_module("_ri_v2_tests_rerun_on_v3", ARENA_DIR / "tests" / "test_task_set_v2.py")
generator = t2.generator
t2.V2 = V3
t2.CATALOG_V2 = CAT / "references_v3.yaml"
t2.CONTROLS_V2 = CAT / "clean_controls_v3.yaml"
t2.CROSSREF_V2 = CAT / "crossref_v3.json"
_v2_tasks = t2._tasks
t2._tasks = lambda version=V3: _v2_tasks(version)

REUSED = sorted(n for n in dir(t2) if n.startswith("test_"))


def _call(name, *args):
    fn = getattr(t2, name)
    marks = getattr(fn, "pytestmark", [])
    params = [m for m in marks if m.name == "parametrize"]
    if params:
        argname, values = params[0].args[0], params[0].args[1]
        for v in values:
            fn(**{argname: v})
    else:
        fn()


#: The reused v2 checks that read a file the public mirror withholds, and that file AS
#: RE-POINTED AT v3 by the patches above. Each skips in the mirror naming its own file;
#: every other reused check runs there too (until 2026-12-04 all of them skipped on
#: crossref_v3.json alone, d-58aa5a).
NEEDS = {
    "test_every_v2_catalog_record_matches_its_crossref_record": CAT / "crossref_v3.json",
    "test_every_clean_rendered_reference_is_a_verified_catalog_record": CAT / "crossref_v3.json",
    "test_every_known_replication_is_called_a_replication_by_its_own_record": CAT / "crossref_v3.json",
    "test_v1_committed_gold_still_regenerates_byte_for_byte": ARENA_DIR / "task_sets" / "v1" / "_ground_truth.json",
    "test_v2_committed_gold_is_the_revealed_split_only_and_regenerates": ARENA_DIR / "task_sets" / V3 / "_ground_truth.json",
}


@pytest.mark.parametrize("name", REUSED)
def test_v2_check_holds_on_v3(name):
    if name in NEEDS:
        withheld(NEEDS[name])
    _call(name)


def test_every_reused_check_that_needs_a_withheld_file_is_in_NEEDS():
    """A v2 check marked "not in the public mirror" must be gated here too, or it errors there."""
    marked = {n for n in REUSED
              if any(m.name == "skipif" and "public mirror" in str(m.kwargs.get("reason", ""))
                     for m in getattr(getattr(t2, n), "pytestmark", []))}
    assert marked, "control: no reused v2 check carries a mirror skip - the scan is broken"
    assert marked <= set(NEEDS), sorted(marked - set(NEEDS))


def test_the_v2_checks_were_found():
    assert len(REUSED) >= 15, REUSED


# ------------------------------------------------------------------ the invented-value class

def _registry():
    return json.loads((CAT / "venue_registry_v3.json").read_text(encoding="utf-8"))


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (CAT / "venue_registry_v3.json").is_file(),
                    reason="catalogs/venue_registry_v3.json is not in the public mirror -- NOT verified here")
def test_every_invented_predatory_venue_names_no_registered_journal():
    """Two-sided: the record holds exactly the catalog's invented names, none found in either
    registry, and every real venue used as a control WAS found by the same lookup."""
    cat = yaml.safe_load((CAT / "references_v3.yaml").read_text(encoding="utf-8"))
    names = {e["predatory_venue"] for e in cat if e.get("predatory_venue")}
    reg = _registry()
    assert {r["name"] for r in reg["invented"]} == names
    assert not [r["name"] for r in reg["invented"] if r["found"] or r["openalex"] or r["crossref"]]
    assert reg["controls"] and all(c["found"] for c in reg["controls"])
    assert {c["venue"] for c in reg["controls"]} == {e["venue"] for e in cat if e.get("predatory_venue")}


def test_the_real_journal_v2_called_predatory_is_gone():
    v2 = (CAT / "references_v2.yaml").read_text(encoding="utf-8")
    v3 = yaml.safe_load((CAT / "references_v3.yaml").read_text(encoding="utf-8"))
    real = "Global Journal of Medical Sciences and Clinical Research"
    assert real in v2  # control: v2 did name it
    assert real not in json.dumps(v3)
    for env, _ in t2._tasks():
        assert real not in json.dumps(env["input"])


def _venue_rows(version):
    rows = []
    for split, seeds in (("revealed", (0,)), ("private", (1001, 1002, 1003, 1004, 2001, 2002, 2003))):
        for seed in seeds:
            for env in generator.generate(version, seed, split=split):
                gold = {g["reference_id"]: g["issue_kind"] for g in generator.ground_truth(env["task_id"])["references"]}
                for r in env["input"]["references"]:
                    rows.append((len(r["venue"]), gold[r["reference_id"]] == "predatory_source", r["venue"]))
    return rows


def _best_length_rule_f1(rows):
    pos = sum(p for _, p, _ in rows)
    best = 0.0
    for c in sorted({n for n, _, _ in rows}):
        tp = sum(1 for n, p, _ in rows if n >= c and p)
        fp = sum(1 for n, p, _ in rows if n >= c and not p)
        best = max(best, 2 * tp / (2 * tp + fp + pos - tp) if tp else 0.0)
    return best


def test_venue_length_no_longer_finds_the_predatory_twin():
    """Measured 2026-11-28: the best 'venue length >= c' rule reaches predatory F1 0.545 on v2
    (12 hits, 0 false alarms: the one 79-character twin) and 0.378 on v3."""
    v2, v3 = _best_length_rule_f1(_venue_rows("v2")), _best_length_rule_f1(_venue_rows(V3))
    assert v2 > 0.5, v2  # control: the cue was there
    assert v3 < 0.45, v3


def test_predatory_twins_are_many_and_clean_look_alikes_share_their_naming():
    cat = yaml.safe_load((CAT / "references_v3.yaml").read_text(encoding="utf-8"))
    ctl = yaml.safe_load((CAT / "clean_controls_v3.yaml").read_text(encoding="utf-8"))
    preds = [e["predatory_venue"] for e in cat if e.get("predatory_venue")]
    assert len(set(preds)) >= 10
    lengths = sorted(len(p) for p in preds)
    assert lengths[0] <= 45 and lengths[-1] >= 75, lengths
    legit = [c["venue"] for c in ctl["obscure_venue"]]
    assert sum(v.startswith("International Journal of") for v in legit) >= 2, legit
    assert max(len(v) for v in legit) >= 60, legit
    rendered = {r[2] for r in _venue_rows(V3) if r[1]}
    assert len(rendered) >= 8, rendered  # the generator actually draws them


# ------------------------------------------------------------------ versioning and the key

def test_the_reference_answer_scores_one_on_every_revealed_v3_task():
    from framework import validity
    fx = validity.load("reference-integrity-v1", V3)
    s = fx.run(lambda e, g: fx.probe.oracle(e, g))
    assert len(s) == 25 and all(v == pytest.approx(1.0) for v in s.values()), s


def test_v1_and_v2_keys_are_untouched():
    for v in ("v1", "v2"):
        committed = withheld(ARENA_DIR / "task_sets" / v / "_ground_truth.json").read_text(encoding="utf-8")
        regen = {env["task_id"]: {"envelope": env, "ground_truth": generator.ground_truth(env["task_id"])}
                 for env in generator.generate(v, 0, split="revealed")}
        assert json.dumps(regen, indent=2, sort_keys=True) == committed, v


def test_v3_is_a_draft_on_the_v3_prompt():
    m = yaml.safe_load((ARENA_DIR / "arena.yaml").read_text(encoding="utf-8"))
    ent = {e["version"]: e for e in m["task_set_versions"]}
    assert ent["v3"]["status"] == "draft" and ent["v1"]["status"] == "current"
    assert ent["v3"]["prompt"] == "players/prompts/reference_integrity_v3.txt"


@pytest.mark.skipif(not (ARENA_DIR / "task_sets" / "v3" / ".private_seed").is_file(),
                    reason="task_sets/v3/.private_seed absent on this machine (a gitignored secret, "
                           "never mirrored): the fingerprint covers both splits")
def test_v3_fingerprint_matches():
    from framework import audit
    m = yaml.safe_load((ARENA_DIR / "arena.yaml").read_text(encoding="utf-8"))
    want = {e["version"]: e for e in m["task_set_versions"]}["v3"]["generator_fingerprint"]
    fp, n = audit.generator_fingerprint(ARENA_DIR, "v3")
    assert (fp, n) == (want, 50)


# ------------------------------------------------------------------ the bar metrics see v3

def _v3_control_dois():
    looks = yaml.safe_load((CAT / "clean_controls_v3.yaml").read_text(encoding="utf-8"))
    refs = yaml.safe_load((CAT / "references_v3.yaml").read_text(encoding="utf-8"))
    d = {e["doi"].lower() for pool in looks.values() for e in pool if e.get("doi")}
    d |= {e["known_replication"]["doi"].lower() for e in refs
          if isinstance(e.get("known_replication"), dict) and e["known_replication"].get("doi")}
    return d


def test_bar_metrics_count_every_v3_control():
    """bar_metrics.control_left_unflagged must know the v3 clean look-alikes (the four long-named
    venues among them): its denominator is every clean control the v3 task lists."""
    bm = _load_module("_ri_bar_metrics_v3", ARENA_DIR / "bar_metrics.py")
    want_dois = _v3_control_dois()
    n_bm = n_want = 0
    looks = yaml.safe_load((CAT / "clean_controls_v3.yaml").read_text(encoding="utf-8"))
    looks_v2 = yaml.safe_load((CAT / "clean_controls_v2.yaml").read_text(encoding="utf-8"))
    new_venues = ({e["doi"].lower() for e in looks["obscure_venue"]}
                  - {e["doi"].lower() for e in looks_v2["obscure_venue"]})
    assert len(new_venues) == 4, new_venues
    rendered_new = 0
    for env, gold in t2._tasks():
        clean = {g["reference_id"] for g in gold["references"] if not g["flagged"]}
        n_want += sum(1 for r in env["input"]["references"]
                      if r["reference_id"] in clean and str(r.get("doi") or "").lower() in want_dois)
        rendered_new += sum(1 for r in env["input"]["references"] if str(r.get("doi") or "").lower() in new_venues)
        rec = {"score": {"primary": 0.0, "breakdown": {}}, "output": {"records": []}}
        got = bm.control_left_unflagged(rec, env, gold)
        n_bm += got[1] if got else 0
    assert n_want > 0
    assert rendered_new > 0  # the new venues are actually drawn
    assert n_bm == n_want, (n_bm, n_want, rendered_new)


# ------------------------------------------------------------------ named checks the v3 bars cite
# framework/pass_bars.py binds an instrument bar to a top-level test function; these name the
# v2 checks the v3 bars reuse (each also runs above, inside test_v2_check_holds_on_v3).

def test_no_surface_cue_on_v3():
    _call("test_a_surface_cue_classifier_cannot_beat_chance_on_v2")


def test_reference_ids_are_opaque_on_v3():
    _call("test_reference_ids_are_opaque")


def test_replications_listed_on_v3():
    _call("test_every_listed_original_has_its_replication_unless_keyed_replication_uncited")


def test_catalog_matches_crossref_on_v3():
    withheld(CAT / "crossref_v3.json")
    _call("test_every_v2_catalog_record_matches_its_crossref_record")
