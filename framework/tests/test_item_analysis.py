"""item_analysis must not let a blank disposition or skipped answers pass (consult 2026-11-08, Sol 6.1)."""
from framework import item_analysis as ia
import pytest

from framework.publish import IN_PUBLIC_MIRROR
from pathlib import Path


def test_a_null_or_partial_disposition_is_not_a_review():
    assert not ia.valid_disposition(None)
    assert not ia.valid_disposition({"verdict": "key_correct"})
    assert not ia.valid_disposition({"verdict": "fine", "by": "x", "date": "2026-11-08", "note": "n"})
    assert not ia.valid_disposition({"verdict": "key_correct", "by": " ", "date": "2026-11-08", "note": "n"})
    assert ia.valid_disposition({"verdict": "miskeyed", "by": "owner", "date": "2026-11-08", "note": "listwise = complete cases"})


def test_skipped_items_are_counted_not_ignored(monkeypatch):
    """Five players answer a task but omit every unit: the items must surface as low coverage."""
    from framework import validity
    fx = validity.load("sprite-plausibility-v1")
    tid = fx.envs[0]["task_id"]
    monkeypatch.setattr(ia, "stored_outputs", lambda a, ts: {tid: {f"p{i}": {"records": []} for i in range(5)}})
    r = ia.analyse("sprite-plausibility-v1")
    assert r["low_coverage"], "five empty answers produced no low-coverage item - skipped answers are ignored"
    assert all(i["item"].startswith(tid) for i in r["low_coverage"])
    assert r["unreviewed"], "a low-coverage item needs a disposition like a disputed one"


# 2026-11-08: the first QA run of item analysis found 14 disputed items in three Phase 2 arenas
# whose keys already carry open defect items. "Under review" is a declared state (like
# PROBE_PENDING): it needs an open debt id and evidence, it is printed as under review, and it
# never counts as checked.
def test_under_review_needs_a_debt_id_and_evidence():
    base = {"verdict": "under_review", "by": "session 5c0867ef", "date": "2026-11-08", "note": "audit d-f51adc"}
    assert not ia.valid_disposition(base)                       # no debt id
    assert not ia.valid_disposition({**base, "debt": "later"})  # not a debt id
    assert ia.valid_disposition({**base, "debt": "d-f07bc8"})
    assert not ia.valid_disposition({**base, "debt": "d-f07bc8", "note": " "})


def test_an_item_under_review_is_reported_as_such_and_never_as_checked(monkeypatch, tmp_path, capsys):
    from framework import validity
    fx = validity.load("sprite-plausibility-v1")
    env = fx.envs[0]
    tid = env["task_id"]
    key = fx.probe.gold_units(fx.gold[tid])
    uid, label = next(iter(key.items()))
    wrong = {"records": [{"stat_id": u, "flagged": (not l) if u == uid else l} for u, l in key.items()]}
    monkeypatch.setattr(ia, "stored_outputs", lambda a, ts: {tid: {f"p{i}": wrong for i in range(6)}})
    review = tmp_path / "sprite-plausibility-v1"
    review.mkdir()
    (review / "item_review.yaml").write_text(
        f"task_set: {fx.task_set}\nitems:\n  '{tid}::{uid}': {{verdict: under_review, debt: d-f07bc8, "
        "by: test, date: '2026-11-08', note: disputed by every player}\n", encoding="utf-8")
    monkeypatch.setattr(ia, "_review_path", lambda a: review / "item_review.yaml")
    r = ia.analyse("sprite-plausibility-v1")
    assert [i["item"] for i in r["disputed"]] == [f"{tid}::{uid}"]
    assert r["unreviewed"] == [] and r["under_review"] == {f"{tid}::{uid}": "d-f07bc8"}
    assert r["miskeyed"] == []
    monkeypatch.setattr(ia.validity, "probe_arenas", lambda: ["sprite-plausibility-v1"])
    assert ia.main(["sprite-plausibility-v1"]) == 0
    out = capsys.readouterr().out
    assert "1 under review" in out and "UNDER REVIEW d-f07bc8" in out


def test_every_under_review_debt_is_an_open_item_in_todo():
    import re
    import yaml
    from framework.export_kaggle import repo_root
    todo = repo_root() / "TODO.md"
    if not todo.is_file():
        import pytest
        pytest.skip("TODO.md is not published")
    text = todo.read_text(encoding="utf-8")
    open_ids = set(re.findall(r"^- \[ \] .*\^(d-[0-9a-f]{6})", text, flags=re.M))
    cited = {}
    for f in (repo_root() / "arenas").glob("*/item_review.yaml"):
        for k, v in ((yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("items") or {}).items():
            if isinstance(v, dict) and v.get("verdict") == "under_review":
                cited[f"{f.parent.name}:{k}"] = v.get("debt")
    closed = {k: d for k, d in cited.items() if d not in open_ids}
    assert not closed, f"under_review items cite debt that is not open in TODO.md: {closed}"


def test_a_miskeyed_item_passes_only_once_a_later_listed_task_set_fixes_it():
    """QA rule: a `miskeyed` verdict fails until the key is fixed in a new task set
    (d-a6994c, 2026-11-12). `fixed_in` must name a LATER version that arena.yaml lists."""
    from framework import item_analysis as ia
    rc = "reporting-completeness-v1"  # lists v1 and v2
    ruling = {"verdict": "miskeyed", "by": "t", "date": "2026-11-12", "note": "n"}
    assert not ia._fixed_in_later_set(rc, "v1", ruling)
    assert not ia._fixed_in_later_set(rc, "v1", {**ruling, "fixed_in": "v9"})  # not minted
    assert not ia._fixed_in_later_set(rc, "v2", {**ruling, "fixed_in": "v2"})  # not later
    assert not ia._fixed_in_later_set(rc, "v1", {**ruling, "fixed_in": "v1"})
    assert ia._fixed_in_later_set(rc, "v1", {**ruling, "fixed_in": "v2"})


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not (Path(__file__).resolve().parents[2] / "arenas" / "reporting-completeness-v1" / "runs").is_dir(),
                    reason="the arena's run records (runs/) is not in the public mirror -- NOT verified here")
def test_the_reporting_completeness_ruling_is_counted_as_fixed_not_dropped():
    from framework import item_analysis as ia
    r = ia.analyse("reporting-completeness-v1")
    assert r["miskeyed"] == []
    assert r["miskeyed_fixed"] == {"rc-t4-0-s0::missing_effect_size": "v2"}


def test_fixed_in_must_name_a_minted_set_not_just_a_listed_name(tmp_path, monkeypatch):
    """Consult 2026-11-12 #8: a listed version name alone closed the gate."""
    from framework import item_analysis as ia
    (tmp_path / "toy-v1").mkdir()
    (tmp_path / "toy-v1" / "arena.yaml").write_text(
        "task_set_versions:\n  - {version: v1, generator_fingerprint: 'sha256:aa'}\n  - {version: v2}\n",
        encoding="utf-8")
    monkeypatch.setattr(ia, "arenas_root", lambda: tmp_path)
    ruling = {"verdict": "miskeyed", "by": "t", "date": "2026-11-12", "note": "n", "fixed_in": "v2"}
    assert not ia._fixed_in_later_set("toy-v1", "v1", ruling)
