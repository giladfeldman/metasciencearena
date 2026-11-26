"""Standing scoring-validity checks for every arena with a validity probe (d-666590).

See framework/validity.py for what a probe declares. Four checks per arena:
oracle = 1.0, prompt-literal player agrees with the key, equivalent answers score
equal, each corruption lowers the score. A check failing because of a logged defect
is listed in the probe's KNOWN_DEFECTS and runs as xfail(strict): when the defect
is fixed the test fails until the entry is removed, so the list cannot go stale.
"""
from __future__ import annotations

import functools
import json

import pytest

from framework import validity

ARENAS = validity.probe_arenas()


@functools.lru_cache(maxsize=None)
def _fixture(arena_id: str) -> validity.ArenaFixture:
    return validity.load(arena_id)


def _known(request, arena_id: str, check: str) -> None:
    probe = _fixture(arena_id).probe
    debt = getattr(probe, "KNOWN_DEFECTS", {}).get(check) or getattr(probe, "DISCLOSED_LIMITS", {}).get(check)
    if debt:
        request.node.add_marker(pytest.mark.xfail(strict=True, reason=f"known defect {debt}"))


def _cases(kind: str):
    out = []
    for a in ARENAS:
        names = list(getattr(validity._load_probe(validity.arenas_root() / a), kind, {}) or {})
        out += [(a, n) for n in names]
    return out


def test_at_least_one_arena_has_a_probe():
    assert ARENAS, "no arena declares validity_probe.py - the discovery is broken"


@pytest.mark.parametrize("arena_id", ARENAS)
def test_oracle_scores_one_on_every_task(request, arena_id):
    _known(request, arena_id, "oracle")
    s = _fixture(arena_id).oracle_scores()
    low = {t: round(v, 4) for t, v in s.items() if v < 1.0 - 1e-9}
    assert s and not low, f"{len(low)}/{len(s)} tasks below 1.0 for a perfect answer: {dict(list(low.items())[:5])}"


@pytest.mark.parametrize("arena_id", [a for a in ARENAS if hasattr(validity._load_probe(validity.arenas_root() / a), "literal")])
def test_prompt_literal_player_agrees_with_the_key(request, arena_id):
    _known(request, arena_id, "literal")
    fx = _fixture(arena_id)
    s = fx.run(lambda e, g: fx.probe.literal(e))
    low = {t: round(v, 4) for t, v in s.items() if v < 1.0 - 1e-9}
    assert not low, (f"a player following the prompt's rules exactly loses credit on {len(low)}/{len(s)} "
                     f"tasks (mean {validity.mean(s):.4f}): the prompt and the key disagree: {dict(list(low.items())[:5])}")


@pytest.mark.parametrize("arena_id", [a for a in ARENAS if hasattr(validity._load_probe(validity.arenas_root() / a), "reference")])
def test_independent_reference_agrees_with_the_key(request, arena_id):
    """An independent method (not the prompt, not the generator's code) reaches the key."""
    _known(request, arena_id, "reference")
    fx = _fixture(arena_id)
    s = fx.run(lambda e, g: fx.probe.reference(e))
    low = {t: round(v, 4) for t, v in s.items() if v < 1.0 - 1e-9}
    assert not low, f"the independent reference disagrees with the key on {len(low)}/{len(s)} tasks: {dict(list(low.items())[:5])}"


#: Other PUBLIC draws of the revealed split (never the private seed or split). One seed
#: hid three wrong keys found 2026-11-08: GRIM exact-half rounding (4 tasks over 25
#: seeds), a p-curve set keyed evidential with right_skew_p = .057 (seed 23), and z-curve
#: tier-4 sets with real right skew keyed "no evidential value" (27% of draws).
EXTRA_SEEDS = tuple(range(1, 26))


@pytest.mark.parametrize("arena_id", ARENAS)
def test_the_key_holds_on_other_public_seeds(request, arena_id):
    probe = _fixture(arena_id).probe
    why = getattr(probe, "MULTI_SEED", True)
    if why is not True:
        pytest.skip(str(why))
    _known(request, arena_id, "multiseed")
    bad = []
    for seed in EXTRA_SEEDS:
        fx = validity.load(arena_id, seed=seed)
        bad += [(seed, t, "oracle") for t, v in fx.oracle_scores().items() if v < 1.0 - 1e-9]
        for name in ("literal", "reference"):
            fn = getattr(probe, name, None)
            if fn:
                bad += [(seed, t, name) for t, v in fx.run(lambda e, g: fn(e)).items() if v < 1.0 - 1e-9]
        ceiling = getattr(probe, "WRONG_CEILING", 0.1)
        for name, fn in (getattr(probe, "WRONG", {}) or {}).items():
            if f"wrong:{name}" in (getattr(probe, "KNOWN_DEFECTS", {}) or {}):
                continue  # its own strict-xfail test carries it (2026-11-11)
            res = fx.run(fx.rewritten(fn))
            # A rewrite that answers no task scores nothing and so "passes" (Sol 6.1, 2026-11-08).
            assert res, f"{arena_id} seed {seed}: WRONG case {name!r} produced no answer"
            cap = (getattr(probe, "WRONG_CEILINGS", {}) or {}).get(name, ceiling)
            bad += [(seed, t, f"wrong:{name}") for t, v in res.items() if v > cap]
    assert not bad, f"{len(bad)} failures over {len(EXTRA_SEEDS)} public seeds: {bad[:8]}"


@pytest.mark.parametrize("arena_id,name", _cases("EQUIVALENT"))
def test_equivalent_answer_scores_the_same(request, arena_id, name):
    _known(request, arena_id, f"equivalent:{name}")
    fx = _fixture(arena_id)
    base = fx.oracle_scores()
    s = fx.run(fx.rewritten(fx.probe.EQUIVALENT[name]))
    assert s, f"{name}: touched no task - the rewrite is broken"
    diff = {t: (round(base[t], 4), round(v, 4)) for t, v in s.items() if abs(v - base[t]) > 1e-9}
    assert not diff, f"{name}: {len(diff)}/{len(s)} tasks score differently (oracle, rewrite): {dict(list(diff.items())[:5])}"


@pytest.mark.parametrize("arena_id,name", _cases("CORRUPTIONS"))
def test_corruption_lowers_the_score(request, arena_id, name):
    _known(request, arena_id, f"corruption:{name}")
    fx = _fixture(arena_id)
    base = fx.oracle_scores()
    s = fx.run(fx.rewritten(fx.probe.CORRUPTIONS[name]))
    assert s, f"{name}: touched no task - the corruption is broken"
    assert validity.mean(s) < validity.mean({t: base[t] for t in s}) - 1e-9, (
        f"{name}: corrupting this field left the mean at {validity.mean(s):.4f} - the scorer does not grade it")


@pytest.mark.parametrize("arena_id,name", _cases("WRONG"))
def test_wrong_answer_earns_no_credit(request, arena_id, name):
    """An answer that is wrong on the merits must score at most the probe's WRONG_CEILING on every task."""
    _known(request, arena_id, f"wrong:{name}")
    fx = _fixture(arena_id)
    ceiling = (getattr(fx.probe, "WRONG_CEILINGS", {}) or {}).get(
        name, getattr(fx.probe, "WRONG_CEILING", 0.1))
    s = fx.run(fx.rewritten(fx.probe.WRONG[name]))
    assert s, f"{name}: touched no task - the rewrite is broken"
    over = {t: round(v, 4) for t, v in s.items() if v > ceiling + 1e-9}
    assert not over, (f"{name}: a wrong answer scores above {ceiling} on {len(over)}/{len(s)} tasks "
                      f"(mean {validity.mean(s):.4f}): {dict(list(over.items())[:5])}")


@pytest.mark.parametrize("arena_id", ARENAS)
def test_every_ungraded_answer_field_is_declared(arena_id):
    """A field the prompt asks for that never moves the score is a promise the score
    does not keep, unless the probe says why (2026-11-08: found the z-curve EDR, the
    span text of two flag arenas, the transparency statements and URLs, and the
    prereg-deviation summaries). A declared field that IS graded is stale."""
    fx = _fixture(arena_id)
    found = validity.ungraded_paths(fx)
    declared = set(getattr(fx.probe, "UNGRADED", {}) or {})
    assert not (found - declared), f"ungraded and undeclared: {sorted(found - declared)}"
    assert not (declared - found), f"declared UNGRADED but the score does read them: {sorted(declared - found)}"


#: The arenas submitted to Kaggle Benchmarks (Phase 1, owner decision 2026-11-08).
KAGGLE_ARENAS = ("grim-consistency-v1", "sprite-plausibility-v1", "p-curve-v1", "zcurve-evidential-v1",
                 "effect-size-conversion-v1", "power-reporting-v1", "publication-bias-v1")
TRIVIAL_CEILING = 0.6


@pytest.mark.parametrize("arena_id", KAGGLE_ARENAS)
def test_a_kaggle_arena_declares_trivial_strategies(arena_id):
    probe = validity._load_probe(validity.arenas_root() / arena_id)
    assert getattr(probe, "TRIVIAL", None), f"{arena_id} declares no TRIVIAL strategies"


@pytest.mark.parametrize("arena_id,name", _cases("TRIVIAL"))
def test_a_trivial_strategy_scores_far_below_a_real_answer(request, arena_id, name):
    """A strategy that never works the task must not look like skill (mean over tasks).
    This mean check would NOT have caught power-reporting v3, which paid "always yes"
    0.667 on each excerpt without a power analysis but 0.40 overall; the per-task WRONG
    case `detection_flipped` catches that."""
    _known(request, arena_id, f"trivial:{name}")
    fx = _fixture(arena_id)
    ceiling = getattr(fx.probe, "TRIVIAL_CEILING", TRIVIAL_CEILING)
    s = fx.run(lambda e, g: fx.probe.TRIVIAL[name](e))
    assert s, f"{name}: produced no answers"
    assert validity.mean(s) <= ceiling, f"{name}: a strategy that never works the task scores {validity.mean(s):.4f} > {ceiling}"


#: Published arenas that do not have a probe yet, each with the debt item that adds it.
#: The list may only shrink: an arena listed here that gains a probe fails the test.
PROBE_PENDING = {
    "citation-claim-fidelity-v1": "d-157de8",
    "i4r-repro-audit-synthetic-v1": "d-55e7e8",  # published from main 2026-11-08, after the probe sweep
}


def test_every_published_arena_has_a_probe_or_a_pending_entry():
    import json

    from framework.export_kaggle import repo_root
    published = set(json.loads((repo_root() / "contract" / "published_arenas.json").read_text(encoding="utf-8"))["arenas"])
    assert published, "published_arenas.json lists nothing - the read is broken"
    missing = sorted(published - set(ARENAS) - set(PROBE_PENDING))
    assert not missing, f"published arenas with no validity probe and no pending entry: {missing}"
    stale = sorted(set(PROBE_PENDING) & set(ARENAS))
    assert not stale, f"these arenas now have a probe; remove them from PROBE_PENDING: {stale}"


def test_every_pending_probe_cites_an_open_debt_item():
    """A pending entry is a promise; it must point at work that is still open. Two entries cited
    d-666590 for days after it was closed, so nothing tracked the missing probes (/ship review
    2026-11-12). Skips where TODO.md is absent (the public mirror ships without it)."""
    import re

    from framework.export_kaggle import repo_root
    todo = repo_root() / "TODO.md"
    if not todo.is_file():
        pytest.skip("no TODO.md in this checkout (public mirror)")
    text = todo.read_text(encoding="utf-8")
    open_ids = set(re.findall(r"^- \[ \] .*\^(d-[0-9a-f]{6})\b", text, flags=re.M))
    assert open_ids, "control: TODO.md parsed to no open items - the read is broken"
    closed = {a: d for a, d in PROBE_PENDING.items() if d not in open_ids}
    assert not closed, f"PROBE_PENDING cites debt items that are not open: {closed}"
    # Same class in the probes: an UNGRADED / KNOWN_DEFECTS / DISCLOSED_LIMITS entry citing a
    # closed item (zcurve cited d-ba7723 after it closed). Ids absent from TODO.md are archived
    # or foreign and not judged here.
    known = set(re.findall(r"\^(d-[0-9a-f]{6})\b", text))
    stale = []
    for probe in sorted(validity.arenas_root().glob("*/validity_probe.py")):
        for d in sorted(set(re.findall(r"[\"'](d-[0-9a-f]{6})[\"']", probe.read_text(encoding="utf-8")))):
            if d in known and d not in open_ids:
                stale.append((probe.parent.name, d))
    assert not stale, f"validity probes cite debt items that are closed: {stale}"


_PROBE_TABLES = {"EQUIVALENT", "CORRUPTIONS", "WRONG", "KNOWN_DEFECTS", "DISCLOSED_LIMITS",
                 "UNGRADED", "CUES", "TRIVIAL", "WRONG_CEILING", "WRONG_CEILINGS"}


@pytest.mark.parametrize("arena_id", ARENAS)
def test_no_probe_table_is_assigned_twice(arena_id):
    """A second `WRONG = {...}` silently replaces the first, so a probe case vanishes with
    no test failing (significance-language-v1, 2026-11-11 review: the new WRONG case dropped
    every_category_wrong_at_zero_confidence). Extend a table, never re-assign it."""
    import ast
    src = (validity.arenas_root() / arena_id / "validity_probe.py").read_text(encoding="utf-8")
    seen: dict[str, int] = {}
    for node in ast.parse(src).body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        for t in targets:
            if isinstance(t, ast.Name) and t.id in _PROBE_TABLES:
                seen[t.id] = seen.get(t.id, 0) + 1
    twice = sorted(n for n, k in seen.items() if k > 1)
    assert not twice, f"{arena_id}/validity_probe.py assigns {twice} more than once"


@pytest.mark.parametrize("arena_id", ARENAS)
def test_known_defects_name_real_checks(arena_id):
    probe = _fixture(arena_id).probe
    valid = {"oracle", "literal", "reference", "multiseed", "identifier_shortcut"} | {
        f"cue:{n}" for n in getattr(probe, "CUES", {})} | {f"equivalent:{n}" for n in getattr(probe, "EQUIVALENT", {})} | {
        f"corruption:{n}" for n in getattr(probe, "CORRUPTIONS", {})} | {
        f"wrong:{n}" for n in getattr(probe, "WRONG", {})} | {
        f"trivial:{n}" for n in getattr(probe, "TRIVIAL", {})}
    stale = set(getattr(probe, "KNOWN_DEFECTS", {})) - valid
    assert not stale, f"KNOWN_DEFECTS names checks that do not exist: {sorted(stale)}"
    # A disclosed limitation is a difficulty limit stated to readers (a cue or an identifier
    # that predicts the key), never a scoring error, and the arena README must name its debt.
    disclosed = getattr(probe, "DISCLOSED_LIMITS", {}) or {}
    wrong_kind = {c for c in disclosed if not (c.startswith("cue:") or c == "identifier_shortcut")}
    assert not wrong_kind, f"only cue/identifier checks may be DISCLOSED_LIMITS, not {sorted(wrong_kind)}"
    assert not set(disclosed) - valid, f"DISCLOSED_LIMITS names checks that do not exist: {sorted(set(disclosed) - valid)}"
    readme = (validity.arenas_root() / arena_id / "README.md").read_text(encoding="utf-8")
    undisclosed = {d for d in disclosed.values() if d not in readme}
    assert not undisclosed, f"{arena_id}: README does not disclose {sorted(undisclosed)}"
    assert all(str(v).startswith("d-") for v in getattr(probe, "KNOWN_DEFECTS", {}).values())


def test_kaggle_export_refuses_an_arena_with_known_defects():
    """Release gate (consult 2026-11-08): a missing probe or a known defect blocks the export."""
    from framework.export_kaggle import validity_gate
    # transparency-statements was the example until its v2 scorer (2026-11-11) cleared its defects.
    assert validity_gate("prereg-deviation-v1"), "an arena with known defects (d-611c85) must be refused"
    assert validity_gate("sprite-plausibility-v1") == [], "sprite v2 closed d-052fb3 and must pass"
    assert validity_gate("p-curve-v1") == [], "a disclosed limitation (p-curve's mean-p cue) does not block the export"
    assert validity_gate("citation-claim-fidelity-v1"), "an arena with no probe must be refused"
    clean = [a for a in ARENAS if not getattr(_fixture(a).probe, "KNOWN_DEFECTS", {})]
    for a in clean:
        assert validity_gate(a) == [], f"{a} has no known defect but the gate refuses it"


def test_kaggle_export_refuses_a_task_set_the_probe_does_not_cover():
    """A probe validates one task set (its TASK_SET, else the current one). The stats probe
    covers v7 while the arena's current set is v6 (2026-11-12): v6 was never probed, so its
    export must still be refused, and v7's must not be refused for lack of a probe."""
    from framework.export_kaggle import validity_gate
    v6 = validity_gate("stats-extraction-v1", "v6")
    assert v6 and "v7" in v6[0], v6
    assert validity_gate("stats-extraction-v1", "v7") == []
    assert validity_gate("sprite-plausibility-v1", "v2") == [], "control: a probe of the current set still passes"


def test_ungraded_paths_is_not_fooled_by_a_schema_rejection():
    """Sol 6.1 (tier-3 consult 2026-11-08): perturbing `kind` to "apriori_zz" broke the
    answer format, the format check zeroed it, and that read as "kind is graded". A scorer
    that ignores every schema-valid kind must be reported as not grading kind."""
    import dataclasses

    from jsonschema import Draft202012Validator

    from framework.discovery import load_arena, output_schema_path_for

    fx = validity.load("power-reporting-v1")
    schema = json.loads(output_schema_path_for(load_arena(validity.arenas_root() / fx.arena_id), fx.task_set)
                        .read_text(encoding="utf-8"))
    valid = Draft202012Validator(schema)
    real = fx.score

    def ignores_kind(env, g, text):
        try:
            a = json.loads(text)
        except ValueError:
            return real(env, g, text)
        if isinstance(a, dict) and valid.is_valid(a):
            a["kind"] = g.get("kind")
            text = json.dumps(a)
        return real(env, g, text)

    assert "kind" in validity.ungraded_paths(dataclasses.replace(fx, score=ignores_kind, _oracle_scores={}))


def _add_unrequested_keys(answer, env, gold):
    """A note beside the answer object and beside each record of a top-level list. Nested maps
    whose keys the prompt enumerates (power-reporting's `fields`) are left alone: there the
    prompt restricts the keys."""
    if not isinstance(answer, dict):
        return None
    for v in list(answer.values()):
        if isinstance(v, list):
            for rec in v:
                if isinstance(rec, dict):
                    rec["note"] = "unrequested key"
    answer["note"] = "unrequested key"
    return answer


@pytest.mark.parametrize("arena_id", ARENAS)
def test_an_unrequested_extra_key_does_not_zero_a_correct_answer(arena_id):
    """Sonnet 5.5 (tier-3 consult 2026-11-08, d-123688): `additionalProperties: false` zeroed an
    otherwise perfect answer that added a key the prompt never forbids. No prompt says "no other
    keys", so an extra key is ignored, never a format failure."""
    fx = _fixture(arena_id)
    oracle = fx.oracle_scores()
    extra = fx.run(fx.rewritten(_add_unrequested_keys))
    worse = {t: (oracle[t], extra.get(t)) for t in oracle if extra.get(t) != oracle[t]}
    assert not worse, f"{arena_id}: an extra key changed {len(worse)} task score(s), e.g. {list(worse.items())[:2]}"


def _multiseed(arena_id: str) -> bool:
    try:
        validity.load(arena_id, seed=1)
        return True
    except KeyError:      # key computed outside the generator for seed 0 only (publication-bias R gold)
        return False


@pytest.mark.parametrize("arena_id", ARENAS)
def test_input_identifiers_do_not_predict_the_answer(request, arena_id):
    """Sol 6.1 (tier-3 consult 2026-11-08, d-46af57): z-curve's study_set_id named the tier and
    the tier fixed the label, so reading the id alone scored 1.0. Copying the answer of a task
    with the same identifiers from other public draws must score no better than a strategy
    that never works the task."""
    _known(request, arena_id, "identifier_shortcut")
    if not _multiseed(arena_id):
        ids = {i for e in _fixture(arena_id).envs for i in validity.input_identifiers(e)}
        assert not ids, f"{arena_id}: one public draw only, and the input carries identifiers {sorted(ids)[:5]}"
        return
    r = validity.identifier_shortcut(arena_id)
    if not r["exercised"]:
        pytest.skip(f"{arena_id}: identifiers never repeat across public draws ({r['keys']} distinct sets, "
                    f"0/{r['n']} test tasks matched): the copying attack cannot run, so nothing is shown")
    ceiling = getattr(_fixture(arena_id).probe, "TRIVIAL_CEILING", TRIVIAL_CEILING)
    assert r["mean"] <= ceiling, (f"{arena_id}: copying by input identifiers scores {r['mean']:.3f} > {ceiling} "
                                  f"({r['matched']}/{r['n']} matched, {r['keys']} distinct identifier sets)")


CUE_CEILING = 0.75


@pytest.mark.parametrize("arena_id,name", _cases("CUES"))
def test_a_single_cue_does_not_solve_the_arena(request, arena_id, name):
    """Sonnet 5.5 (tier-3 consult 2026-11-08): "what is the cheapest program that earns 0.9?"
    p-curve's mean-p cue matched the key on 99.4% of public draws (a JSON crash had read as 91%)."""
    _known(request, arena_id, f"cue:{name}")
    ceiling = getattr(_fixture(arena_id).probe, "CUE_CEILING", CUE_CEILING)
    m = validity.cue_mean(arena_id, name, seeds=range(0, 26) if _multiseed(arena_id) else (0,))
    assert m <= ceiling, f"{arena_id} {name}: one cue scores {m:.3f} > {ceiling}"
