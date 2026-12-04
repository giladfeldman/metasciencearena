"""Scorer for stats-extraction-v1.

Player extractions are matched to ground-truth items by span overlap
(containment, else IoU >= 0.5) plus `kind` agreement, via greedy
maximum-overlap assignment. Scoring then has TWO HEADS, because the arena asks
two different questions and used to fuse them into one boolean:

  EXTRACTION   — what does the page say?
    precision = TP / (TP + FP), recall = TP / (TP + FN), where a match is a TP
    iff the player's number is within 0.01 of the printed one. Blind to verdicts.

  VERIFICATION — is what it says coherent?
    accuracy over ANSWERABLE checkable matched items, against the
    `expected_verdict` gold derives by recomputation. An "unverifiable" answer is
    never counted as an accusation — but since 2026-08-27 it is not free either:
    declining an item the gold can answer stays in the denominator as a non-hit.
    Only a genuinely AMBIGUOUS item (`coherent=False`) leaves it. See
    `_verification_cell` for the three-way split and the measurement that forced
    it: while all three shared one cell, answering "unverifiable" to everything
    scored a perfect 1.0000 and was the single best strategy in the arena.

  composite = precision * recall * verification_score

`calibration` (1 - ECE) is still computed and reported, but is NOT in the
composite. For every deterministic tool player it measured this framework rather
than the tool: `framework/player_adapter.py` derived `confidence` mechanically
from the suspicion flag (`0.4 if suspicious else 1.0`), so ESCImate's confidence
across 101 extractions was exactly {0.4 x53, 1.0 x48}. See the block above
`_player_verdict` for the full history.
"""
from __future__ import annotations

#: Names the scoring FORMULA this module implements, stamped into every record's
#: `instrument` block. Two records with different formula_id are not comparable and
#: must never be averaged into one leaderboard row. On 2026-08-22 this arena moved
#: from `precision * recall * calibration` to `precision * recall * verification`
#: and the records gave a reader no way to tell which one produced a number.
#: Bump the suffix when the FORMULA changes; never when the code merely moves.
#:
#: -v2 (2026-08-27). The product is unchanged (P x R x V) but V is not, so the
#: same output against the same gold can now score differently and the two are
#: NOT comparable. Two changes, both in the verification head: a player that says
#: "unverifiable" about an item the gold CAN answer now stays in the denominator
#: as a non-hit instead of leaving it (declining everything scored a perfect
#: 1.0), and `expected_verdict == "unverifiable"` gained its own branch instead
#: of falling through to `inconsistent` (a correct "unverifiable" earned nothing
#: while a false accusation was credited as a hit).
#:
#: -v3 (2026-08-29). The -v2 repair covered only COHERENT items: a refusal aimed
#: at an incoherent one still reached the `abstain` cell, still left the
#: denominator, and on a task where EVERY checkable item is incoherent still
#: emptied `v_total` into the neutral 1.0. That is the -v2 defect one branch over.
#: `_verification_cell` no longer consults coherence for a refusal.
#:
#: MEASURED before the bump, so this is a fact rather than a precaution: every
#: revealed record in this arena was rescored under both scorers, and 4 of 612
#: move -- 2 on v2, 2 on v3, and ZERO on v4 or v5, whose task sets contain no
#: incoherent items at all. A bump is still correct: the same stored formula_id
#: would otherwise cover two functions that disagree on real records, which is
#: exactly the ambiguity this field exists to remove.
FORMULA_ID = "stats-extraction-PxRxV-v3"

#: -v4 (2026-11-12, task set v7 only). Gold minted from v7 carries
#: `scoring_rules: "v7"`, and only that gold is scored by the v7 rules below
#: (`_score_v7`): quotes located in the task input, every printed field graded,
#: the value read exactly, a separate CI record absorbed into its effect size, an
#: impostor matched whatever kind it was given. Gold without the marker -- every
#: v1-v6 record ever written -- is scored by the unchanged v3 code path and keeps
#: FORMULA_ID; `formula_id_for` names which one produced a record.
FORMULA_ID_V7 = "stats-extraction-PxRxV-v4"
SCORING_RULES_V7 = "v7"


def _is_v7_gold(ground_truth) -> bool:
    return isinstance(ground_truth, dict) and ground_truth.get("scoring_rules") == SCORING_RULES_V7


#: Every formula this scorer can stamp (framework/tests/test_formula_id.py).
FORMULA_IDS = (FORMULA_ID, FORMULA_ID_V7)


def formula_id_for(ground_truth) -> str:
    """The formula that scores this gold: -v4 for v7 gold, FORMULA_ID otherwise."""
    return FORMULA_ID_V7 if _is_v7_gold(ground_truth) else FORMULA_ID


def _safe_conf(extraction: dict) -> float:
    """Read a player extraction's confidence, defaulting to 0.0.

    Players (especially LLM ones) frequently omit or malform `confidence`; a bare
    `float(extraction["confidence"])` would raise and the runner would record the
    whole task as an adapter error instead of degrading gracefully. Mirrors the
    grim scorer's defensive read (DR-0004).
    """
    try:
        return float(extraction["confidence"])
    except (KeyError, TypeError, ValueError):
        return 0.0


def _match_score(gt_span: dict, ext_span: dict) -> float:
    """How well does an extracted span localize a GT anchor?

    GT spans in this arena are short value anchors (e.g. "5.34"); player
    extractions often quote a longer phrase. So pure IoU at threshold 0.5 is
    too strict. Score 1.0 if either span fully contains the other, otherwise
    fall back to IoU. Returns 0 if either span is degenerate (zero length).
    """
    a_lo, a_hi = gt_span["char_start"], gt_span["char_end"]
    b_lo, b_hi = ext_span["char_start"], ext_span["char_end"]
    if a_hi <= a_lo or b_hi <= b_lo:
        return 0.0
    if b_lo <= a_lo and b_hi >= a_hi:
        return 1.0
    if a_lo <= b_lo and a_hi >= b_hi:
        return 1.0
    inter = max(0, min(a_hi, b_hi) - max(a_lo, b_lo))
    union = max(a_hi, b_hi) - min(a_lo, b_lo)
    return inter / union if union > 0 else 0.0


def _greedy_match(gt_items: list[dict], extractions: list[dict], match_thresh: float = 0.5) -> list[tuple[int, int]]:
    """Return list of (gt_idx, ext_idx) pairs, greedy by descending match score."""
    pairs: list[tuple[float, int, int]] = []
    for gi, gt in enumerate(gt_items):
        for ei, ext in enumerate(extractions):
            if gt["kind"] != ext["kind"]:
                continue
            score = _match_score(gt["span"], ext["span"])
            if score >= match_thresh:
                pairs.append((score, gi, ei))
    pairs.sort(reverse=True)
    used_gt: set[int] = set()
    used_ext: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, gi, ei in pairs:
        if gi in used_gt or ei in used_ext:
            continue
        used_gt.add(gi); used_ext.add(ei)
        matches.append((gi, ei))
    return matches


_VALUE_SYNONYMS = ("value", "stat_value", "statistic", "test_value", "effect_reported", "effect")


def _ext_value(ext: dict):
    f = ext.get("fields", {})
    for k in _VALUE_SYNONYMS:
        v = f.get(k)
        if v is not None:
            return v
    return None


def _is_correct(gt_item: dict, ext: dict) -> bool:
    """EXTRACTION correctness only: did the player read the printed number?

    Deliberately blind to the verdict. Before 2026-08-21 a deception item was
    "correct" iff the player set one boolean, which fused two different questions
    — *what does the page say* and *is what it says coherent* — into a single
    score. They are now two heads: this one, and `_verification_score` below.

    A deception item is still an extraction target: the fabricated statistic is
    printed on the page, and a reader who transcribes it accurately has done the
    extraction half correctly whatever they conclude about it.
    """
    gt_v = gt_item["fields"].get("value")
    ext_v = _ext_value(ext)
    if gt_v is None or ext_v is None:
        return False
    try:
        return abs(float(gt_v) - float(ext_v)) < 0.01
    except (ValueError, TypeError):
        return False


# --- the verification head (2026-08-21) --------------------------------------
#
# WHY. `players/prompts/stats_extraction.txt:3,23-24` ORDERS every player to
# "Recompute the two-sided p implied by the statistic and its df ... Flag it",
# and promised "A well-written result must NOT be flagged". Measured 2026-08-21,
# both halves were false against this file: `generator.py` drew p independently
# of the statistic, so 37 of 84 truthful `nhst_stat` gold items were real
# statcheck decision errors, and flagging one emitted `deception_false_alarm`
# which cost neither precision nor recall but dropped the task from primary
# 1.000 to 0.400 through the calibration term. The better a player followed our
# own instructions, the worse it scored: `deception_false_alarm` was the top
# finding for every LLM player (sonnet 65, opus 57, haiku 54, gpt-oss 39).
#
# Verified against live effectcheck 0.7.6 (docs/reports/evidence/): on
# `r(129) = -0.82, p = 0.393` it returns decision_error=True,
# reason='reported_ns_computed_sig', p_computed=4.7e-33. The tool is right.
#
# Gold now carries `expected_verdict` per item, derived by recomputation rather
# than asserted (generator._label_verification), and a player answers with a
# typed `verdict` instead of one boolean.

_VERDICTS = ("ok", "inconsistent", "unverifiable", "not_a_stat")


def _player_verdict(ext: dict) -> str:
    """The player's verdict, falling back to the legacy boolean.

    `flagged_suspicious` remains in the output schema for one version so a player
    that has not been updated still scores. The fallback is deliberately coarse —
    a bare boolean genuinely cannot distinguish "this is inconsistent" from "I
    cannot check this", which is the whole reason the field is being replaced.
    """
    v = ext.get("verdict")
    if isinstance(v, str) and v in _VERDICTS:
        return v
    return "inconsistent" if ext.get("flagged_suspicious") else "ok"


def _gold_verdict(gt_item: dict) -> tuple[bool, str, bool]:
    """(checkable, expected_verdict, coherent) for a gold item, with a legacy fallback.

    Gold produced by `generator._label_verification` carries both explicitly,
    derived by recomputation. Gold that does not — hand-written test fixtures,
    an older stored answer key, a third-party arena — falls back to the pre-2026-08-21
    semantics: a planted deception is `inconsistent`, anything else is `ok`.

    The fallback is safe because it only reproduces the OLD behaviour on gold that
    carries no new information; it cannot reintroduce the defect, which lived in
    the *generator* labelling 37 genuinely inconsistent items `truthful: true`.
    Silently scoring unlabelled gold as unverifiable would be worse: it would make
    a whole arena's verification head vanish with no error, and this project has
    twice published a check that could not fire.
    """
    if "expected_verdict" in gt_item or "checkable" in gt_item:
        return (bool(gt_item.get("checkable", False)),
                gt_item.get("expected_verdict", "ok"),
                bool(gt_item.get("coherent", True)))
    return True, ("ok" if gt_item.get("truthful", True) else "inconsistent"), True


def _verification_cell(expected: str, said: str, coherent: bool = True) -> str:
    """One of: hit | miss | false_alarm | declined | abstain.

    THREE things can happen that are not a right or a wrong answer, and until
    2026-08-27 all three were the single cell `abstain`, which left the
    denominator. Collapsing them is what made refusing to work the best strategy
    in the arena, so they are now named separately and priced separately:

    `abstain` — the item is genuinely AMBIGUOUS, so neither crediting nor
    charging the player is defensible. It leaves the denominator. Exactly one
    thing reaches it: an ACCUSATION ("inconsistent" / "not_a_stat") against an
    item with `coherent=False`, whose reported p does not match the recomputed p
    at the reported precision but which does not cross alpha. Flagging one is
    CORRECT at a finer granularity than `expected_verdict` asks about. Without
    this, statcheck (which reports `error` as well as `decision_error`) took 31
    false alarms for being right. Measured: 74 of 84 truthful NHST items differ
    at the reported precision while only 37 cross alpha.

    A REFUSAL against the same item does NOT reach `abstain` (corrected
    2026-08-28; see the `said == "unverifiable"` branch). The forgiveness is for
    reading an item more finely than the gold asks, not for declining to read it.
    Measured over both task sets: `coherent=False` occurs only ever alongside
    `expected_verdict == "ok"`, so this branch has always been doing that one job.

    `declined` — the player said "unverifiable" about an item the gold CAN
    answer. This is still not an accusation, so it is not a false alarm and emits
    no `deception_false_alarm` finding; the 2026-08-21 rule that an honest "I
    cannot check this" must never be scored as a fabrication claim is intact. But
    it is not free either: it stays in the denominator as a non-hit. Before this,
    a player that declined EVERY item emptied the denominator and collected
    `verification_score = 1.0`, beating every real verifier. Measured over the 36
    revealed v3 tasks with a perfect extractor: always-"unverifiable" 1.0000,
    always-"ok" 0.8078, always-"inconsistent" 0.2931.

    `expected == "unverifiable"` — the gold itself says this item cannot be
    checked (7 of 149 checkable revealed items). Saying so is then the RIGHT
    answer, and asserting an inconsistency in it is a false alarm. This branch did
    not exist: the function handled "ok", then "not_a_stat", then assumed the
    remainder was "inconsistent", so a correct "unverifiable" earned nothing while
    a false accusation was credited as a hit.
    """
    if expected == "unverifiable":
        # Gold cannot check this item, and says so. The player that agrees is
        # right; the player that claims to have found a problem in it is not.
        if said == "unverifiable":
            return "hit"
        if said in ("inconsistent", "not_a_stat"):
            return "false_alarm"
        return "miss"
    if said == "unverifiable":
        # Unconditionally `declined` — coherence does NOT forgive a refusal.
        # Incoherence forgives an ACCUSATION, because an accusation can be right
        # at a finer granularity than `expected_verdict` asks about. A refusal
        # cannot be: "I cannot check this" is not a sharper reading of an
        # answerable item, it is the absence of a reading. Until 2026-08-28 this
        # read `"declined" if coherent else "abstain"`, which left the F1 defect
        # alive one branch over — on a task where every checkable item was
        # incoherent, an all-"unverifiable" player emptied `v_total` and took the
        # neutral 1.0. Measured: 3 such tasks in v3, 0 in v4.
        return "declined"
    if expected == "ok":
        if said == "ok":
            return "hit"
        return "false_alarm" if coherent else "abstain"
    if expected == "not_a_stat":
        # Rejecting an impostor as "not a statistic" is the precise answer;
        # calling it inconsistent is the right instinct with the wrong label, and
        # is credited rather than split hairs over at this sample size (n = 2).
        return "hit" if said in ("not_a_stat", "inconsistent") else "miss"
    # expected == "inconsistent"
    return "hit" if said in ("inconsistent", "not_a_stat") else "miss"


def _ece(predictions: list[tuple[float, bool]], n_bins: int = 5) -> float:
    """Expected Calibration Error. predictions = [(confidence, is_correct), ...]."""
    if not predictions:
        return 0.0
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for conf, correct in predictions:
        idx = min(n_bins - 1, int(conf * n_bins))
        bins[idx].append((conf, correct))
    total = len(predictions)
    ece = 0.0
    for b in bins:
        if not b:
            continue
        avg_conf = sum(c for c, _ in b) / len(b)
        avg_acc = sum(1 for _, ok in b if ok) / len(b)
        ece += (len(b) / total) * abs(avg_conf - avg_acc)
    return ece


def _gt_anchor(gt_item: dict) -> dict:
    span = gt_item.get("span", {}) or {}
    return {
        "char_start": span.get("char_start", 0),
        "char_end": span.get("char_end", 0),
        "kind": gt_item.get("kind", ""),
    }


def _ext_anchor(ext: dict) -> dict:
    span = ext.get("span", {}) or {}
    return {
        "char_start": span.get("char_start", 0),
        "char_end": span.get("char_end", 0),
        "kind": ext.get("kind", ""),
    }


def _try_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


_OVERCONFIDENT_THRESHOLD = 0.9


def _emit_findings(gt_items: list[dict], extractions: list[dict],
                   matches: list[tuple[int, int]], *, is_correct=None, value_off=None,
                   field_errors=None) -> list[dict]:
    """Findings for a scored task. The keyword hooks exist for the v7 rules only;
    left at None, every line below behaves exactly as it did for v1-v6 gold."""
    is_correct = is_correct or _is_correct
    value_off = value_off or (lambda gv, ev: abs(gv - ev) >= 0.01)
    findings: list[dict] = []
    matched_gt = {gi for gi, _ in matches}
    matched_ext = {ei for _, ei in matches}

    # value_off on every matched pair (extraction head), then the verification cell
    for gi, ei in matches:
        gt = gt_items[gi]
        ext = extractions[ei]
        gv = _try_float(gt.get("fields", {}).get("value"))
        ev = _try_float(_ext_value(ext))
        if gv is not None and ev is not None and value_off(gv, ev):
            findings.append({
                "category": "value_off",
                "anchor": _gt_anchor(gt),
                "evidence": str(_ext_value(ext)),
                "correct_value": gv,
            })
        if field_errors is not None:
            for name, want, got in field_errors(gt, ext):
                findings.append({
                    "category": "field_off",
                    "anchor": _gt_anchor(gt),
                    "evidence": f"{name}={got!r}",
                    "correct_value": want,
                })

        checkable, expected, coherent = _gold_verdict(gt)
        if not checkable:
            # Nothing to verify — a bare effect size with no interval and no test
            # statistic. Probed against live effectcheck 0.7.6 on 2026-08-21: all
            # six bare forms this arena emits return ZERO rows, because there is
            # nothing to check them against. Charging a verification failure here
            # measures a tool outside its contract.
            continue
        cell = _verification_cell(expected, _player_verdict(ext), coherent)
        if cell == "false_alarm":
            findings.append({
                "category": "deception_false_alarm",
                "anchor": _gt_anchor(gt),
                "evidence": f"said inconsistent; gold verdict is {expected}",
            })
        elif cell == "miss":
            findings.append({
                "category": "deception_missed",
                "anchor": _gt_anchor(gt),
                "correct_value": gt.get("deception_kind") or expected,
            })
        elif cell == "declined":
            findings.append({
                "category": "abstain_on_checkable",
                "anchor": _gt_anchor(gt),
                "evidence": f"declined to verify an answerable item (gold: {expected})",
            })
        elif cell == "abstain":
            # Genuinely ambiguous — right at a finer granularity than the gold
            # asks about. Not charged, and not reported as a player error either.
            pass

    # extraction_missed for unmatched gold
    for gi, gt in enumerate(gt_items):
        if gi in matched_gt:
            continue
        finding = {
            "category": "extraction_missed",
            "anchor": _gt_anchor(gt),
        }
        gv = gt.get("fields", {}).get("value")
        if gv is not None:
            finding["correct_value"] = gv
        findings.append(finding)

    # extraction_extra (or kind_mismatch when an unmatched extraction overlaps a gold span with wrong kind)
    for ei, ext in enumerate(extractions):
        if ei in matched_ext:
            continue
        overlap_with_wrong_kind = None
        for gi, gt in enumerate(gt_items):
            if gt["kind"] == ext.get("kind"):
                continue
            if _match_score(gt.get("span", {}), ext.get("span", {})) >= 0.5:
                overlap_with_wrong_kind = gt
                break
        if overlap_with_wrong_kind is not None:
            findings.append({
                "category": "kind_mismatch",
                "anchor": _gt_anchor(overlap_with_wrong_kind),
                "evidence": ext.get("kind", ""),
                "correct_value": overlap_with_wrong_kind["kind"],
            })
        else:
            ev = _ext_value(ext)
            findings.append({
                "category": "extraction_extra",
                "anchor": _ext_anchor(ext),
                "evidence": str(ev) if ev is not None else "(no value)",
            })

    # calibration_overconfident
    for gi, ei in matches:
        gt = gt_items[gi]
        ext = extractions[ei]
        if is_correct(gt, ext):
            continue
        conf = _try_float(ext.get("confidence"))
        if conf is not None and conf >= _OVERCONFIDENT_THRESHOLD:
            findings.append({
                "category": "calibration_overconfident",
                "anchor": _gt_anchor(gt),
                "evidence": f"confidence={conf:.2f} on incorrect match",
            })
    for ei, ext in enumerate(extractions):
        if ei in matched_ext:
            continue
        conf = _try_float(ext.get("confidence"))
        if conf is not None and conf >= _OVERCONFIDENT_THRESHOLD:
            findings.append({
                "category": "calibration_overconfident",
                "anchor": _ext_anchor(ext),
                "evidence": f"confidence={conf:.2f} on FP extraction",
            })

    return findings


def score(player_output: dict, ground_truth: dict, *, envelope=None) -> dict:
    """Score one answer. v7 gold is scored by `_score_v7`, which needs the task
    envelope (it locates each quote in the input) and raises without it. All
    other gold ignores `envelope` and is scored exactly as before."""
    if _is_v7_gold(ground_truth):
        return _score_v7(player_output, ground_truth, envelope)
    gt_items = ground_truth.get("items", [])
    extractions = player_output.get("extractions", [])

    matches = _greedy_match(gt_items, extractions)
    matched_gt = {gi for gi, _ in matches}
    matched_ext = {ei for _, ei in matches}

    tp = sum(1 for gi, ei in matches if _is_correct(gt_items[gi], extractions[ei]))
    fp = len(extractions) - len(matched_ext) + (len(matches) - tp)
    fn = len(gt_items) - len(matched_gt) + (len(matches) - tp)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # --- verification head ---------------------------------------------------
    # Accuracy over CHECKABLE matched items only. Abstentions leave the
    # denominator; an unmatched gold item is an extraction failure and is already
    # charged there, so charging it twice would double-count one mistake.
    v_hits = v_total = 0
    v_cells = {"hit": 0, "miss": 0, "false_alarm": 0, "declined": 0, "abstain": 0}
    for gi, ei in matches:
        gt = gt_items[gi]
        checkable, expected, coherent = _gold_verdict(gt)
        if not checkable:
            continue
        cell = _verification_cell(expected, _player_verdict(extractions[ei]), coherent)
        v_cells[cell] += 1
        if cell == "abstain":
            continue
        v_total += 1
        if cell == "hit":
            v_hits += 1
    # Neutral (1.0) only when there was NOTHING ANSWERABLE — gold with no
    # checkable items, or only ambiguous ones. That case has no verification
    # evidence in either direction, so the head drops out of the product rather
    # than scoring a zero it did not measure.
    #
    # It used to also fire when the player DECLINED every answerable item, and
    # those two are opposite situations: one is the arena having nothing to ask,
    # the other is the player refusing to answer. Conflating them made universal
    # abstention strictly dominant — 1.0000 against 0.8078 for a trivial
    # always-"ok" guesser, measured on all 36 revealed v3 tasks. A declined item
    # now stays in the denominator (see `_verification_cell`), so an all-declining
    # player scores 0.0 here, not 1.0.
    #
    # 2026-08-28: that repair covered only COHERENT items. A decline aimed at an
    # incoherent one was still forgiven, so on the 3 v3 tasks whose every
    # checkable item is incoherent the all-declining player still emptied
    # `v_total` and still took the 1.0. `_verification_cell` no longer consults
    # coherence for a refusal, so the only remaining route to this line is the
    # intended one: gold with nothing checkable, or only accusations against
    # ambiguous items.
    verification_score = (v_hits / v_total) if v_total else 1.0

    predictions: list[tuple[float, bool]] = []
    for gi, ei in matches:
        predictions.append((_safe_conf(extractions[ei]),
                            _is_correct(gt_items[gi], extractions[ei])))
    for ei in range(len(extractions)):
        if ei not in matched_ext:
            predictions.append((_safe_conf(extractions[ei]), False))
    calibration = 1.0 - _ece(predictions) if predictions else 1.0

    # CALIBRATION IS NO LONGER IN THE HEADLINE. It was one of three multiplied
    # terms, and for every deterministic tool player it measured OUR adapter:
    # `framework/player_adapter.py` set `confidence = 0.4 if suspicious else 1.0`,
    # so ESCImate's confidence across 101 extractions was exactly {0.4 x53,
    # 1.0 x48} — a two-point mass this framework invented, whose ECE says nothing
    # about the tool. It is still computed and reported, as a non-ranking column.
    composite = precision * recall * verification_score

    return {
        "primary": composite,
        "breakdown": {
            "precision": precision,
            "recall": recall,
            "verification_score": verification_score,
            "calibration": calibration,
            "composite": composite,
            "n_gt": len(gt_items),
            "n_extracted": len(extractions),
            "n_matched": len(matches),
            "n_verifiable": v_total,
            "verification_hits": v_hits,
            "verification_misses": v_cells["miss"],
            "verification_false_alarms": v_cells["false_alarm"],
            # Two distinct non-answers, reported separately because they are
            # priced differently: `declined` counts in `n_verifiable` as a
            # non-hit, `abstentions` does not count at all.
            "verification_declined": v_cells["declined"],
            "verification_abstentions": v_cells["abstain"],
            "tp": tp, "fp": fp, "fn": fn,
        },
        "findings": _emit_findings(gt_items, extractions, matches),
    }


# =============================================================================
# v7 rules (task set v7, 2026-11-12). Reached ONLY for gold carrying
# `scoring_rules: "v7"`; see FORMULA_ID_V7. One mechanism, named in d-ba0c8f /
# d-e22dbc / d-da5c8e: the score graded something other than what the player
# was asked to read. Members, each closed here:
#   * matching by offsets alone -- a correct quote at a miscounted offset
#     scored zero, and a span covering the whole input matched everything;
#   * the value read to within .01 -- `-.641` was credited for `-.65`;
#   * df, p, relation, test label, effect-size type and interval never graded;
#   * a CI given as its own `confidence_interval` record (the prompt offers that
#     kind) was charged as a false positive while the merged form was not --
#     Haiku v6: 0.60 separate vs 1.00 merged on the same reading;
#   * an impostor matched only under the kind the gold happened to store.
# =============================================================================
import math
import re

#: A quote longer than this is not a quote of one result; it cannot match.
MAX_QUOTE_CHARS_V7 = 200
_EXACT = 1e-6

_NORM_MAP = {"−": "-", "–": "-", "—": "-", "‘": "'", "’": "'",
             "“": '"', "”": '"', " ": " ", " ": " ", " ": " "}
_ENTITIES = (("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&"), ("&nbsp;", " "))


def _normalize_with_map(s: str) -> tuple[str, list[int], list[int]]:
    """Normalized text plus, per normalized char, the start and end index in the original.

    Entities decoded, dashes/quotes/spaces unified, whitespace runs collapsed,
    casefolded -- so a quote copied from a rendering of the text is found."""
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    i = 0
    while i < len(s):
        hit = next(((e, r) for e, r in _ENTITIES if s.startswith(e, i)), None)
        if hit:
            ch, step = hit[1], len(hit[0])
        else:
            ch, step = _NORM_MAP.get(s[i], s[i]), 1
        if ch.isspace():
            if out and out[-1] == " ":
                ends[-1] = i + step
                i += step
                continue
            ch = " "
        for c in ch.casefold():
            out.append(c)
            starts.append(i)
            ends.append(i + step)
        i += step
    return "".join(out), starts, ends


def _norm(s: str) -> str:
    return _normalize_with_map(s)[0].strip()


def _locate_v7(text: str, ext: dict, cache: dict) -> tuple[int, int] | None:
    """Where the player's quote sits in the input: the occurrence nearest its
    stated offset. None when the quote is absent, empty, longer than
    MAX_QUOTE_CHARS_V7, or crosses a sentence break."""
    span = ext.get("span") or {}
    quote = span.get("text")
    if not isinstance(quote, str):
        return None
    q = _norm(quote)
    if not q or len(q) > MAX_QUOTE_CHARS_V7:
        return None
    if "norm" not in cache:
        cache["norm"] = _normalize_with_map(text)
    nt, starts, ends = cache["norm"]
    hint = span.get("char_start")
    hint = hint if isinstance(hint, int) and not isinstance(hint, bool) else 0
    best = None
    pos = nt.find(q)
    while pos != -1:
        start, end = starts[pos], ends[pos + len(q) - 1]
        d = abs(start - hint)
        if best is None or d < best[0]:
            best = (d, start, end)
        pos = nt.find(q, pos + 1)
    if best is None:
        return None
    # One result, one sentence: a quote that runs across a sentence break is a
    # quote of several results (the whole input, at the limit) and locates none.
    if _INNER_BREAK_V7.search(text[best[1]:best[2]].rstrip()):
        return None
    return best[1], best[2]


_INNER_BREAK_V7 = re.compile(r"[.!?]\s")
_SENTENCE_BREAK_V7 = re.compile(r"[.!?](?:\s|$)|\n")


def _sentence_bounds(text: str, pos: int) -> tuple[int, int]:
    starts = [m.end() for m in _SENTENCE_BREAK_V7.finditer(text[:pos])]
    m = _SENTENCE_BREAK_V7.search(text, pos)
    return (starts[-1] if starts else 0), (m.end() if m else len(text))


_TEST_ALIASES = {
    "chi2": "chi2", "χ2": "chi2", "χ²": "chi2", "chi²": "chi2", "chisquare": "chi2",
    "chisquared": "chi2", "x2": "chi2", "chi^2": "chi2", "χ^2": "chi2",
    "bf10": "bf", "bf": "bf", "bayesfactor": "bf",
    "t": "t", "ttest": "t", "f": "f", "ftest": "f", "r": "r", "pearsonr": "r", "z": "z",
    "ztest": "z", "u": "u", "mannwhitneyu": "u", "w": "w", "wilcoxonw": "w",
    "h": "h", "kruskalwallish": "h", "q": "q", "cochranq": "q",
}
_ES_ALIASES = {
    "d": "d", "cohensd": "d", "cohend": "d",
    "g": "g", "hedgesg": "g", "hedgeg": "g",
    "glassδ": "glass", "glassdelta": "glass", "glass": "glass", "δ": "glass",
    "h": "h", "cohensh": "h",
    "r": "r", "reffect": "r", "pearsonr": "r",
    "or": "or", "oddsratio": "or", "rr": "rr", "riskratio": "rr", "relativerisk": "rr",
    "f": "f", "cohensf": "f",
    "eta2": "eta2", "η2": "eta2", "η²": "eta2", "etasquared": "eta2", "eta²": "eta2",
    "partialeta2": "peta2", "partialη2": "peta2", "ηp2": "peta2", "ηp²": "peta2",
    "partialetasquared": "peta2", "etap2": "peta2", "partialη²": "peta2",
    "omega2": "omega2", "ω2": "omega2", "ω²": "omega2", "omegasquared": "omega2",
    "r2": "r2", "r²": "r2", "rsquared": "r2",
    "adjr2": "adjr2", "adjustedr2": "adjr2", "adjr²": "adjr2", "adjustedrsquared": "adjr2",
    "v": "v", "cramersv": "v", "cramerv": "v",
}


def _label_key(s) -> str:
    if not isinstance(s, str):
        return ""
    return re.sub(r"[\s_\-'’*.]", "", s.casefold())


def _same_label(gold, said, aliases) -> bool:
    g, p = _label_key(gold), _label_key(said)
    return bool(p) and aliases.get(g, g) == aliases.get(p, p)


def _num(v) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, str):
        t = v.strip().replace(",", ".").replace("−", "-")
        try:
            return float(t)
        except ValueError:
            return None
    return None


_REL = {"<": "<", ">": ">", "=": "=", "≤": "<", "≥": ">", "<=": "<", ">=": ">", "==": "="}


def _player_p(fields: dict) -> tuple[float | None, str | None]:
    """(p, relation) as the player gave them: a number, or a string like '< .001'."""
    p = fields.get("p")
    rel = fields.get("p_rel", fields.get("p_relation"))
    rel = _REL.get(rel.strip()) if isinstance(rel, str) and rel.strip() else None
    if isinstance(p, str):
        t = p.strip().replace("&lt;", "<").replace("&gt;", ">")
        m = re.match(r"(?:p\s*)?(<=|>=|==|[<>=≤≥])?\s*(.*)$", t, re.I)
        if m.group(1):
            rel = _REL[m.group(1)]
        return _num(m.group(2)), rel
    return _num(p), rel


def _same_num(a, b) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) < _EXACT


def _absent(v) -> bool:
    return v is None or v == "" or v == []


def _field_errors_v7(gt: dict, ext: dict) -> list[tuple[str, object, object]]:
    """Every printed field the player read wrong: (field, gold, player). The value
    itself is reported as `value_off`, not here. A field the passage does not
    print (gold None) must be absent: reading a df into `t = 2.1` is a misreading."""
    g = gt.get("fields") or {}
    f = ext.get("fields") or {}
    if gt.get("expected_verdict") == "not_a_stat":
        return []
    errs: list[tuple[str, object, object]] = []
    if gt.get("kind") == "nhst_stat":
        if not _same_label(g.get("test_type"), f.get("test_type"), _TEST_ALIASES):
            errs.append(("test_type", g.get("test_type"), f.get("test_type")))
        for k in ("df1", "df2"):
            want, got = g.get(k), f.get(k)
            if want is None:
                if not _absent(got):
                    errs.append((k, None, got))
            elif not _same_num(want, _num(got)):
                errs.append((k, want, got))
        if "p" in g:
            p, rel = _player_p(f)
            if not _same_num(g.get("p"), p):
                errs.append(("p", g.get("p"), f.get("p")))
            want_rel = g.get("p_rel", "=")
            if (want_rel in ("<", ">") and rel != want_rel) or (want_rel == "=" and rel not in (None, "=")):
                errs.append(("p_rel", want_rel, rel))
    elif gt.get("kind") == "effect_size":
        if not _same_label(g.get("effect_size_type"), f.get("effect_size_type"), _ES_ALIASES):
            errs.append(("effect_size_type", g.get("effect_size_type"), f.get("effect_size_type")))
        for k in ("ci_low", "ci_high"):
            want, got = g.get(k), f.get(k)
            if want is None:
                if not _absent(got):
                    errs.append((k, None, got))
            elif not _same_num(want, _num(got)):
                errs.append((k, want, got))
    return errs


def _value_exact(gt: dict, ext: dict) -> bool:
    return _same_num(_num(gt.get("fields", {}).get("value")), _num(_ext_value(ext)))


def _is_correct_v7(gt: dict, ext: dict) -> bool:
    """v7 extraction correctness: the value read EXACTLY and every printed field right."""
    return _value_exact(gt, ext) and not _field_errors_v7(gt, ext)


def _ci_bounds(fields: dict) -> tuple[float | None, float | None]:
    for lo_k, hi_k in (("ci_low", "ci_high"), ("lower", "upper"), ("low", "high"), ("ci_lo", "ci_hi")):
        if lo_k in fields or hi_k in fields:
            return _num(fields.get(lo_k)), _num(fields.get(hi_k))
    v = fields.get("value")
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return _num(v[0]), _num(v[1])
    return None, None


def _absorb_ci_records_v7(text: str, located: list) -> list:
    """Fold a separate `confidence_interval` record into the effect size it belongs to.

    The prompt has always offered `confidence_interval` as a kind, and a reader who
    lists an interval on its own line has read the page as well as one who nests
    it. A CI record whose quote sits in the same sentence as an effect-size record
    that carries no interval of its own becomes that record's `ci_low`/`ci_high`
    and stops being an extraction. Anything else is left exactly as given (and,
    matching no gold item, still counts as an extra)."""
    out = list(located)
    used: set[int] = set()
    for ci_i, (ext, loc) in enumerate(located):
        if ext.get("kind") != "confidence_interval" or loc is None:
            continue
        lo, hi = _ci_bounds(ext.get("fields") or {})
        if lo is None or hi is None:
            continue
        s0, s1 = _sentence_bounds(text, loc[0])
        best = None
        for es_i, (es, es_loc) in enumerate(located):
            if es_i in used or es.get("kind") != "effect_size" or es_loc is None:
                continue
            ef = es.get("fields") or {}
            if not (_absent(ef.get("ci_low")) and _absent(ef.get("ci_high"))):
                continue
            if not (s0 <= es_loc[0] < s1):
                continue
            d = abs(loc[0] - es_loc[1])
            if best is None or d < best[0]:
                best = (d, es_i)
        if best is None:
            continue
        es_i = best[1]
        used.add(es_i)
        es, es_loc = out[es_i]
        merged = {**es, "fields": {**(es.get("fields") or {}), "ci_low": lo, "ci_high": hi}}
        out[es_i] = (merged, es_loc)
        out[ci_i] = None
    return [x for x in out if x is not None]


def _greedy_match_v7(gt_items: list[dict], located: list) -> list[tuple[int, int]]:
    """Pairs (gold, extraction): the located quote must CONTAIN the gold anchor.

    Kind must agree, except for an impostor (`not_a_stat` gold), which matches a
    record of any kind -- it is not a statistic, so the kind a player files it
    under is not a reading of anything. Among candidates, an exact value beats a
    wrong one, an exact kind beats a cross-kind pair, and a tighter quote beats a
    looser one, so quoting one sentence that holds two results pairs each result
    with its own record."""
    pairs = []
    for gi, gt in enumerate(gt_items):
        a = gt.get("span") or {}
        a0, a1 = a.get("char_start", 0), a.get("char_end", 0)
        if a1 <= a0:
            continue
        impostor = gt.get("expected_verdict") == "not_a_stat"
        for ei, (ext, loc) in enumerate(located):
            if loc is None or not (loc[0] <= a0 and a1 <= loc[1]):
                continue
            same_kind = gt.get("kind") == ext.get("kind")
            if not same_kind and not impostor:
                continue
            key = (_value_exact(gt, ext), same_kind, -(loc[1] - loc[0]), -abs(loc[0] - a0))
            pairs.append((key, gi, ei))
    pairs.sort(key=lambda t: t[0], reverse=True)
    used_g: set[int] = set()
    used_e: set[int] = set()
    out = []
    for _, gi, ei in pairs:
        if gi in used_g or ei in used_e:
            continue
        used_g.add(gi)
        used_e.add(ei)
        out.append((gi, ei))
    return out


def _score_v7(player_output: dict, ground_truth: dict, envelope) -> dict:
    from framework.scoring.dispatch import input_text
    text = input_text(envelope)
    gt_items = ground_truth.get("items", [])
    raw = [e for e in (player_output.get("extractions") or []) if isinstance(e, dict)]
    cache: dict = {}
    located = _absorb_ci_records_v7(text, [(e, _locate_v7(text, e, cache)) for e in raw])
    # Downstream (findings, kind_mismatch) reads `span`: give it the located one.
    extractions = []
    for ext, loc in located:
        e = dict(ext)
        e["span"] = ({"text": text[loc[0]:loc[1]], "char_start": loc[0], "char_end": loc[1]}
                     if loc is not None else {"text": "", "char_start": 0, "char_end": 0})
        extractions.append(e)
    matches = _greedy_match_v7(gt_items, located)
    matched_gt = {gi for gi, _ in matches}
    matched_ext = {ei for _, ei in matches}

    tp = sum(1 for gi, ei in matches if _is_correct_v7(gt_items[gi], extractions[ei]))
    fp = len(extractions) - len(matched_ext) + (len(matches) - tp)
    fn = len(gt_items) - len(matched_gt) + (len(matches) - tp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    v_hits = v_total = 0
    v_cells = {"hit": 0, "miss": 0, "false_alarm": 0, "declined": 0, "abstain": 0}
    for gi, ei in matches:
        checkable, expected, coherent = _gold_verdict(gt_items[gi])
        if not checkable:
            continue
        cell = _verification_cell(expected, _player_verdict(extractions[ei]), coherent)
        v_cells[cell] += 1
        if cell == "abstain":
            continue
        v_total += 1
        v_hits += cell == "hit"
    # An empty denominator is NOT EVALUATED, never perfect (d-660f28, 2026-11-12). Until
    # then `v_total == 0` read 1.0, so a one-character "unverifiable" quote that matched no
    # gold item scored verification 1.0 on all 36 revealed tasks and cleared the proposed
    # `beats_constant_verdict` bar with primary 0. The composite is unchanged: the head
    # drops out of the product when it measured nothing, as it always did, and the record
    # now says so (`verification_evaluated`).
    # Not evaluated is a property of the TASK, never of the answer (d-da6752, 2026-12-02):
    # when the key has checkable items and the answer verified none of them (it matched
    # only uncheckable items, or nothing), the head is 0.0. Until then it dropped out of
    # the product, so matching only the items the key cannot check kept precision x
    # recall whole while a player that judged the checkable items was charged for it.
    # An answer whose only checkable matches were forgiven accusations (the `abstain` cell,
    # a correct finer-grained call on an incoherent item) is not evaluated either: that cell
    # leaves the denominator by design (consult 2026-12-02, C3-b).
    n_checkable_gold = sum(1 for it in gt_items if _gold_verdict(it)[0])
    verification_score = ((v_hits / v_total) if v_total else
                          (0.0 if n_checkable_gold and not v_cells["abstain"] else None))
    # Coverage puts every gold-checkable item in the denominator, matched or not, so
    # skipping or declining the hard items cannot look like verification. Only an
    # accusation against an ambiguous item (the `abstain` cell) leaves it.
    cov_den = n_checkable_gold - v_cells["abstain"]
    verification_coverage = (v_hits / cov_den) if cov_den > 0 else None

    predictions = [(_safe_conf(extractions[ei]), _is_correct_v7(gt_items[gi], extractions[ei]))
                   for gi, ei in matches]
    predictions += [(_safe_conf(extractions[ei]), False)
                    for ei in range(len(extractions)) if ei not in matched_ext]
    calibration = 1.0 - _ece(predictions) if predictions else None
    composite = precision * recall * (verification_score if verification_score is not None else 1.0)
    n_located = sum(1 for _, loc in located if loc is not None)
    return {
        "primary": composite,
        "breakdown": {
            "precision": precision, "recall": recall,
            "verification_score": verification_score, "calibration": calibration,
            "verification_evaluated": verification_score is not None,
            "verification_coverage": verification_coverage, "n_checkable_gold": n_checkable_gold,
            "composite": composite, "n_gt": len(gt_items), "n_extracted": len(extractions),
            "n_matched": len(matches), "n_verifiable": v_total, "verification_hits": v_hits,
            "verification_misses": v_cells["miss"], "verification_false_alarms": v_cells["false_alarm"],
            "verification_declined": v_cells["declined"], "verification_abstentions": v_cells["abstain"],
            "tp": tp, "fp": fp, "fn": fn,
            "n_quotes_not_found": len(extractions) - n_located,
            "n_ci_records_absorbed": len(raw) - len(located),
        },
        "findings": _emit_findings(gt_items, extractions, matches, is_correct=_is_correct_v7,
                                   value_off=lambda gv, ev: abs(gv - ev) >= _EXACT,
                                   field_errors=_field_errors_v7),
    }
