## 2026-11-28 — consult round: memorisation disclosed, orphan-CI rulings kept with a dissent
Consult round `docs/consults/2026-11-28-stage1-text-repair/round/` (Sonnet + Sol).
- **Memorisation (d-82e68c), reproduced.** The flawed sentences come from one fixed bank shared by every seed and by the private split. Flags learned sentence by sentence on public seeds 1-6 and replayed score 0.976 on seeds 7-12 for v1 and 0.994 for v2 (an empty answer scores 0.200); about 30% of sentences recur. Disclosed in v1 `known_defects`. Not fixed here: it needs held-out content banks, a design decision for the whole framework (CRITICAL, logged as d-82e68c). No new task set was minted.
- **Orphan-CI rulings kept.** The 3 missing_effect_size items whose sentence keeps the removed effect's 95% CI stay `key_correct`. Sol: the rulings stand as literal omissions, since no effect-size point estimate is printed and the prompt says "Do NOT recompute any statistic". Sonnet dissents: the leftover interval is centred on the removed effect (midpoint 0.41; the sister item prints "d = 0.41" with the same interval), so the effect is recoverable and the interval is arguably an accompanying effect size. The dissent is recorded; the residual stays d-0cd3d6.
- **Only shortcut of the floor card:** empty-object credit on the direct path (d-7989df), owned by the measurement stream and left to it.

## 2026-11-28 — Stage 1 text repair: v1 disclosure and item rulings (no new task set)
- **Disclosure (d-af7843).** The current v1 entry in arena.yaml lists its known defect: rc-t4-0-s0 is miskeyed (1 of 30 revealed tasks; fixed in v2). v1 scores are unchanged.
- **Item rulings (d-f07bc8, d-4c9b3b).** All 13 disputed v1 items under review are ruled key_correct in `item_review.yaml`, each against the v1 prompt's own definition: 5 missing_ci (no interval in the sentence), 5 missing_df (statistic named without df), 3 missing_effect_size (no effect size given). Low agreement means players skip the omission, not that the key is wrong. Residual, logged as d-0cd3d6: every missing_effect_size key (5 of 5 in v1 and v2) leaves the removed effect's 95% CI in the sentence.
- **Floor card.** No shortcut of the set: the only flag is empty-object credit on the direct path (d-7989df, owned by the measurement stream). Not done here, with reasons: d-b3adaf (grading char_end changes the formula shared with significance-language and rescores stored v1 records), d-e9deda (sentence-id scoring is a new task set for both arenas, L), d-ba9d8d (needs a fresh model run; no scoring before bars).

## 2026-11-16 — debt-100 text stream
- formula `reporting-completeness-F1-LOC-v4` (pass bars in arena.yaml moved with it): precision and recall: a component whose denominator is empty is reported as n/a (None), not 1.0; a clean task left unflagged is still a correct true negative, so primary is unchanged and no stored score moves (d-c011d5, d-e13da3). Test: `tests/test_zero_denominator_components.py`. Unrequested extra keys no longer void an answer: every `additionalProperties: false` left in the output schema was removed (d-8e42cf; the 2026-11-08 sweep d-123688 had missed it here). Re-validating every stored output_schema_violation record of this arena against the loosened schema made none valid, so no stored score changes. Lint: `arenas/test_output_schema_lint.py`.

## 2026-11-12 — task set v2 minted, not run (d-a6994c)
- v1 item rc-t4-0-s0::missing_effect_size ruled **miskeyed** (`item_review.yaml`): the sentence reports "b = 0.52, t(243) = 3.04, p = .003, 95% CI [0.18, 0.86]", and the unstandardised coefficient b is an effect size with its own CI (centred on 0.52). 1 of 25 stored players agreed with the key. No code reads `item_review.yaml` except `framework/item_analysis.py`, so no published score changes; v1 stays as published and regenerates byte-for-byte (fingerprint unchanged).
- Mechanism: the generator keys a sentence as missing a piece by deleting one catalog field, so the key is wrong wherever the same piece is still reported in another field. Members checked over every template and value option (`tests/test_v2_piece_still_present.py`): missing_effect_size (broken on regression_beta's b and corr_wellbeing's r), missing_ci (absent everywhere, but anchored on `es` although the CI belonged to b / r: on rc-t6-0-s0, 9 stored answers quoted "b = 0.52" and were not located), missing_df, imprecise_p, unspecified_test (correct in v1; tested with planted mutations).
- v2 (all gated on task_set_version >= v2): `stat_is_effect_size` in `catalogs/tests.yaml` marks b and r; missing_effect_size moves off those templates to the next eligible clean slot of the same paragraph (index-driven, parity kept); their missing_ci is anchored on the run stat, p, es; envelopes say "v2"; private task ids carry a digest, not the seed. 128-bit private seed (`framework/private_seed.py`).
- Prompt for v2: `players/prompts/reporting_completeness_v3.txt` (from v2; the missing_effect_size line no longer lists r and says r, b/beta, d, g, OR, eta-squared count as effect sizes).
- Status `frozen` in arena.yaml (no runs, not on the board); pass bars proposed for v2, awaiting the owner.

## 2026-11-12 — formula reporting-completeness-F1-LOC-v3 (d-b37565)
- A flag's quote is now found IN THE TASK INPUT and credited only where it sits, by the same block as significance-language-v1 (see its CHANGELOG): verbatim, placed by char_start when repeated, inside the sentence of the gold defect, covering more than half of it OR, because this prompt asks for "the exact offending substring" and the key holds whole clauses, lying inside it and occurring only once in the input (`QUOTE_MAY_BE_A_FRAGMENT = True`: "18 (12.0%)" names the defect "Of the 90 participants, 18 (12.0%) were excluded").
- Probes `wrong:quote_the_whole_input` and `wrong:quote_one_keyword` pass (were strict xfail).
- A fragment counts only when it is pinned to the gold clause: it occurs once in the input, or the flag's own offsets overlap that occurrence (consult 2026-11-12, finding 4; "significant (p = ." occurring twice). The other consult fixes and the labelled limits are the shared block's; see significance-language-v1's 2026-11-12 entry. New probes `wrong:empty_text_whole_input` (fails on the pre-consult scorer, passes now) and `wrong:every_sentence` (ceiling 0.112: one gold defect among ~9 sentences gives F1 2/18 = 0.111; measured max 0.1111 on v1 and 25 public seeds).
- Correction to the 2026-11-11 entry: "no stored answer is affected" was wrong. That count matched texts that occur in the input, but on rc-t6-1-s0 the quote "p < .05" occurs twice, and 5 players (metacheck and metacheck-dev among them, which state the offsets 307-314) flagged the screening threshold "we screened all 15 correlations at p < .05", not the imprecise p reported later. v3 places those quotes and takes the credit away.
- Declared rescore: task set v1, 750 records, 25 players, 5 records change (all rc-t6-1-s0, all down); mean of player means 0.7134 -> 0.7118; no rank changes.

## 2026-11-11 — formula reporting-completeness-F1-TXT-v2 (debt-radar; d-76d165, d-f51adc)
- Calibration (1 - ECE) out of the composite; confidence reported apart as a Brier score.
- Flags located by their quoted text, as the prompt demands ("Copy the offending substring EXACTLY and give your best character offsets"): containment (at least 4 characters) or a shared run at least half the union; offsets break ties. v1 used offsets only, so an exact quote with miscounted offsets was a miss and a false alarm. One-to-one assignment, same category first, so flag order never changes the score; a flag on the right text with the wrong category is a false positive and a miss.
- Not fixed, labelled: the matcher does not see the input, so a similar quote from elsewhere in the paragraph, one whole-paragraph quote per category, or a bare keyword such as "significant", can be credited (probes `wrong:quote_the_whole_input` and `wrong:quote_one_keyword`, strict xfail, d-b37565). Measured by locating every stored same-category match in the input (851 matches checked): no stored answer is affected.
- Declared rescore (`scripts/rescore_formula.py`; run_ids kept, each record's `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-11-replaced/`; public records only, held-out records keep their stored score). Consult: `docs/consults/2026-11-11-scoring-batch/` (tier 2, Sonnet). Task set v1: 750 records, 25 players (0 errored), mean of player means 0.5460 -> 0.7134 (removing calibration alone gives 0.614; the text matcher the rest); 21 players change rank.

## 2026-11-08 — an unrequested extra key no longer voids an answer (d-123688)
- The answer format no longer rejects an extra key on the answer object or on a record (`additionalProperties: false` removed at those two levels; maps whose keys the prompt lists stay strict). No prompt forbade extra keys, so a correct answer with a `note` scored 0 (Sonnet 5.5, tier-3 consult). Test: `framework/tests/test_scoring_validity.py::test_an_unrequested_extra_key_does_not_zero_a_correct_answer`.
- No stored answer was zeroed for an extra key (counted over every current run file), so no score changes.

## v1 (2026-07-01) — broadened defect taxonomy (in-place)
- Added 3 real, less-synthetic completeness/precision defect kinds, each with a
  matched CLEAN CONTROL look-alike (the honest version that must NOT be flagged):
  - `unspecified_test` — a significance claim with a p-value but NO test statistic
    named (vs the ordinary complete sentence, which names the statistic).
  - `no_correction` — many comparisons interpreted at p < .05 with NO multiplicity
    correction (vs `clean_corrected`: the same report that DOES state a Bonferroni/
    Holm/Tukey/FDR correction). From AbusingPreReg module 4 (Specification).
  - `percent_count_mismatch` — a "<count> of <N> (<pct>%)" whose % is arithmetically
    inconsistent with count/N (vs `clean_count_match`: a consistent clause).
- 9 defect kinds now (was 6). T3/T4 cycle all 9 (range(n_kinds)); T2 trap and T4
  subtle now carry the new clean-control look-alikes (consistent-% / corrected-report)
  so the false-alarm discrimination is harder. n_tasks 23 -> 30 (T3 6->9, T4 6->9,
  T6 2->3). Assignment stays index-driven (no rng) so revealed/private parity holds
  at count_tolerance 0. Schema enum + player prompt updated with the 3 new kinds.

## v1 (2026-06-06) — initial task set
- New arena: statistical-reporting completeness / precision detection on results-section
  text (no statistic recomputation — that is stats-extraction-v1).
- 6 test-report templates, 6 injected defect categories (missing_effect_size,
  imprecise_p, impossible_p_zero, missing_ci, missing_df, nonsig_as_support),
  6 difficulty tiers, 23 tasks.
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed
  + real holdout). Deterministic defect-category assignment → parity by construction.
- Span-aware scoring: flags matched by category + span overlap (containment or
  IoU ≥ 0.5); composite = detection_f1 × calibration.
- Gold regenerated from seed (registry-free).
