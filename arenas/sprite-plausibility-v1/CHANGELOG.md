## 2026-11-16 — debt-100 text stream
- formula `sprite-plausibility-F1xKIND-v3`: precision, recall and kind_accuracy: a component whose denominator is empty is reported as n/a (None), not 1.0; a clean task left unflagged is still a correct true negative, so primary is unchanged and no stored score moves (d-c011d5, d-e13da3). Test: `tests/test_zero_denominator_components.py`.

## 2026-11-08 — an unrequested extra key no longer voids an answer (d-123688)
- The answer format no longer rejects an extra key on the answer object or on a record (`additionalProperties: false` removed at those two levels; maps whose keys the prompt lists stay strict). No prompt forbade extra keys, so a correct answer with a `note` scored 0 (Sonnet 5.5, tier-3 consult). Test: `framework/tests/test_scoring_validity.py::test_an_unrequested_extra_key_does_not_zero_a_correct_answer`.
- No stored answer was zeroed for an extra key (counted over every current run file), so no score changes.

## v2 (2026-11-08) — corrected prompt, new datasets (closes d-052fb3)
- Same generator, tiers, scorer (`sprite-plausibility-F1xKIND-v2`) and key rule; players read `players/prompts/sprite_plausibility_v2.txt`: the SD is the SAMPLE SD, the impossible-SD bound is n/(n-1)(scale_max - mu)(mu - scale_min) over the means within rounding of the reported one, a rounding allowance of half a unit in the last place, and confidence defined as the probability the verdict is right.
- The datasets are new draws (the generator seeds on the task-set version); the task ids repeat v1's (`sp-t<tier>-<i>-s<seed>`), records are kept apart by `runs/v2/` and `task_set_version`.
- The prompt's rule, applied literally (`validity_probe.literal`), agrees with the key on 1,950 of 1,950 statistics over public seeds 0-25 and 75 of 75 on the private split; v1's population-bound rule agrees on 1,762 of 1,950.
- New secret seed in `task_sets/v2/.private_seed` (18 digits, created by the owner). v1's prompt is archived as `players/prompts/_archive/sprite_plausibility.ba6e4204c6d1f598.txt`; v1 is superseded and stays published.
- NOT COMPARABLE WITH v1.

## 2026-11-08 — scoring validity (docs/consults/2026-11-08-scoring-validity/)
- v2 formula `sprite-plausibility-F1xKIND-v2`: calibration (1 - ECE) out of the composite, Brier score reported apart; flagged phantom stat_ids count as false positives; an issue_kind on an unflagged record is not graded.
- Stored v1 answers re-graded under it as a declared rescore (`scripts/rescore_formula.py`; run_ids kept, `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-08-replaced/`): 375 records, 25 players, mean of player means 0.7386 -> 0.7728; 17 players change rank.
- KNOWN DEFECT of task set v1, not fixed by the rescore (d-052fb3): the v1 prompt states the POPULATION variance bound (scale_max - m)(m - scale_min), while the key correctly uses the SAMPLE SD, whose bound is n/(n-1) times larger, and every "possible" statistic is computed from a real integer sample. 7 of the 75 revealed statistics (all tier-2 controls) are achievable yet exceed the prompt's bound, so a player that follows the prompt exactly scores 0 on all three tier-2 tasks and 0.800 overall: after the rescore, 16 of 25 players sit at exactly 0.800, ordered before only by stated confidence. Task set v2, NOT YET MINTED (it needs its own secret seed), will fix it going forward with the corrected prompt `players/prompts/sprite_plausibility_v2.txt` (sample SD, n/(n-1) bound, an explicit rounding allowance, confidence defined); its rule agrees with the key on 30,000 of 30,000 statistics over 400 public draws.
- Generator: the task envelope now carries the task-set version it was generated for (was the literal "v1"); v1 tasks unchanged (generator fingerprint identical over both splits).

## v1 (2026-06-07) — initial task set
- SPRITE-style arena: per-statistic summary-stat plausibility checking — can a sample
  of N integers in [scale_min, scale_max] produce the reported (mean, SD)? Reference
  tool: the R package rsprite2.
- 2 injected impossibility kinds (impossible_mean, impossible_sd), 6 difficulty tiers,
  15 tasks.
- Gold COMPUTED with rigorous sufficient conditions: clean stats are real sample
  statistics (achievable by construction); impossible_mean puts the mean past a scale
  bound; impossible_sd reports an SD whose square strictly exceeds the maximum variance
  (scale_max - mean)*(mean - scale_min). Never a false flag.
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed +
  real holdout). Deterministic issue-kind assignment → parity by construction.
- Gold regenerated from seed (registry-free).
