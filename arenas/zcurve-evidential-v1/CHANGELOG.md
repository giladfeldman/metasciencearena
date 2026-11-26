## 2026-11-08 — an unrequested extra key no longer voids an answer (d-123688)
- The answer format no longer rejects an extra key on the answer object or on a record (`additionalProperties: false` removed at those two levels; maps whose keys the prompt lists stay strict). No prompt forbade extra keys, so a correct answer with a `note` scored 0 (Sonnet 5.5, tier-3 consult). Test: `framework/tests/test_scoring_validity.py::test_an_unrequested_extra_key_does_not_zero_a_correct_answer`.
- No stored answer was zeroed for an extra key (counted over every current run file), so no score changes.

## 2026-11-08 — scoring validity (docs/consults/2026-11-08-scoring-validity/)
- v2 formula `zcurve-evidential-ACC-v2`: a non-boolean verdict scores 0 (v1 read a missing verdict as false, 1.0 on every non-evidential set); the `calibration` column (1 - |confidence - correct|, not a proper scoring rule) is replaced by a Brier score; it never entered primary. Generator: a set whose data contradict its label under p-curve's right-skew test is redrawn (tier 4, nulls plus 20% weak real effects, showed right skew in 27% of public draws while keyed no evidential value); v1 tasks unchanged (fingerprint identical over both splits).
- Stored answers re-graded under the new formula as a declared rescore (`scripts/rescore_formula.py`; run_ids kept, each record's `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-08-replaced/`): 414 records, 23 players (0 errored records keep their 0), mean of player means 0.8744 -> 0.8744; 0 players change rank; 13 players now score 1.000.

## v1 (2026-06-07) — initial task set
- Single-verdict arena: classify a SET of significant z-scores as having
  evidential value (real effects) or not (selection-for-significance over nulls).
  Reference tool: the R package `zcurve` (z-curve 2.0).
- Gold = the generating REGIME the arena controlled (evidential = real effects
  with high true power; non_evidential = null effects selected for significance).
  The arena does NOT run zcurve to label.
- 2 regimes, 6 difficulty tiers (set size + effect strength + contamination set
  difficulty), 18 tasks (3 per tier).
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed
  + real holdout). Deterministic (index-driven) regime assignment per tier → both
  regimes appear in both splits → parity by construction.
- Gold regenerated from seed (registry-free).
