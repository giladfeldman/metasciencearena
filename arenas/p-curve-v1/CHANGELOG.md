## v2 (prepared 2026-11-08, not released) — tiers a cheap rule gets wrong (d-d7d8a2)
- Generator: `generate("v2", ...)` gives tiers 1-6 as in v1 (new draws) plus tiers 7-10, four sets each (two evidential, two not): `few_strong`, `moderate_many`, `moderate_few`, `one_strong` (generator.py, "Task set v2"). Every set's conditions are checked on the findings as rendered. The order of sets inside each tier is shuffled by seed, so the id index no longer names the label (in v1 index 0 is always the evidential set). 28 tasks per draw, 14 per label.
- Measured on public seeds 0-25 (728 tasks): six one-line rules score 0.57-0.73 (v1: 0.94-1.00); the prompt's test applied with scipy agrees with the key on 728/728; evidential sets have right_skew_p at most .023, the others at least .125.
- Prompt `players/prompts/pcurve_evidential_v2.txt`: v1's text plus two lines, "the test decides" when the shape and the test disagree, and a definition of confidence.
- v1 is unchanged: ids, findings and keys identical over 40 seeds and both splits (sha256 of the generated output before and after), pinned in `tests/test_v2_harder_tier.py`.
- To release: add the v2 entry to `arena.yaml` (v1 becomes superseded, not comparable), create `task_sets/v2/` with its manifest and private seeds, point the p-curve players at the v2 prompt, remove `DISCLOSED_LIMITS` from `validity_probe.py`, run the gated pretest and the players.

## 2026-11-08 — an unrequested extra key no longer voids an answer (d-123688)
- The answer format no longer rejects an extra key on the answer object or on a record (`additionalProperties: false` removed at those two levels; maps whose keys the prompt lists stay strict). No prompt forbade extra keys, so a correct answer with a `note` scored 0 (Sonnet 5.5, tier-3 consult). Test: `framework/tests/test_scoring_validity.py::test_an_unrequested_extra_key_does_not_zero_a_correct_answer`.
- No stored answer was zeroed for an extra key (counted over every current run file), so no score changes.

## 2026-11-08 — scoring validity (docs/consults/2026-11-08-scoring-validity/)
- v2 formula `p-curve-ACC-v2`: primary = correct (was 0.85 · correct + 0.15 · calibration); Brier score reported apart; a non-boolean verdict scores 0 (v1 read a missing verdict as false). Generator: an evidential set whose computed right-skew p is >= .05 is redrawn (pcurve-t1-0 at public seed 23 had right_skew_p = .057 and was keyed evidential); v1 tasks unchanged (fingerprint identical over both splits).
- Stored answers re-graded under the new formula as a declared rescore (`scripts/rescore_formula.py`; run_ids kept, each record's `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-08-replaced/`): 288 records, 24 players (2 errored records keep their 0), mean of player means 0.8444 -> 0.8507; 21 players change rank; 15 players now score 1.000.

## v1 (2026-06-08) — initial task set
- Computed-gold p-curve arena: per-set evidential-value classification of a set of
  significant findings via the right-skew test of Simonsohn, Nelson & Simons (2014).
  One verdict per task (evidential_value + confidence).
- 2 constructed labels (evidential / no-evidential), 6 difficulty tiers, 12 tasks
  (T1:2 small-k, T2:2 controls, T3:2 p-hacked trap, T4:2 chi2, T5:2 correlations,
  T6:2 largest-k; k ranges 5->30). Statistic type varied across tiers (t/F/z/chi2/r).
- Reference player: a FAITHFUL pure-R implementation of the Simonsohn et al. (2014)
  p-curve (players/adapters/pcurve.R), run as the `pcurve` player. dmetar (which wraps
  p-curve) is unavailable for R 4.4 and puniform implements p-uniform* (a sibling), so
  the published algorithm is implemented directly. Gold cross-validated: the R p-curve
  agrees with the computed label at mean primary ≈1.0 on the revealed split.
- DISTINCT from zcurve-evidential-v1 (z-curve EM mixture for expected
  discovery/replicability rate); p-curve tests the right-skew of the significant
  p-values. README spells out the distinction.
- Computed gold by construction (we know which sets were drawn from real effects vs
  null/p-hacked) AND independently via an in-generator pure-Python p-curve; the
  self-consistency test asserts the computed verdict matches the constructed label for
  every task in both splits.
- Sets built FAR from the right-skew boundary (evidential right_skew_p ≪ .01,
  no-evidential right_skew_p ≥ .55 via rejection sampling) so the deterministic tool
  agrees regardless of tiny numerical differences — the cross-validation guarantee for
  a computed-gold arena.
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed +
  real holdout). Deterministic label assignment per tier => parity by construction.
- Registry-free (gold regenerated from seed); Claude baseline via the Claude Code CLI
  (Claude Max, no API key).
