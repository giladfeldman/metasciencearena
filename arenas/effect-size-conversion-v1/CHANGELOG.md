## 2026-11-08 — formula effect-size-conversion-TOL-v3 (tier-3 consult)
- d <-> r with group sizes also accepts Borenstein et al.'s (2009) a = (n1+n2)^2/(n1 n2) (d-f66e26); `breakdown.formula_matched` names the formula the answer agrees with.
- The 0.005 absolute floor is capped at |gold|/3, so half or double the answer never passes (d-5bcec4; Sol 6.1's case: public seed 792, esconv-t6-2, gold 0.01).
- Declared rescore of all 602 stored v1 records: one score changes, anthropic-api-haiku-5-5-low-esconvert on esconv-t4-1-s0 (r -> d, n1 = 36, n2 = 70): answer 1.173, key 1.161215, Borenstein 1.172327; 0 -> 1, player mean 0.9545 -> 1.0, mean of player means 0.8084 -> 0.8101. Previous files in `runs/v1/_archive/2026-11-08-replaced/`.

## 2026-11-08 — an unrequested extra key no longer voids an answer (d-123688)
- The answer format no longer rejects an extra key on the answer object or on a record (`additionalProperties: false` removed at those two levels; maps whose keys the prompt lists stay strict). No prompt forbade extra keys, so a correct answer with a `note` scored 0 (Sonnet 5.5, tier-3 consult). Test: `framework/tests/test_scoring_validity.py::test_an_unrequested_extra_key_does_not_zero_a_correct_answer`.
- No stored answer was zeroed for an extra key (counted over every current run file), so no score changes.

## 2026-11-08 — scoring validity (docs/consults/2026-11-08-scoring-validity/)
- v2 formula `effect-size-conversion-TOL-v2`: primary = 1 inside the tolerance, else 0 (was 0.85 · agreement + 0.15 · calibration with a linear decay band that paid 0.5-0.74 for half or double the answer); absolute tolerance floor 0.005 (was 0.01, which let half the answer pass on 6 of 572 public-seed tasks with gold < 0.02); Brier score reported apart; a numeric string counts as its number.
- Stored answers re-graded under the new formula as a declared rescore (`scripts/rescore_formula.py`; run_ids kept, each record's `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-08-replaced/`): 602 records, 28 players (0 errored records keep their 0), mean of player means 0.8361 -> 0.8084; 19 players change rank; 17 players now score 1.000.

## v1 (2026-06-08) — initial task set
- Computed-gold conversion arena: convert one effect size from one metric to another
  across the closed set {d, r, OR, eta2, f}. One conversion per task
  (converted + confidence).
- 8 context-free conversion identities + 2 context-requiring (d<->r with group sizes),
  6 difficulty tiers, 22 tasks (T1:2, T2:2 round-trip controls, T3:8 all-pairwise,
  T4:2 needs-context, T5:4 extreme magnitudes, T6:4 small-magnitude mix).
- Reference tool: effectsize / esc, run as the `effectsize-convert` player. Gold
  cross-validated: the tool agrees with the canonical formula at mean primary ≈1.0 on
  the revealed split.
- Canonical formula set (matched function-for-function against effectsize): d<->r via
  r=d/sqrt(d^2+h) with h=(n1+n2-2)(1/n1+1/n2) (h=4 default); d<->OR via OR=exp(d*pi/sqrt(3));
  eta2<->f via f=sqrt(eta2/(1-eta2)); d<->f via f=d/2. Constants verified against
  effectsize to double precision BEFORE committing.
- Computed gold by the canonical formula AND independently re-derived in the
  self-consistency tests (alternative Python recomputation + round-trip closure) for
  every task in both splits.
- Values kept FAR from degenerate boundaries (|r|<~0.93, eta2<~0.85, OR in a sane
  range) so rounding cannot flip agreement — the cross-validation guarantee.
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed +
  real holdout). Deterministic conversion-kind assignment per tier => parity by
  construction.
- Registry-free (gold regenerated from seed); Claude baseline via the Claude Code CLI
  (Claude Max, no API key).
