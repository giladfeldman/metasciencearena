## 2026-11-16 — debt-100 text stream
- Unrequested extra keys no longer void an answer: every `additionalProperties: false` left in the output schema was removed (d-8e42cf; the 2026-11-08 sweep d-123688 had missed it here). Re-validating every stored output_schema_violation record of this arena against the loosened schema made none valid, so no stored score changes. Lint: `arenas/test_output_schema_lint.py`.

## 2026-11-09 — formula power-reporting-MEAN3-CANON-v7 (Sol 6.1 consult)
- An effect size or odds ratio reads its exponent. v6 matched `d|r|f|or = <number>` without one, so the wrong `r = 0.3e2` (r = 30) scored as r = .30 and the right `r = 3.0e-1` as r = 3. Test: `tests/test_scorer.py::test_fields_are_matched_by_meaning` (four exponent cases, watched failing first).
- Declared rescore, chained: 609 records, no score changes.

## 2026-11-08 — formula power-reporting-MEAN3-CANON-v6 (d-9496e8)
- On an excerpt with no power analysis, a `power` or `effect_size` field is invented (only a power analysis has them; the generator's PA-free excerpts never state them) and costs the field point: an otherwise right answer scores 2/3. Sol 6.1's case: pr-t2-0-s0 with invented power and software scored 1.0.
- Still not graded, stated as a limit: a test, alpha, sample or software given for a PA-free excerpt. Such an excerpt may state them, and the key does not carry the excerpt's text to check against; carrying it would change the frozen v1 key. 0 of 609 stored answers invent one (measured 2026-11-08). The next task set's key will list what each PA-free excerpt states.
- Declared rescore, chained: 609 records, no score changes.

## 2026-11-08 — an unrequested extra key no longer voids an answer (d-123688)
- The answer format no longer rejects an extra key on the answer object or on a record (`additionalProperties: false` removed at those two levels; maps whose keys the prompt lists stay strict). No prompt forbade extra keys, so a correct answer with a `note` scored 0 (Sonnet 5.5, tier-3 consult). Test: `framework/tests/test_scoring_validity.py::test_an_unrequested_extra_key_does_not_zero_a_correct_answer`.
- No stored answer was zeroed for an extra key (counted over every current run file), so no score changes.

## 2026-11-08 — scoring validity (docs/consults/2026-11-08-scoring-validity/)
- v3 formula `power-reporting-MEAN3-CANON-v3`: calibration (1 - ECE) out of the composite, Brier score reported apart; fields matched by meaning, not by case-folded string (gold holds the excerpt's phrase, so `64` for `a total of 64 participants` or `0.80` for `.80` scored as wrong); fields not graded when the excerpt has no power analysis (the prompt says to extract the fields the text reports); a non-boolean has_power_analysis earns no detection credit.
- Stored answers re-graded under the new formula as a declared rescore (`scripts/rescore_formula.py`; run_ids kept, each record's `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-08-replaced/`): 609 records, 29 players (11 errored records keep their 0), mean of player means 0.7751 -> 0.9282; 26 players change rank; 13 players now score 1.000.
- v4 formula `power-reporting-MEAN3-CANON-v4` (same day, found by the trivial-strategy check): on an excerpt with no power analysis the composite is the detection call alone. v3 set kind and field_f1 to 1.0 there whatever the verdict, so a false alarm scored 2/3 ("always yes" earned 0.667 on every PA-free excerpt) while the mirror error, a miss, scored 0. Stored answers re-graded again as a chained declared rescore (`instrument.rescore.history` keeps the v1 -> v3 step): 609 records, mean of player means 0.9282 -> 0.9271, no rank changes (1 stored false alarm).
- v5 formula `power-reporting-MEAN3-CANON-v5` (same day, tier-3 consult docs/consults/2026-11-08-kaggle-v3-final/): a sample matched on its first number only, so "64 per group (128 total)" matched "a total of 64"; it now needs the same total, no number the gold phrase lacks, and per-group wording only where the gold has it. Alpha and power read the sign and exponent ("5e-02" = .05; "-0.05" never matches; v4 read them as 5 and .05). A kind named for an excerpt called PA-free costs the kind point (the prompt says kind=null). Declared rescore, chained: 609 records, no stored answer changes score (measured before applying: none of the 609 has these forms). Not fixed, logged: invented field values on a PA-free excerpt are not penalised, because the key does not hold the excerpt's text to check them against (fields the excerpt does state, such as its test and alpha, are legitimately extracted there: 5 stored answers).

## v1 (2026-06-06) — initial task set
- metacheck-style FIELD-MAP arena: detect + classify + extract a power analysis
  from a methods/power excerpt.
- 6 structured fields (test, sample, alpha, power, effect_size, software),
  3 clean kinds (apriori / sensitivity / posthoc), 3 injected mistake kinds
  (posthoc_as_apriori, missing_fields, no_power_analysis), 6 difficulty tiers,
  19 tasks.
- Headline trap: post-hoc power analysis worded as a-priori (T4). T2 is the
  false-alarm trap (suspicious-but-clean excerpts).
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed
  + real holdout). Deterministic mistake-kind assignment → parity by construction.
- Gold regenerated from seed (registry-free).

## v2 (2026-10-23) - DEVELOPMENT, not declared in arena.yaml
- The PowerBench extraction contract (per-analysis fields, verbatim quotes with
  offsets, explicit missing), built by `arenas/power_review_v4.py`. Integrates the
  Codex draft arenas `power-review-extraction-v1..v3`, which never had their own
  served identity; their attempts keep their original labels.
- Formula `power-reporting-EXTRACT-SPAN-v2`; output schema `schemas/v2/`.
  NOT comparable with v1. v1's generator path, tasks and formula are unchanged
  (pinned by `tests/test_power_review_integration.py`).
- See `DEVELOPMENT_v2.md` for why this is a task set and how to promote it.
