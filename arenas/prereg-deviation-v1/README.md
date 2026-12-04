# prereg-deviation-v1

**Challenge:** Given a preregistration and the eventual paper, identify — per
comparison dimension — whether the paper *deviates* from what was preregistered,
and what *kind* of deviation it is. Modeled on
[regcheck](https://github.com/JamieCummins/regcheck).

This is the flagship arena built on Meta Science Arena's revealed/private dual-benchmark
framework (see `contract/README.md` → "Revealed/private dual benchmark").

## Input → output

- **Input** (`schemas/input.schema.json`): `{preregistration, paper, dimensions}`.
  `dimensions` is the closed set of dimension ids to assess.
- **Output** (`schemas/output.schema.json`): `{deviations: [{dimension, deviation,
  deviation_kind, confidence, registered_summary?, paper_summary?}]}` — one record
  per dimension.

## Dimensions (regcheck coverage)

General preregistration: sample size, data source, inclusion/exclusion criteria,
missing-data handling, hypotheses (HARKing), manipulated variables, measured
variables (outcome switching), transformations, statistical models. Clinical-trial
extensions: randomisation & allocation, primary-outcome timepoint. See
`catalogs/dimensions.yaml`.

## Difficulty tiers

T1 verbatim-consistent · T2 **paraphrase-consistent (false-alarm trap)** · T3 single
clear deviation · T4 subtle deviation · T5 multiple deviations · T6 full composition.
The hardest discrimination is T2 vs T3: rewording is *not* a deviation, a changed
commitment *is*.

## Scoring

`composite = detection_f1 × kind_accuracy` (formula `prereg-deviation-F1xKIND-v3`; v3, 2026-11-16: precision, recall and kind_accuracy are reported as n/a, not 1.0, when their denominator is empty, primary unchanged).
**Task set v4 (draft, 2026-11-28; not played, not published):** `primary = max(0, hit rate - false-alarm rate)`
per task (formula `prereg-deviation-HminusFA-v4`). Hit rate = share of deviating rows flagged; false-alarm
rate = share of consistent rows flagged; a row the answer leaves out counts as wrong in its own
direction. Flagging every row, or none, scores 0. `deviation_kind`, summaries and confidence never
change the score (confidence is reported as Brier). The formula is chosen by the gold's `instrument`
field, so v1 and v3 keep `detection_f1 × kind_accuracy` below.

Detection F1 is over deviation vs no-deviation across dimensions; `kind_accuracy` is
the fraction of correctly-flagged deviations given the right `deviation_kind`. Stated
confidence is reported apart as a Brier score (lower is better) and never changes the
composite; a missing confidence costs nothing. Findings: `deviation_missed`, `deviation_false_alarm`,
`kind_mislabel`, `dimension_missed`, `unknown_dimension`.

## Revealed vs private

- **Revealed** (`--split revealed`, seed 0): published gold + full per-task results
  in the Open Benchmark, so developers can reproduce and audit scoring.
- **Private** (`--split private`): secret seed (`task_sets/<version>/.private_seed`; v1, v3 and v4 each have their own) + any
  hand-curated real prereg/paper pairs under `_held_out/`; findings redacted, scores
  on the official leaderboard. Same tier matrix and deviation-kind coverage as
  revealed — enforced by `python tools/check_parity.py prereg-deviation-v1`.

Gold is regenerated from the seed (no committed answer key, no external registry).

## Players

regcheck (tool, brings its own LLM dependency), a Claude-via-CLI baseline, and a
trained human coder. Register in `players/registry.yaml`.
