# power-reporting-v1

**Challenge:** Given a methods/power excerpt, (1) detect whether it reports a
power analysis, (2) classify its *kind* — a-priori / sensitivity / post-hoc —
and (3) extract its structured fields. A **field-map** arena modeled on
[metacheck](https://github.com/scienceverse/metacheck)'s `power` module.

Built on Meta Science Arena's revealed/private dual-benchmark framework (see
`contract/README.md` → "Revealed/private dual benchmark").

## Input → output

- **Input** (`schemas/input.schema.json`): `{text}` — a plain-text methods/power
  section excerpt.
- **Output** (`schemas/output.schema.json`): `{has_power_analysis, kind,
  fields:{test, sample, alpha, power, effect_size, software}, confidence}`.
  Omit a field from `fields` entirely if the excerpt does not report it — do not
  invent values.

## Injected mistakes (cycled deterministically)

- **`posthoc_as_apriori`** — the headline trap. A *post-hoc* power analysis
  (power computed from the **observed** effect, after data collection) **worded
  as if it were a-priori**. The true `kind` is `posthoc`; a naive reader is lured
  into `apriori` by the framing.
- **`missing_fields`** — a genuine power analysis with some structured fields
  absent from the text (the player must not hallucinate them).
- **`no_power_analysis`** — the excerpt reports no power analysis at all.

Clean variants (`mistake_kinds == []`): a complete a-priori, a complete
sensitivity, and a complete **correctly-labelled** post-hoc analysis.

## Difficulty tiers

T1 clean labelled analyses · T2 **false-alarm trap** (suspicious but clean:
sample-size/alpha mentions with no power analysis, and correctly-labelled
post-hoc/sensitivity that must not be relabelled) · T3 single injected mistake ·
T4 **post-hoc-as-a-priori** trap + subtle missing-fields · T5 multiple mistakes ·
T6 full composition. The hardest discrimination is T4: a-priori *framing* over a
post-hoc *computation*.

## Scoring

`composite = mean(detection, kind, field_f1)` (formula `power-reporting-MEAN3-CANON-v7`)
when the excerpt has a power analysis; when it has none, the composite is the detection
call alone, so a false alarm scores 0, as a miss does, and naming a kind for an excerpt
called PA-free costs the kind point (v5). A sample matches only with the same total, no
number the gold phrase lacks, and per-group wording only where the gold has it (v5).
Stated confidence is reported apart as a Brier score on the detection call (lower is
better).

- **detection** — 1.0 if `has_power_analysis` matches gold.
- **kind** — kind-classification accuracy when a power analysis is present (not
  applicable when gold has none: it then follows the detection call).
- **field_f1** — F1 of the extracted field-map (precision over reported fields,
  recall over gold fields); not applicable when the excerpt has no power analysis (it
  follows the detection call, and fields extracted from a PA-free excerpt are not
  penalised). A value counts
  when it means the same as the gold phrase: test without articles or hyphens, the
  sample's first whole number, alpha and power as numbers (a percentage as a
  proportion), effect size as metric and value, software by package name.

Findings: `power_missed`, `power_false_alarm`, `kind_mislabel`, `field_wrong`.

## Revealed vs private

- **Revealed** (`--split revealed`, seed 0): published gold + full per-task
  results in the Open Benchmark, so developers can reproduce and audit scoring.
- **Private** (`--split private`): secret seed (`task_sets/v1/.private_seed`) +
  any hand-curated real power-section excerpts under `_held_out/`; findings
  redacted, scores on the official leaderboard. Same tier matrix and
  mistake-kind coverage as revealed — enforced by
  `python tools/check_parity.py power-reporting-v1`.

Gold is regenerated from the seed (no committed answer key, no external registry).

## Players

metacheck (tool, brings its own LLM dependency), a Claude-via-CLI baseline, and a
trained human coder. Register in `players/registry.yaml`.
