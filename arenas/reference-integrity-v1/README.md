# reference-integrity-v1

**Challenge:** Given a paper's reference list and the set of in-text citation
markers, judge — per reference — whether it has an *integrity* problem, and what
*kind*. This is about INTEGRITY, not parsing or linking (see
`pdf-reference-parsing-v1` / `pdf-citation-matching-v1` for those). Modeled on
[metacheck](https://github.com/)'s `ref_*` integrity modules.

This arena is built on Meta Science Arena's revealed/private dual-benchmark framework
(see `contract/README.md` → "Revealed/private dual benchmark").

## Input → output

- **Input** (`schemas/input.schema.json`):
  `{references: [{reference_id, authors, year, title, doi, venue, cited_in_text}],
  in_text_marker_ids: [...]}`.
- **Output** (`schemas/output.schema.json`):
  `{records: [{reference_id, issue_kind, flagged, confidence}]}` — one record per
  reference (`issue_kind` is null when `flagged=false`). A `dangling_missing`
  marker is flagged on its `in_text_marker_id`.

## Injected issue kinds

`retracted` (the DOI carries a retraction marker the arena injected — the arena
KNOWS, since it injected it; no live database), `metadata_mismatch` (an
author/year/title altered away from the canonical value the generator stores),
`dangling_uncited` (a reference listed but never cited in the body),
`dangling_missing` (an in-text marker id with no matching reference),
`replication_uncited` (an original whose known replication is absent from the
list), `miscitation` (a reference whose listed attribution is a known-wrong
year/title), `invalid_doi` (a structurally malformed / non-resolvable DOI),
`predatory_source` (a predatory/hijacked venue swapped for the reputable one),
`tortured_phrase` (a paper-mill synonym-swapped title). Clean references have
none. Every new kind ships a **confusable clean twin** (a valid-but-unusual DOI,
an obscure-but-reputable venue, legitimate jargon) in `catalogs/clean_controls.yaml`
that a good player must NOT flag. See `catalogs/references.yaml`.

**Task set v2 (staged 2026-11-12, not yet run or published):** reads
`catalogs/references_v2.yaml` and `catalogs/clean_controls_v2.yaml`, whose every
record was checked against Crossref (`tools/verify_catalog_crossref.py`, snapshot
`catalogs/crossref_v2.json`); lists every original beside its published replication
unless `replication_uncited` is the injected issue; gives references opaque ids
(`R<nn>`); and miscopies the first author or the year for `metadata_mismatch`.
Prompt: `players/prompts/reference_integrity_v3.txt`. v1 is unchanged.

## Difficulty tiers

T1 clean/simple · T2 **controls-only (false-alarm trap)** — includes the
confusable honest twins (unusual-but-valid DOI, obscure-but-reputable venue,
legitimate jargon) · T3 single injected issue (cycles all 9 kinds) · T4 subtle
issue placed beside its confusable clean twin · T5 multiple issues · T6 full
composition. The hardest discrimination is the clean twin vs the real defect: a
reference that *looks* odd is not necessarily flawed; an altered attribution,
malformed DOI, predatory venue, or tortured title *is*.

## Scoring

`composite = detection_f1 × kind_accuracy` (formula `reference-integrity-F1xKIND-v3`; v3, 2026-11-16: precision, recall and kind_accuracy are reported as n/a, not 1.0, when their denominator is empty, primary unchanged).
Detection F1 is over flagged vs not-flagged across references; a flagged record for a
reference_id the list does not contain counts as a false positive. `kind_accuracy` is
the fraction of correctly-flagged references given the right `issue_kind`. Stated
confidence is reported apart as a Brier score (lower is better) and never changes the
composite. Findings: `integrity_missed`,
`integrity_false_alarm`, `kind_mislabel`.

## Revealed vs private

- **Revealed** (`--split revealed`, seed 0): published gold + full per-task
  results in the Open Benchmark, so developers can reproduce and audit scoring.
- **Private** (`--split private`): secret seed (`task_sets/<version>/.private_seed`) +
  any hand-curated real reference lists under `_held_out/`; findings redacted,
  scores on the official leaderboard. Same tier matrix and issue-kind coverage as
  revealed — enforced by `python tools/check_parity.py reference-integrity-v1`.

Gold is regenerated from the seed (no committed answer key, no external
registry).

## Players

metacheck (tool, brings its own dependencies), a Claude-via-CLI baseline, and a
trained human coder. Register in `players/registry.yaml`.
