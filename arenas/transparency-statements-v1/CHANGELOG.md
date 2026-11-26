## 2026-11-16 — debt-100 text stream
- formula `transparency-statements-FIELDxURL-TXT-v3`: precision, recall and url_judgement: a component whose denominator is empty is reported as n/a (None), not 1.0; a clean task left unflagged is still a correct true negative, so primary is unchanged and no stored score moves (d-c011d5, d-e13da3). Test: `tests/test_zero_denominator_components.py`. Unrequested extra keys no longer void an answer: every `additionalProperties: false` left in the output schema was removed (d-8e42cf; the 2026-11-08 sweep d-123688 had missed it here). Re-validating every stored output_schema_violation record of this arena against the loosened schema made none valid, so no stored score changes. Lint: `arenas/test_output_schema_lint.py`.

## 2026-11-11 — formula transparency-statements-FIELDxURL-TXT-v2 (debt-radar; d-76d165, d-3c3cbf, d-6e82a9)
- Calibration (1 - ECE) out of the composite; confidence reported apart as a Brier score over the six fields.
- A field is right only if its flags AND the text the prompt asks for match: the copied statement for coi/funding (a shared run at least half the union, so a fragment or a whole-paragraph quote is not a copy) and the quoted url for data/code/materials/prereg (case, scheme, www., dx. of dx.doi.org and trailing punctuation ignored). New findings `statement_misquoted`, `url_misquoted`. v1 graded only the booleans, so a fabricated statement or a wrong link scored 1.0.
- The identifier-shortcut probe now passes (d-6e82a9).
- Declared rescore (`scripts/rescore_formula.py`; run_ids kept, each record's `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-11-replaced/`; public records only, held-out records keep their stored score). Consult: `docs/consults/2026-11-11-scoring-batch/` (tier 2, Sonnet). Task set v1: 891 records, 27 players (0 errored), mean of player means 0.8337 -> 0.9093; 22 players change rank.

## 2026-11-08 — an unrequested extra key no longer voids an answer (d-123688)
- The answer format no longer rejects an extra key on the answer object or on a record (`additionalProperties: false` removed at those two levels; maps whose keys the prompt lists stay strict). No prompt forbade extra keys, so a correct answer with a `note` scored 0 (Sonnet 5.5, tier-3 consult). Test: `framework/tests/test_scoring_validity.py::test_an_unrequested_extra_key_does_not_zero_a_correct_answer`.
- No stored answer was zeroed for an extra key (counted over every current run file), so no score changes.

## v1 (2026-07-01) — broadened injected-mistake taxonomy (in-place)
- Added three real, less-synthetic failure modes (from the transparency/citation
  failure-mode catalog), each with a matched CLEAN CONTROL look-alike:
  - `false_open_claim` — an open-practices field (data/code/materials) ASSERTS
    openness ("All data are openly available in a public repository.") but quotes
    NO link. Gold: available=False, on_request=False, url=None. Look-alike: a genuine
    openness claim WITH a real link (the only differentiator is link vs no-link).
  - `false_prereg_claim` — "This study was preregistered prior to data collection."
    with NO registry link/ID. Gold: prereg available=False, url=None. Look-alike: a
    real registration link.
  - `funding_on_request` — a funding line that defers disclosure ("funding details
    are available on request") instead of naming a source: NOT a real funding
    statement. Gold: present=False. Look-alike: a genuine "no external funding"
    declaration (present=True), now seeded into the T2 false-alarm trap.
- MISTAKE_KINDS grows 4 → 7; assignment stays index-cycled / deterministic
  (seed-independent structure), so revealed & private hit the IDENTICAL matrix —
  parity is now enforced at count_tolerance 0.
- n_tasks 23 → 33 (T1:3 + T2:3 + T3:7 + T4:13 + T5:5 + T6:2). n_mistakes axis max
  4 → 5 (T6 task 0 injects five field-disjoint kinds). T6 restructured so the two
  tasks' kinds are field-disjoint (missing_funding vs funding_on_request never
  co-occur) and their union spans all seven kinds.
- No scorer change: the new kinds are expressed purely through existing field
  states (a fooled player marks the field present/available and is penalised with
  statement_false_positive + a field-accuracy drop). The player prompt
  (players/prompts/transparency_statements.txt) was extended to teach the three
  modes (untestable-kind guard). No output-schema enum exists to extend.

## v1 (2026-06-06) — initial task set
- metacheck-style field-map arena: transparency-statement detection/extraction.
- Six transparency fields (COI, funding, data, code, materials, prereg), 6
  difficulty tiers, 23 tasks.
- Four injected mistake kinds: missing_coi, missing_funding,
  data_on_request_not_real, placeholder_url. Cycled deterministically (index-driven)
  so both splits cover every kind.
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed +
  real holdout). Deterministic mistake-kind assignment → parity by construction.
- Gold regenerated from seed (registry-free).
