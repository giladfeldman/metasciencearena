## 2026-11-16 — debt-100 text stream
- formula `reference-integrity-F1xKIND-v3` (pass bars in arena.yaml moved with it): precision, recall and kind_accuracy: a component whose denominator is empty is reported as n/a (None), not 1.0; a clean task left unflagged is still a correct true negative, so primary is unchanged and no stored score moves (d-c011d5, d-e13da3). Test: `tests/test_zero_denominator_components.py`.

## v2 (staged 2026-11-12, not run, not published) — verified catalogs, replication-aware key, no answer cues (d-e05f73, d-4010ed)
- **Wrong records (d-e05f73).** Crossref check of every v1 catalog record (`tools/verify_catalog_crossref.py`): 5 of 23 fail. The Heliyon and PLOS ONE "clean" controls are other papers; the SICI control DOI does not resolve (404); ref_signal_noise's DOI is a 1966 Physics Today item; ref_power_pose's title is truncated. v2 uses new catalogs (`references_v2.yaml`, `clean_controls_v2.yaml`): 29 of 29 records match Crossref on title, first author and year (`crossref_v2.json`). v1 catalogs are unedited.
- **Replications (d-4010ed).** v1 keyed famous originals clean when listed without their replication. In v2 every original with a `known_replication` is listed beside it, unless `replication_uncited` is the injected issue; the replication is itself clean. Every catalog record declares a replication or "not applicable: <why>". Each replication's own Crossref/OpenAlex record calls it a replication (`evidence`). Dropped from v1: grit and glucose (their "replications" are meta-analyses), power pose (its replication cannot be verified from registry text), the 1972 marshmallow study (Watts 2018 replicates Shoda 1990, which v2 uses), and the originals whose replication status is contested.
- **Answer cues.** v1 inputs gave the answer away: a "Mismatch, X." author and a "(revised)" title marked every metadata_mismatch, and a `cc_` id prefix marked every clean control. A cue-only classifier trained on v1 seeds flags 19 test items at precision 1.0 (base rate 0.22) and marks 60 test items clean without error. v2: reference ids are opaque (`R<nn>`); metadata_mismatch miscopies the first author (another catalog author) or the year; author lists are capped at four (a six-author list occurred only on clean records). The same classifier finds no cue on v2.
- **Prompt** `players/prompts/reference_integrity_v3.txt` (from v2): defines each kind as v2 generates it; confidence sentence unchanged.
- **Tests** `tests/test_task_set_v2.py` (18). Watched failing: 12 against v2 generated with v1 behaviour, 3 catalog tests against the v1 catalogs.
- v1 unchanged: committed gold byte-identical and fingerprint `sha256:5b0ab42d...` reproduces.
- Pass bars proposed for v2 in arena.yaml (`pass_bars`), awaiting owner approval; v2 cannot be scored before that.
- difficulty.yaml T2 no longer claims look-alikes the generator never made (reordered initials, DOI suffixes, uncited-looking references).

## 2026-11-11 — formula reference-integrity-F1xKIND-v2 (debt-radar; d-76d165, d-054083)
- Calibration (1 - ECE) out of the composite: among players who were all right, stated confidence set the order. Confidence is reported apart as a Brier score; a missing confidence counts as none, not 0.
- A flag for a reference id the input does not contain is a false positive (v1 ignored it). Tests: `test_confidence_is_reported_apart_and_never_changes_primary`, `test_phantom_flag_lowers_a_perfect_answer`.
- Declared rescore (`scripts/rescore_formula.py`; run_ids kept, each record's `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-11-replaced/`; public records only, held-out records keep their stored score). Consult: `docs/consults/2026-11-11-scoring-batch/` (tier 2, Sonnet). Task set v1: 600 records, 24 players (0 errored), mean of player means 0.5637 -> 0.6476; 18 players change rank.

## 2026-11-08 — an unrequested extra key no longer voids an answer (d-123688)
- The answer format no longer rejects an extra key on the answer object or on a record (`additionalProperties: false` removed at those two levels; maps whose keys the prompt lists stay strict). No prompt forbade extra keys, so a correct answer with a `note` scored 0 (Sonnet 5.5, tier-3 consult). Test: `framework/tests/test_scoring_validity.py::test_an_unrequested_extra_key_does_not_zero_a_correct_answer`.
- No stored answer was zeroed for an extra key (counted over every current run file), so no score changes.

## v1 (2026-07-01) — broaden taxonomy: invalid_doi, predatory_source, tortured_phrase
- Added 3 real, less-synthetic injected issue kinds from the citation-integrity
  failure-mode catalog (scimeto, referencecheck, torturedcheck):
  - `invalid_doi`: the DOI is structurally malformed / non-resolvable (dropped
    "10." prefix, letter-O-for-zero, truncated suffix). Clean twin: a VALID DOI
    that legally contains parentheses / angle-brackets / colons (e.g. an
    old-style Wiley SICI DOI) — must NOT be flagged.
  - `predatory_source`: the venue is a predatory / hijacked journal. Clean twin:
    a legitimate but small / broad-scope / mega-journal (Heliyon, PLOS ONE).
  - `tortured_phrase`: the title carries a paper-mill synonym-swapped paraphrase
    ("irregular timberlands" for "random forests"). Clean twin: genuine domain
    jargon / eponyms ("The Hungarian method", "Idiot's Bayes").
- Issue kinds 6 → 9; tasks 19 → 25 (T3 now cycles all 9 kinds; T4 adds 3 subtle
  defect-beside-its-confusable-clean-twin tasks). All assignment stays
  index-cycled/deterministic, so revealed & private remain in parity (categories
  match, count_tolerance 0). New kinds added to output schema enum AND the player
  prompt; a drift-guard test asserts both. Every reference now carries a `venue`
  field (added to input schema) so predatory_source is a same-shaped comparison.
- New catalog: `catalogs/clean_controls.yaml` (the confusable honest-twin pools).

## v1 (2026-06-06) — initial task set
- metacheck-style arena: per-reference integrity checking (retraction, metadata
  mismatch, dangling cited/uncited, missing replication, miscitation).
- 6 injected issue kinds, 6 difficulty tiers, 19 tasks.
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed
  + real holdout). Deterministic issue-kind assignment → parity by construction.
- Gold regenerated from seed (registry-free).
