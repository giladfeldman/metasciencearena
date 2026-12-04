## 2026-11-28 — consult round: v1 miscitation items re-ruled, v3 bars withdrawn from approval
Consult round `docs/consults/2026-11-28-stage1-text-repair/round/` (Sonnet + Sol). Each finding reproduced here on public seeds (scripts in `docs/consults/2026-11-28-stage1-text-repair/repro/`).
- **Item rulings (d-a8533b).** The 4 v1 references keyed `miscitation` carry the right DOI with another paper's title and year. The v1 and v2 prompts define miscitation as a reference cited for a claim its metadata does not support, and the tasks give no claims, so under the prompt these are metadata mismatches. Re-ruled `miskeyed` (fixed_in v3, whose prompt defines miscitation as the wrong work at the DOI): ri-t3-5-s0, ri-t5-1-s0, ri-t6-0-s0, ri-t4-1-s0. This session had first ruled them key_correct on the flag alone; both seats disagreed, and the prompt text settles it. Item analysis: 0 items under review; 7 miskeyed fixed in a later task set. v1 scores are unchanged; disclosed in v1 `known_defects`.
- **v3 is not approvable as drafted.** Three shortcuts reproduced: (1) an exact lookup of each rendered reference learned from public seeds 1-6 scores 0.699 on seed 0 and 0.685 on seeds 7-12 (all-clean 0.240), because every seed and the private split draw on one catalog (d-82e68c); (2) the predatory twins share two name prefixes ("Global Journal of", "International Journal of Advanced"): precision 1.00, recall 0.83 for predatory_source, and every venue of 68+ characters is predatory (d-06f187); (3) the task id and header carry the tier and issue count (d-f831a3). `pass_bars.proposed_v3` stays recorded, its status says not for approval; a v4 is needed.
- **v1 disclosure (d-82e68c).** v1 `known_defects` names the shared-catalog memorisation route.

## v3 (minted 2026-11-28, DRAFT: not played, not published) — registry-checked predatory twins (d-d13661), no-effort strategies in the probe (d-b4d75d)
- **Mechanism (d-d13661).** A value the generator invents as a defect can coincide with a real record, so the key calls a correct reference wrong. Class checked on v2 against registries (OpenAlex, Crossref, the doi.org handle API), each member with a control that came out the other way: predatory venue names, 1 of 2 is a real journal ("Global Journal of Medical Sciences and Clinical Research", ISSN 3139-857X in both registries); invalid-DOI corruptions, 0 resolve (controls 16/16); shifted years, 0 equal a registry date of the work (16/16); substituted first authors, 0 are authors of the work (16/16); tortured titles, 1 of 3 ("Profound learning") is also a real, unrelated title, which leaves the reference wrong at its DOI (a kind ambiguity, logged).
- **Second mechanism (floor card).** With two twins, the 79-character one was the only venue that long: the best "venue length >= c" rule found predatory_source at F1 0.545 (12 hits, 0 false alarms) on v2.
- **Fix.** `catalogs/references_v3.yaml` = v2 plus ten invented predatory twins in the declared naming pattern, lengths 42-79, each absent from OpenAlex and Crossref by exact normalised title while every real venue is found by the same lookup (`tools/check_invented_venues.py`: exits 1 on v2, 0 on v3; record `catalogs/venue_registry_v3.json`). `catalogs/clean_controls_v3.yaml` = v2 plus four real long-named "International Journal of ..." venues (clean twins). All 33 records match Crossref (`catalogs/crossref_v3.json`). Venue-length F1 0.545 -> 0.378. Same prompt (`reference_integrity_v3.txt`), matrix, kinds and scorer as v2; v2 stays a draft, unedited, under its approved bars.
- **Probe (d-b4d75d).** `validity_probe.TRIVIAL` now declares all-clean, flag-all (kind retracted) and a seeded coin. Mean over the 25 revealed tasks: v1 0.240 / 0.034 / 0.057; v2 0.240 / 0.029 / 0.029; v3 0.240 / 0.026 / 0.036. Test `tests/test_probe_trivial.py` (watched failing before TRIVIAL existed).
- **Bar metrics.** `bar_metrics.py` identified controls from the v2 catalogs only, so the four new v3 venues fell out of `controls_left_unflagged` (123 of 127 control occurrences counted over both splits). It now reads the v2 and v3 catalogs; v2's count is unchanged (59). Test `tests/test_task_set_v3.py::test_bar_metrics_count_every_v3_control` (watched failing).
- **Floor card (attack library, 2026-11-28).** No shortcut of the set itself: strongest learned rule tree2 on structural features 0.368 (v2 0.379); no id leak; path controls 1.0. The only flag is empty-object credit on the direct path (d-7989df, owned by the measurement stream).
- **Tests** `tests/test_task_set_v3.py`: every v2 check reruns on v3, plus the registry record, the real journal gone, venue length, pool sizes, reference answer 1.0 on 25 tasks, v1 and v2 keys untouched, fingerprint.
- **Pass bars** proposed for v3 (`pass_bars.proposed_v3`): the approved v2 bars re-pointed at v3, plus three instrument bars (invented venues unregistered, venue length, no-effort ceiling). v3 cannot be scored before the owner approves them.
- **v1 disclosure.** The current v1 entry now lists its key defects (d-ece24f): 19 of 25 revealed tasks are affected.

## 2026-11-28 — v1 item rulings (d-f07bc8, d-4c9b3b)
- 10 disputed v1 items ruled in `item_review.yaml`. key_correct (7): three year shifts (Crossref 1974, 2000, 2007 vs rendered 1977, 2003, 2008), one substituted first author, and three references whose title and year belong to another paper (power pose x2, anchoring); the flag is right in each, and the miscitation vs metadata_mismatch kind question is d-772a6b. miskeyed (3): the glucose original keyed replication_uncited on the strength of a re-analysis that is not a replication (the d-ece24f mechanism); fixed in v2. No score changes.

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
