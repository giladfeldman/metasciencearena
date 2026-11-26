## 2026-11-16 — debt-100 text stream
- Unrequested extra keys no longer void an answer: every `additionalProperties: false` left in the output schema was removed (d-8e42cf; the 2026-11-08 sweep d-123688 had missed it here). Re-validating every stored output_schema_violation record of this arena against the loosened schema made none valid, so no stored score changes. Lint: `arenas/test_output_schema_lint.py`.

## 2026-11-12 — scoring-validity probe; extra keys no longer void an answer (d-2fb915, d-123688 class)
- `validity_probe.py` added: oracle, the link forms the prompt treats as the same registration (www, no scheme, trailing slash, the OSF registration DOI), upper-cased fields, a hedged confidence (all must score as the oracle); one corruption per graded field (view-only link, wrong platform, each of the four fields wrong; each must lower the mean); the flipped detection call (must score 0 on every task); two strategies that never read the text (always none, always OSF with nothing extracted).
- The probe found the d-123688 defect here: `additionalProperties: false` on the answer object zeroed a correct answer that adds an unrequested key (40 of 40 tasks). Removed at that level, as in the 15 arenas of 2026-11-08. No stored answer was rejected for an extra key, so no score changes and no rescore.

## 2026-11-11 — formula prereg-extraction-DETxPLATxLINKxFIELD-v2 (debt-radar; d-76d165, d-3c3cbf)
- 1 - |confidence - correct| out of the composite; confidence reported apart as a Brier score.
- The canonical link is graded when gold and player both found a preregistration (an OSF DOI equals osf.io/<id>; a ?view_only link is not canonical); new finding `link_wrong`. composite = detection x platform_acc x link_acc x field_f1.
- Declared rescore (`scripts/rescore_formula.py`; run_ids kept, each record's `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-11-replaced/`; public records only, held-out records keep their stored score). Consult: `docs/consults/2026-11-11-scoring-batch/` (tier 2, Sonnet). Task set v1: 1000 records, 25 players (0 errored), mean of player means 0.9416 -> 0.9946; 24 players change rank.

## v1 (2026-07-01) — broaden integrity-abuse taxonomy (in-place)
- Added 3 real preregistration-integrity failure modes from the AbusingPreReg
  Tier-D taxonomy, each with a matched confusable CLEAN look-alike:
  - viewonly_instead_of_doi (module 13): registration linked only via an
    anonymized OSF view-only URL (osf.io/<id>/?view_only=<token>) instead of the
    canonical link. Gold: found=True, platform osf, canonical osf.io link, fields
    present. Clean twin: the canonical OSF registration DOI
    (doi.org/10.17605/OSF.IO/<ID>).
  - embargoed_at_publication (module 12): registration referenced but still
    embargoed at publication. Gold: found=True, platform osf, but all four fields
    unrecoverable (null). Clean twin: an embargo that lifted before publication
    (fields public).
  - withdrawn_still_cited (module 17): a withdrawn tombstone registration still
    cited as pre-registered. Gold: found=False (no usable plan) despite the text
    claiming pre-registration and showing a dead link. Clean twin: a live
    registration cited correctly.
- Injected kinds 3 -> 6; clean controls now include doi_clean / embargo_lifted /
  live_cited (added to T1 and paired beside their abuse in T4).
- n_tasks 28 -> 40 (T1 5, T2 4, T3 6, T4 7, T5 7, T6 11). Form placement stays
  index-cycled (seed-free), so revealed/private parity is EXACT — count_tolerance
  tightened 0.2 -> 0.
- Player prompt extended with the three judgment calls (withdrawn->false;
  embargoed->found-but-null-fields; OSF DOI & view-only links are still platform
  "osf", recover the canonical link). Drift-guarded by a test. No output-schema
  enum change (the player never emits the abuse kind; platform stays osf/aspredicted).
- Scorer unchanged: the four existing categories (prereg_missed,
  prereg_false_alarm, platform_mislabel, field_wrong) already cover the new modes.

## v1 (2026-06-06) — initial task set
- Field-map arena: find a paper's preregistration link (OSF/AsPredicted) and
  extract {hypotheses, design, sample_size, analysis_plan}.
- 6 studies, 6 difficulty tiers, 28 tasks.
- Injected mistakes: no_prereg, prereg_plaintext, wrong_platform_schema; clean
  variants are a structured OSF reg and a structured AsPredicted reg.
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed
  + real holdout). Deterministic mistake-kind assignment → parity by construction.
- Gold regenerated from seed (registry-free).
