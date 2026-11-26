## 2026-11-17 — an answered free-gateway 503 is the model's own failure (d-c378de)
- The free gateway answers HTTP 503 `pool_exhausted` both when every provider refused
  (`provider_side: true`: transport, excluded from the mean) and when the model ANSWERED and the
  answer was unusable (`provider_side: false`, attempt outcome `answered`: cut off at an output
  ceiling, or invalid JSON). Since 2026-11-16 both were read as transport, so the 2026-11-16 retry
  re-sent 6 published answers that were the model's own. Measured over every arena: 666 refusals,
  26 answered 503s; 6 of the 26 sat in published records, all in this arena.
- Groq gpt-oss-20b, `pdv3-t6-6-s0` (invalid JSON): the re-sent answer is undone and the first
  attempt restored, scored 0 because other players scored the task (d-24a295: a format failure is
  never re-sent). Mean 0.831 -> 0.811. Previous file: `runs/v3/_archive/2026-11-17-resampled/`.
- Nemotron 3.5 Super VL (`pdv3-t5-9`, `t6-29`, `t6-30`, `t6-34`) and Ministral 3B (`pdv3-t6-1`):
  answers cut off at OUR 8,192-token ceiling were re-asked once at the same ceiling and the second
  answers are published. They stay: a cut-off at our ceiling below the model's maximum is our
  artefact and a re-ask is the declared remedy (check C6; precedent Haiku max, 2026-11-16). Had
  the 4 Nemotron tasks scored 0 its mean would be 0.810 instead of 0.889; dropped, 0.900.
- The rule lives in `framework/timeouts.py::is_gateway_model_answered` (mirrored in
  `leaderboard-app/scripts/lib/unscoreable.mjs`, pinned by the parity test) and is applied by
  every reader of the error string: the transport rule, `retry-failed` (settles the task; a
  cut-off is re-asked only with `--include-truncated`), C6, C7 and `run_health`. The adapter now
  raises `GatewayModelAnsweredError` / `GatewayTruncatedError` so the class survives held-out
  redaction. Tests: `framework/tests/test_gateway_answered_class.py`, each watched failing.
## 2026-11-16 — debt-100 text stream
- formula `prereg-deviation-F1xKIND-v3` (pass bars moved with it; no v3 record exists): precision, recall and kind_accuracy are n/a (None), not 1.0, when their denominator is empty (d-c011d5). Primary unchanged. Test: `tests/test_zero_denominator_components.py`.
- Validity probe now probes task set v3 (d-3cc7d9): corruptions `subtle_called_consistent` and `reworded_consistent_flagged` (both lower the mean), and TRIVIAL strategies `all_consistent`, `coin` (pass) and `all_deviation_own_kind`, which scores 0.621 > the 0.6 ceiling: flag-all detection F1 at a 30-70% deviation share, with kind_accuracy free because each dimension has one kind. Held as a strict xfail; the approved v3 `primary` bar (0.73) sits 0.10 above it. `beats_no_effort` can now be evaluated.
- v1's `complete_cases_equals_listwise` probe case removed: on v3, which the probe loads, it touched 0 of 40 tasks, so its strict xfail hid a vacuous check. v3 does not share the defect; the v1 catalog keeps it (v1 superseded and withdrawn from ranking; d-611c85). `primary_outcome_switch_as_outcome_switch` stays a known defect on v3 (5 tasks, oracle mean 0.97): the v3 prompt lists both kinds after "like:" and never maps them to dimensions.

## v3 — CURRENT (2026-11-12) — narrative short papers, harder answer mix
- Owner, 2026-11-12, after Hackathon 1 (Blocks C and D used v1 tasks): "WAY too easy", the paper
  "doesn't look like a real paper", too many "consistent" rows. v1 tasks were 16 one-line sentences
  matched line by line, each drawn from a different study, with 0-3 of 16 deviating.
- v3 (`generator_v3.py`, `catalogs/v3_studies.yaml`): one coherent study per task (10 studies, 5 with
  follow-ups), an OSF-style preregistration and a short APA-style paper (Abstract to Discussion);
  8-10 dimensions per task; 30-70% deviate (measured on seed 0: 0.30-0.67, mean 0.46); about half of
  the deviations subtle (changed cut-off, stopping rule, age limit, tail, disclosed change); every
  consistent dimension reworded, about half as look-alike traps. Numbers follow from the paper's own
  choices; every t/F/r p is computed from the printed statistic (checked against scipy).
- The plan-quality dimensions now sit where the prompt says: results leakage and an unresolved
  contingency are defects of the PREREGISTRATION; directionality is an exploratory aim reported as a
  prediction.
- Prompt `players/prompts/prereg_deviation_v3.txt` (= v2 plus a paragraph on full documents);
  schema `schemas/v3/` (= v2, nullable summaries). Scorer and formula unchanged.
- v1 superseded (kept, scores and human answers on it unchanged). v2 never released; v3 replaces it.
- NOT comparable with v1. Every player must be re-run on v3 before the board shows it.
- The two v3 arms are NOT like for like: the 14 Claude API players run with adaptive thinking and free-text answers at 16,000 / 64,000 (max effort) / 128,000 (Haiku max) output tokens; the 12 free-gateway players run at temperature 0 in JSON mode with 8,192 output tokens (32,000 for gemini-3-flash-preview). Compare within an arm first (registry.yaml `*-pdv3` entries).
- Coherence: four blind rounds (a fresh model given only the two documents and the prompt, gold
  hidden) agreed with gold on 87/87, 88/89, 91/91 and 90/90 judgements. Each round's contradictions
  were fixed as one class (a sentence that another part of the documents does not support):
  headline vs interaction significance, interaction and moderator df, an added arm vs per-condition
  counts, allocation ratio and by-week schedules, every named analysis reported, the statistic the
  Method names, d / Welch df / CI recomputing from the printed numbers (90% CI for one-tailed tests),
  2:1 allocation in the cell sizes, analysed N after every removal, participant counts after every
  exclusion, change-score results, one primary outcome and its own baseline covariate, wording that
  follows significance ("not supported", never "contrary" for a non-significant predicted sign),
  added moderation hypotheses tested, moderators measured in both documents, complete cases worded
  as missing-data handling, summed vs averaged scores, tense of population phrases, possible values
  for every outcome. `tests/test_task_set_v3.py`: 48 tests; every class test was watched failing
  with its fix undone (47 mutations, all caught).
- Fingerprint `sha256:0760fee4…` (both splits). The 128-bit private seed minted 2026-11-13 (fingerprint `c8e599b3…`) was lost with the worktree that held it (gitignored file); every remaining copy was the weak 2026-11-12 seed. Re-minted 128-bit 2026-11-16 with the owner's approval; no private-split task had been used. The revealed split (seed 0) is unchanged, so the v3 run records, whose env files carry `c8e599b3…`, were made on exactly these revealed tasks.
- /ship review round 5 (2026-11-13; second model: Sonnet, class-briefed), same class, 7 members fixed before release: scoring rewritten to 'sum of' with measurement gold consistent; two different statistics for one interaction when an added claim names the study's own moderator; missing-data % vs endpoint completion %; three-arm contrast df = N - 4 when N mod 3 = 2; transformation sentence naming the outcome no longer analysed; alternate allocation called 'randomised'; a plan denying its own z-standardisation (and no log of scores that can be negative). 6 tests, 10 mutations, all caught. Gold labels unchanged; document text changed in 32 of 40 revealed tasks. Review attempt 2 (Sonnet seat, class-briefed): 3 more members fixed: an added moderation claim whose variable neither document measured (catalog `claim_measure`); 'log-transformed response times' over a switched accuracy outcome; p in [.0495, .0505) printed as '.050' and CI bounds printed as 0.000 (now shown to the decimal that decides the side of alpha). 3 more tests, every mutation caught. Review attempt 3 (Sonnet seat on seed 7, class-briefed): 1 more member fixed: 'one-tailed, because the direction of the effect had been predicted' next to a paper H1 naming the opposite direction (3 studies with a flipped main effect, 3.2% of tasks) now reads 'one-tailed, in the direction of the preregistered prediction'. 1 test, mutation caught. Gold unchanged.
- Pass bars (arena.yaml `pass_bars`, schema pass-bars-v2, task set v3): reference answer scores 1.0 on all 40 revealed tasks (instrument, evidence in pass_bars_evidence/v3.json); run completeness and provenance; answer coverage 36/40; primary reference point 0.73 = best no-effort strategy (flag every dimension: 0.621) + 0.10, rounded up. Approved by the owner 2026-11-13 before any v3 score. Prompt v3 also carries main's confidence definition (P(your verdict is correct)).

## 2026-11-11 — formula prereg-deviation-F1xKIND-v2 (debt-radar; d-76d165)
- Calibration (1 - ECE) out of the composite; confidence reported apart as a Brier score; a missing confidence costs nothing. Test: `test_confidence_is_reported_apart_and_a_missing_one_costs_nothing`.
- Declared rescore (`scripts/rescore_formula.py`; run_ids kept, each record's `instrument.rescore` names the previous formula and score, previous files in `runs/v1/_archive/2026-11-11-replaced/`; public records only, held-out records keep their stored score). Consult: `docs/consults/2026-11-11-scoring-batch/` (tier 2, Sonnet). Task set v1: 1104 records, 24 players (42 errored records keep their 0), mean of player means 0.7760 -> 0.8307; 14 players change rank.

## 2026-11-08 — an unrequested extra key no longer voids an answer (d-123688)
- The answer format no longer rejects an extra key on the answer object or on a record (`additionalProperties: false` removed at those two levels; maps whose keys the prompt lists stay strict). No prompt forbade extra keys, so a correct answer with a `note` scored 0 (Sonnet 5.5, tier-3 consult). Test: `framework/tests/test_scoring_validity.py::test_an_unrequested_extra_key_does_not_zero_a_correct_answer`.
- Stored answers affected: 3 v1 records were zeroed for extra keys; 2 also miss required keys and stay 0 under either rule; 1 (claude-opus-5-prereg, pd-t3-15-s0, a stray `_` key) cannot be re-graded because neither its output nor its raw reply was kept (recorded 2026-09-01, before raw sidecars). It keeps its 0.

## v2 — UNRELEASED (built 2026-10-08) — optional summaries may be null
- Held off the version ladder: prereg-deviation is the human-evaluation arena, and
  releasing v2 changes the tasks human evaluators see and blocks scoring of v1 human
  answers. Owner decision pending.
- `registered_summary` / `paper_summary` are optional and unscored, but v1's schema
  typed them as plain strings and the prompt never said they were optional. A
  model that wrote null for "the preregistration says nothing here" had its whole
  answer rejected (35 records of cohere-command-r7b-prereg scored 0.0). v2's
  `schemas/v2/output.schema.json` allows null for both, and
  `players/prompts/prereg_deviation_v2.txt` says they are optional (owner decision
  2026-10-07, debt d-603203; Sonnet consult in
  docs/consult/2026-10-07-prereg-r7b-null-summary/).
- Scorer and dimensions unchanged. v2 task ids are `pdv2-…`; the private split's
  ids carry no seed (`…-private`).
- NOT comparable with v1: a fresh task draw and a changed prompt. v1 stays published.

## v1 (2026-06-29) — AbusingPreReg taxonomy broadening (in-place)
- +4 dimensions / deviation_kinds drawn from the AbusingPreReg detection modules,
  taking the arena beyond the "planned X vs reported Y" value-swap family into
  procedural-integrity failures the real detectors flag:
  - `posthoc_results_leak` (module 2, Temporal Anomaly): results-language leakage
    ("as expected", "confirmed our hypothesis") in what should be a forward plan.
  - `unresolved_contingency` (module 5): an "if X then Y" whose trigger/action is
    vague ("if assumptions are violated we will use an appropriate alternative").
  - `nondirectional_as_confirmatory` (module 6, Hypothesis Quality): an
    exploratory/non-directional aim reported as a confirmed directional hypothesis.
  - `maineffect_to_interaction` (module 9, Reg-Pub Deviation): the focal test is
    reframed from a pre-specified main effect to an interaction.
  Each ships a confusable clean control (resolved contingency, plainly-predicted
  direction, disclosed exploratory interaction) so the T2/T4 traps stay hard.
- 16 dimensions, 6 difficulty tiers, 46 tasks (was 12 dims / 38 tasks). Parity
  holds at count_tolerance 0 (every kind in both splits). Gold regenerates from
  seed; the deterministic generator is the gold oracle for this AI-only arena.

## v1 (2026-06-06) — initial task set
- Flagship regcheck-style arena: prereg↔paper deviation detection.
- 12 dimensions (10 general + 2 clinical-trial), 6 difficulty tiers, 38 tasks.
- Dual-benchmark from day one: revealed (committed seed 0) + private (secret seed
  + real holdout). Deterministic deviation/kind assignment → parity by construction.
- Gold regenerated from seed (registry-free).
