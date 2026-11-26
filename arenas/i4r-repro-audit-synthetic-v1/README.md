# Replication-package audit, synthetic (Board S)

`i4r-repro-audit-synthetic-v1`. A player gets a paper, its README, its analysis script and its data
file, and returns findings `{"findings": [{"where", "claim", "evidence", "changes_conclusion"}]}`.
The scorer counts how many of the package's planted reproducibility errors the findings name.

**This is not an I4R product.** The Institute for Replication (I4R) did not build, review or endorse
it, and nothing it produces is an I4R audit. The task style and the pipeline players draw on I4R's
AI-audit-protocol (CC BY 4.0, `I4Replication/AI-audit-protocol` at commit `00501a78`, skill
`i4r-audit` 2.7.11, `baseline` 1.2.0). The CORE team runs every player listed here.

## Task set v1

One synthetic package, `noise_wm-001` (built by `framework/pkgforge`, seed 42), in two versions:

| Task | Twin | Planted errors |
|---|---|---|
| `i4rs-r-5baf3ccc3ed9` | error | 8 |
| `i4rs-r-51d117a1ce1c` | clean | 0 |

- **Where the files are.** The inputs and the gold live in article custody, at
  `$ARTICLE_REPOSITORY/ground_truth/i4r-pilot-2026-11/synthetic/noise_wm-001/`. They are never in
  this repository: no `_ground_truth.json` is tracked, not even for this revealed split.
- **Two sources, one set of hashes.** With `$ARTICLE_REPOSITORY` set, the generator reads custody and
  checks every file against that folder's `MANIFEST.json` (sha256). It refuses to run when a file is
  missing or changed, or when `verification.json` does not record `pass: true`; a configured but
  broken custody folder never falls back. Without custody (the public mirror, a Vercel build) it
  rebuilds the package with `framework/pkgforge` (family `noise_wm`, seed 42; the clean twin with no
  plants) and checks the result against the same hashes pinned in `generator.py` (`PINNED`; the gold
  by its canonical JSON). Both sources were checked equal, file by file and gold for gold, and give
  the same generator fingerprint. `REQUIRE_CUSTODY = True` forbids the rebuild.
- **Gold for the leaderboard.** `arena.yaml` declares `ground_truth_from: generator`, so
  `leaderboard-app/scripts/build-data.mjs` asks this generator for the gold at build time
  (`scripts/dump_arena_ground_truth.py`) and never reads a tracked file. A generator failure fails
  the build. The rebuild needs numpy and scipy.
- **Revealed only.** Cloud models (Claude Haiku, Sonnet and Opus 5.5, GPT-6 Luna, GPT-6.1 Sol) saw
  this package in the I4R pilot of 2026-11-06, so it cannot be held out. Every task is
  `split: revealed`, `visibility: public`. The private split emits nothing. `arena.yaml` declares
  this with `revealed_only` (a reason), which is what lets `framework/publish.py` classify the arena
  as publishable without a `.private_seed`; the declaration is refused if the arena also declares a
  private split or has a seed.

## Held-out slot (future vN, not built)

A held-out task set would work like this:

- `framework/pkgforge` builds new packages from a secret seed, kept in the gitignored
  `task_sets/vN/.private_seed`.
- The packages are stored in custody and declared through `benchmark_splits.private` in `arena.yaml`.
- `PRIVATE_PACKAGES_BY_VERSION` in `generator.py` names them.

**Does it matter that pkgforge is tracked and mirrored?** `framework/publish.py classify_arenas`
inspects only `arenas/<id>/`, so tracking pkgforge does not change this arena's classification.
The real problem is what pkgforge varies. The `noise_wm` family varies only its data with the seed.
The planted errors, and where they sit, are the same for every seed and are readable in the public
pkgforge source. A held-out package from that family would therefore not be secret. Before a
held-out set is built, pkgforge needs plants that vary with the seed, or a template kept private
(debt logged).

## Scoring

`scorer.py` is an exact port of the pilot's Board S scorer v3 (`pilots/i4r/board_s.py`). It uses
one keyword rule per planted error kind and a maximum one-to-one matching between planted errors
and findings.

- **Error twin.** `primary` = share of the 8 planted errors that were matched.
- **Clean twin.** `primary` = 1 when no finding has `changes_conclusion: true`, else 0. A `null`
  is counted separately (`n_conclusion_unstated`) and does not fail the twin.

**Cross-check of the keyword rules.** A blind Sonnet grader checked the rules (tier 2, two Claude
models; the session model was Opus 5.5). The grader and scorer v3 agreed on 32/32 planted-error
decisions for the single-call players and 24/24 for the pipeline runs. The records are
`rung5/crossmodel_grade.json` and `rung6-9/crossmodel_grade.json` in custody. This is agreement on
one package, not validity in general.

**Unit tests** (`tests/test_arena.py`) pin the port to the pilot's recorded results on the saved
answers:

- single-call players: Haiku 0.75, Sonnet 0.625, Luna 0.625, Sol 0.75;
- pipeline runs: variant 7/8, shipped baseline 8/8, shipped pipeline 7/8.

**Pass bars** are in `arena.yaml`. They were committed before anything was scored here: error-twin
recall ≥ 0.75, and clean twin = 1.0 on every trial.

## Results (run 2026-11-07)

Read the two twins separately. The leaderboard ranks over the tasks every ranked player ran. Since the
pipeline clean twins were taken off the board (below), that is the error twin only, so the leaderboard mean
is error-twin recall. Clean-twin results appear only in the table below, which is generated from the run files on
this board by `pilots/i4r/i4r_tables.py`.

| Player | Error twin, planted errors found (of 8), per trial | Clean twin, per trial |
|---|---|---|
| `i4r-pipeline-baseline-1-2-0` | 7 | pass |
| `i4r-pipeline-core-variant` | no answer 6 | — |
| `i4rs-anthropic-api-haiku-5-5-high` | 7 6 7 | fail fail fail |
| `i4rs-anthropic-api-haiku-5-5-low` | 5 5 4 | pass pass pass |
| `i4rs-anthropic-api-haiku-5-5-max` | no answer 8 7 | no answer no answer no answer |
| `i4rs-anthropic-api-haiku-5-5-medium` | 6 5 5 | pass pass fail |
| `i4rs-anthropic-api-haiku-5-5-xhigh` | 7 7 7 | fail fail fail |
| `i4rs-anthropic-api-opus-5-5-xhigh` | 7 7 7 | pass pass pass |
| `i4rs-anthropic-api-sonnet-5-5-xhigh` | 7 7 7 | pass pass pass |
| `i4rs-codex-gpt-6-1-sol-high` | 6 6 6 | pass pass pass |
| `i4rs-codex-gpt-6-1-sol-low` | 6 6 6 | pass pass pass |
| `i4rs-codex-gpt-6-1-sol-medium` | 6 6 6 | pass pass pass |
| `i4rs-codex-gpt-6-1-sol-xhigh` | 7 7 7 | pass pass pass |
| `i4rs-codex-gpt-6-1-terra-low` | 5 5 5 | pass pass pass |
| `i4rs-codex-gpt-6-1-terra-xhigh` | 6 6 6 | pass pass pass |
| `i4rs-codex-gpt-6-luna-high` | 5 5 5 | pass pass pass |
| `i4rs-codex-gpt-6-luna-low` | 5 4 3 | pass fail pass |
| `i4rs-codex-gpt-6-luna-medium` | 4 5 5 | pass pass pass |
| `i4rs-codex-gpt-6-luna-xhigh` | 5 6 5 | pass pass pass |
| `local-gpt-oss-20b-q8-i4rs` | 0 | pass |
| `metacheck-0-4-3-3-i4rs` | 3 | pass |

- **"no answer"**: the player returned nothing scoreable. For Haiku max, nothing came back within 128,000
  output tokens. The local model at high effort is off the board: our 81-minute read timeout stopped both twins before it
  answered (`runs/v1/_archive/2026-11-07-local-timeouts/`). For the CORE
  variant, the I4R skill's own Phase-1 stop on auditor sandbox denials.
- **Every clean-twin "fail"** is the same single finding: babble vs quiet at Bonferroni p = .130
  presented as changing the conclusion. That finding is defensible, so a fail here is a judgement
  about severity, not an invented error (debt d-f9365a: the rule is to be reworded).
- **Pipeline clean twins.** The full pipeline and the CORE variant are not scored on the clean twin. Their
  converted findings carry no conclusion flag, so they could not fail it. Both reports say the package
  reproduces. The records and the reason are in `runs/v1/_archive/2026-11-07-clean-twin-unmeasurable/`.
- The shipped full pipeline therefore has no record on this board. Its one error-twin run (7 of 8,
  USD 17.24) was the pilot's rung R9, before this arena existed; see `pilots/i4r/REPORT.md`.

## Players (shown as "Provisional" on the board: every new player is quarantined until a blinded audit)

See `players/registry.yaml`, block "i4r-repro-audit-synthetic-v1".

- **Anthropic API** (promotional credit, ledger cap USD 190; USD 150 until 2026-11-07): Haiku 5.5 at low, medium, high,
  xhigh and max; Sonnet 5.5 at xhigh; Opus 5.5 at xhigh.
- **Codex CLI, hermetic** (`players/adapters/codex_cli.py`, ChatGPT plan): `gpt-6.1-sol` and
  `gpt-6-luna` at low, medium, high and xhigh; `gpt-6.1-terra` at low (its default) and at xhigh.
  The CLI's own header is read back, and an effort the CLI did not apply raises an error.
- **metacheck 0.4.3.3** in `msa-metacheck:2cc8f9b-stringi` (`players/adapters/r_docker.py`).
  - Input: a paper object built from `paper.txt`.
  - Modules: every offline module, plus `reproducibility_check` with `execute = TRUE`.
  - Refusal: it will not run when `library(stringi)` fails. Without stringi the script check passes
    an empty script.
  - Local result: 3 of 8 planted errors on the error twin, 1.0 on the clean twin.
- **Local GGUF** gpt-oss-20b Q8_0, reasoning effort low (registry entry only).
- **Pipeline players** (`players/adapters/i4r_pipeline.py`). The pilot's launchers run inside
  `play_task`, so the MSA runner writes each record. The final comment is converted section by
  section, with `changes_conclusion: null`.
  - Recorded with each run: route, models, efforts, USD caps, image and id, container settings,
    launcher hashes, and per-call ledger cost.
  - `i4r-pipeline-core-variant`: CORE's fork, so it carries `maintainer_coi`.
  - `i4r-pipeline-full-2-7-11`: the unmodified skill.
  - `i4r-pipeline-baseline-1-2-0`: the unmodified baseline 1.2.0, one Sonnet 5.5 call at xhigh
    (cap USD 30), launched by `pilots/i4r/variant/r8_baseline.sh` as the pilot's R8 was. The
    baseline audits a Phase-1 snapshot, so the script first makes this task's own: the intake, then
    `run_phase1.py --probe-only` with a Claude binary that answers only `--version`, which publishes
    the snapshot and stops at the probe with zero auditor inferences (checked in
    `phase1/status.json`). It then builds the R8 tree and runs the baseline's own provider-free
    preflight before the call. The intake's critic-access check is one minimal Codex call on the
    ChatGPT plan, every run (its 24-hour cache does not survive the `--rm` container). Conversion:
    where = section, claim, evidence = the other fields as JSON, and the baseline's own
    `changes_conclusion`; this reproduces the pilot's R8 answer exactly.

Conflict of interest: the package, the planted errors, the prompt and the scorer were written by
the maintainer's team in Claude Code sessions. Anthropic-family players are therefore not
independent of the instrument.
