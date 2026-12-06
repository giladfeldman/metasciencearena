"""What may be published, decided by a rule rather than a list.

THE PROBLEM THIS SOLVES
-----------------------
The repo is private and stays that way: the app, the held-out corpora and the
private seeds live here. But the funder-facing claim is that a published score
is *reproducible*, and that requires the scoring logic, the task generators and
the contract to be public. So one tree has to be split in two, repeatedly, as
arenas are added.

A hand-maintained "these files are public" list drifts the first time someone
adds an arena and forgets to update it — and it drifts in the dangerous
direction, because forgetting means a NEW arena's held-out data quietly inherits
whatever the wildcard above it allows.

So publishability is *computed*:

    An arena is publishable iff
      (a) its task set has a `.private_seed` — meaning the secret is the seed
          VALUE (gitignored, never in git), not the code; AND
      (b) nothing under it depends on the real-paper gold path
          (`framework.gold`, `framework.jats`, or the local `article-finder`
          skill), which is how gold for copyrighted / real papers is authored.

THE TWO CONDITIONS ARE NOT SYMMETRIC
------------------------------------
An earlier plan recorded that the two halves "agree exactly, 16 + 6 = 22, zero
overlap, zero gap". Measured, that is not what they do:

    seeded      16   <- THIS is the partition: 16 public, 6 private
    gold-free   20   <- 2 arenas import framework.jats
    publishable 16

Condition (a) produces the split on its own. Condition (b) is a one-way VETO: it
can only move an arena from public to private, never the reverse. Four arenas
are unseeded yet gold-free, and that is fine — not being seed-reproducible is
sufficient reason to stay private.

Keeping the veto is still the conservative direction: an arena that acquires a
seed while still authoring gold from real papers would be published by the seed
rule alone, and that mistake cannot be undone once it is on PyPI. Today no arena
is in that state, and `test_publish.py` fails the build if one ever is.

WHAT A PATH RULE CANNOT DO
--------------------------
A path allowlist blocks `_held_out/` but it cannot block an answer that was
copied into `arena.yaml`, into a scorer fixture, or into a doc comment. That is
why `scan_for_leaks` exists: it reads the actual held-out material and refuses
to mirror any file that reproduces a long verbatim run of it. See that
function's docstring for exactly what it does and does not catch.
"""
from __future__ import annotations

import ast
import hashlib
import html
import io
import json
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ArenaPublishability",
    "ARENA_EXTRA_GOLD_MARKERS",
    "PRIVATE_GOLD_MARKERS",
    "PRIVATE_PACKAGES",
    "PRIVATE_TEST_FILES",
    "imports_a_private_package",
    "PUBLIC_ARENA_GLOBS",
    "PUBLIC_TOP_LEVEL",
    "classify_arenas",
    "code_only",
    "MIRROR_RENAMES",
    "MIRROR_WITHHELD_ARENAS",
    "withheld_arena_ids",
    "held_out_shingles",
    "PUBLISHED_ARENAS_FILE",
    "public_manifest",
    "published_arena_ids",
    "scan_for_leaks",
]

#: Importing or path-inserting any of these means an arena's gold comes from
#: real papers, which are not ours to republish.
PRIVATE_GOLD_MARKERS = (
    "framework.gold",
    "framework.jats",
    "article-finder",
    "article_finder",
    # Custody loaders (consult 2026-10-09): a seeded arena reading gold through them
    # was otherwise classified publishable.
    "framework.article_custody",
    "ma_human_coded",
)

#: Extra markers checked in ARENA code only, on top of PRIVATE_GOLD_MARKERS.
#: `from framework import article_custody` does not contain the dotted marker,
#: and a seeded fixture arena written that way was classified publishable
#: (2026-10-12). Not added to the mirrored-file scan: the public custody unit
#: test imports the module that way over synthetic DOIs only.
ARENA_EXTRA_GOLD_MARKERS = (
    "import article_custody",
)

#: Repo-root paths mirrored verbatim. Anything not matched here is private by
#: DEFAULT — the list says what goes out, never what stays.
PUBLIC_TOP_LEVEL = (
    "framework/**/*.py",
    "framework/contract/schemas/*.json",
    # REQUIRED, not optional: framework/pricing.py reads this at IMPORT time, so a
    # mirror shipping the module without the table is an ImportError on `import
    # metasciencearena`. Published provider list prices; no secret.
    "framework/contract/*.json",
    # The SHARED identity fixture corpus (2026-09-17). One directory deeper than
    # the glob above, so it was not matched: `framework/**/*.py` ships
    # framework/tests/test_player_identity.py, which reads this file, and a
    # public checkout without it fails at import. Our own synthetic player
    # strings -- no article content, no held-out data, nothing private -- and
    # the file the Node suite reads too, so publishing it is what lets a reader
    # re-run the identity contract in both languages.
    "framework/contract/fixtures/**/*.json",
    # Test FIXTURES. `framework/**/*.py` never matched these, so the mirrored
    # tests referenced fake arenas and registries that were not shipped.
    # (The glob was lost from this sentence by the 2026-08-14 control-character
    # repair, leaving a comment that named no cause. Restored 2026-08-15.)
    "framework/tests/fixtures/**/*.yaml",
    "framework/tests/fixtures/**/*.yml",
    "framework/tests/fixtures/**/*.json",
    "framework/tests/fixtures/**/*.jsonl",
    "contract/README.md",
    "contract/arena.example.yaml",
    # The injected-mistake taxonomy the arenas generate from — data, not answers.
    "taxonomy/**/*.yaml",
    "taxonomy/**/*.md",
    "pyproject.toml",
    "requirements.lock",
    "LICENSE",
    "PACKAGE_README.md",
    # The public docs (2026-09-27, owner directive: the public README must cover ALL
    # functionality). The full reference is too long for the README, and the repo-root
    # `docs/` here is PRIVATE (design notes, handoffs), so the public pages live under
    # `publish_docs/` and land as `docs/` in the mirror via MIRROR_RENAMES.
    # `scripts/check_docs_coverage.py` fails when either drifts from the code.
    "publish_docs/reference.md",
    "CONTRIBUTING.md",
    "CITATION.cff",
    "DATA_HANDLING.md",
    "publish_templates/*.yml",
    # The public repo's .gitignore, managed here since 2026-10-01 so it carries
    # `players/local_paths.yaml` (test_local_paths_file_is_gitignored runs in the mirror).
    "publish_templates/public.gitignore",
    # The public root conftest (d-e8a4cd): a per-test run_env / call-ledger store, so the
    # mirrored suite never writes into the checkout and no test reads another's store.
    "publish_templates/public_conftest.py",
    "contract/published_arenas.json",
    # THE INSTRUMENT (added 2026-08-15, user directive: "our prompts and
    # everything about the way we call the models/tools should be shared").
    #
    # A published score is a measurement, and a measurement nobody can inspect
    # the instrument for is not reproducible — it is an assertion. The prompt
    # templates, the player registry and the adapters ARE the instrument: they
    # decide what each tool is asked and how its answer is read back.
    #
    # Verified before publishing, three ways (Fable 5 / Sonnet 5 / Codex, all
    # reproduced locally): every template is input-independent (it interpolates
    # `{{INPUT_TEXT}}` / `{{PDF_PATH}}` / `{{N_PAGES}}` and names no document,
    # DOI or answer); the registry holds zero literal credentials (every one is
    # an env var NAME — `test_registry_declares_credentials_by_env_var_name`
    # pins that); and no adapter reaches the real-paper gold path.
    #
    # The 6 PRIVATE arenas' prompts ship too, and that is deliberate: those
    # arenas are private because their PDFs are not ours to republish, not
    # because the instruction is secret. Hiding the instrument for them would
    # make the private half unauditable for no gain.
    "players/__init__.py",
    "players/registry.yaml",
    "players/prompts/*.txt",
    # Superseded templates, kept so a published record's
    # `prompt_template_sha256` always resolves to readable text. See
    # `players/prompts/_archive/README.md`.
    "players/prompts/_archive/*.txt",
    "players/prompts/_archive/README.md",
    "players/adapters/**/*.py",
    "players/adapters/**/*.R",
    "players/regcheck_shim/**/*.py",
    "players/regcheck_shim/*.md",
)

#: Paths that land under a DIFFERENT name in the mirror.
#:
#: Two cases, both deliberate:
#:  * the repo README is repo-facing (private layout, app, outreach); the
#:    registry-facing one is PACKAGE_README.md and becomes the mirror's README.
#:  * workflow files live under `publish_templates/` here rather than
#:    `.github/workflows/`, so the PRIVATE repo never tries to run a PyPI
#:    publish. Trusted publishing is configured for the public repo only, so a
#:    stray tag here would fail — noisily, but for the wrong reason.
MIRROR_RENAMES = {
    "PACKAGE_README.md": "README.md",
    "publish_docs/reference.md": "docs/reference.md",
    "publish_templates/publish-pypi.yml": ".github/workflows/publish-pypi.yml",
    "publish_templates/public-ci.yml": ".github/workflows/ci.yml",
    "publish_templates/public.gitignore": ".gitignore",
    "publish_templates/public_conftest.py": "conftest.py",
}

#: Per-arena paths mirrored for a PUBLISHABLE arena. Generators and scorers,
#: not generated data: a public task set is reproducible from the arena's
#: revealed seed, so shipping the code ships the tasks without shipping a second
#: copy that can drift from — or leak beyond — what the generator emits.
PUBLIC_ARENA_GLOBS = (
    "arena.yaml",
    "README.md",
    "CHANGELOG.md",
    "difficulty.yaml",
    # Every module at the arena root, not just generator/scorer: arenas have
    # sibling helpers (r_runner.py, _normalize.py, make_dataset.py) that the
    # scorer imports. Naming only the two entry points shipped a scorer whose
    # import failed. Per-file rules still apply — a helper that reaches the gold
    # path or a private package is dropped by the checks below.
    "*.py",
    "catalogs/**/*.yaml",
    # prereg-deviation-v1's v3b scorer reads its reviewed kind-equivalence map
    # (owner ruling 7, 2026-12-03): which deviation-kind labels name the same fact.
    # Scoring rules, not answers; without it the published scorer cannot score v3.
    "kind_equivalence_*.yaml",
    "schemas/*.json",
    # Versioned schemas (publication-bias-v1/schemas/v2/) — tests load them, so
    # the flat rule alone shipped a suite that failed at collection.
    "schemas/**/*.json",
    "tests/**/*.py",
    # Fixtures the published tests read (citation-claim-fidelity-v1 reads
    # tests/quote_parity.json). Without them the mirror ships a test that fails.
    # NEVER_PUBLISH and the verbatim scan still apply. (Review, 2026-10-19.)
    "tests/**/*.json",
    # Arena-owned, versioned prompts (CLAUDE.md: arenas/<id>/prompts/vN.md). The
    # published registry points at them via prompt_template_path, and the
    # instrument is public by directive (see players/prompts/ below).
    "prompts/*.md",
    # The PUBLIC half of the pass-bar instrument evidence (d-8bb2e8): per-file digests of
    # published files only, so an approved structured block can score in the mirror. The
    # private `<set>.json` is never matched: its fingerprint covers the private seed.
    "pass_bars_evidence/*.public.json",
    "tools/**/*.py",
    # R is a first-class player language here (harvest.R, tools/*.R). Shipping
    # only the .py half of an arena's harness ships half a harness.
    "*.R",
    "tools/**/*.R",
    # The CONTENT a generator renders from. Placeholder sentences and format
    # variants, not answers — but without them `generate()` raises
    # FileNotFoundError, which is what stats-extraction-v1 (the arena with the
    # most published records) did in every mirror built before 2026-08-15. A
    # published generator that cannot generate is a capability we claim and do
    # not have.
    "templates/**/*.yaml",
    # Reproduction metadata for the task set: the REVEALED seed, task count and
    # generator signature. `NEVER_PUBLISH` still blocks everything else under
    # `task_sets/` — `_held_out/`, `.private_seed`, `_ground_truth.json`.
    "task_sets/*/manifest.yaml",
    # prereg-deviation-fullpaper-v1's REVEALED prose bank: the generator renders each task
    # from `task_sets/<v>/prose/<task_id>.json` and raises FileNotFoundError without it.
    # Revealed tasks are public by design; the private half lives in `_held_out/prose/`,
    # which this single-segment pattern does not match and NEVER_PUBLISH blocks.
    "task_sets/*/prose/*.json",
    # publication-bias-v1 v2's REVEALED gold, cached because building it runs R (RoBMA,
    # metafor), plus the revealed RoBMA stability fits its tests read. Without the gold file
    # the mirror's generator raised FileNotFoundError on the arena's CURRENT set, so neither
    # its tests nor its Kaggle export ran there (found 2026-11-16 by a staged-mirror run).
    # Same reasoning as code-translation-r-v1's cached gold below: the Kaggle bundle already
    # ships these exact gold_stats as revealed answers. Each file must declare
    # `_meta.split: revealed` or it is dropped (`_is_revealed_cache`); the private halves sit
    # under `_held_out/` (NEVER_PUBLISH) and the `*.private_*.aggregate.json` names never match.
    "task_sets/*/_r_gold.json",
    "task_sets/*/robma_stability.json",
    # code-translation-r-v1's revealed half: the SPSS/Stata inputs, the fixed
    # dataset, the catalog, and the executed-R gold cached under
    # `source_scripts/gold/`.
    #
    # Publishing an answer key looks like the one thing this module exists to
    # prevent, so the reasoning is recorded rather than assumed. Checked, not
    # inferred: `leaderboard-app/public/data/code-translation-r-v1/ground_truth.json`
    # ALREADY serves all 18 revealed tasks with full envelopes and answers on the
    # live site, and every other public arena's revealed gold is likewise
    # obtainable by anyone — `generator.ground_truth()` recomputes it from the
    # published seed 0. This arena simply CACHES its revealed gold in files
    # (because building it means executing R) instead of recomputing it. So this
    # discloses nothing the design has not already committed to, and withholding
    # it only meant shipping a generator that raised FileNotFoundError.
    #
    # The PRIVATE half is untouched: `task_sets/v1/_held_out/` carries its own
    # `gold.json` per case and is blocked by `NEVER_PUBLISH`.
    "source_scripts/*.yaml",
    "source_scripts/**/*.sps",
    "source_scripts/**/*.do",
    "source_scripts/**/*.R",
    "source_scripts/**/*.json",
    "source_scripts/**/*.csv",
    # Captured OUTPUTS of players that cannot be installed on demand (the three
    # SPSS/Stata->R translators, none of which was ever on CRAN). Registry
    # entries point at these directories, so a mirror without them has three
    # players that cannot run. They are a player's ANSWER, not the gold it is
    # scored against — and this arena's tasks are seed-generated and public, so
    # the answers reveal nothing the task set does not already give away.
    # Computed by glob rather than named per-arena on purpose: a hardcoded path
    # is the drifting list this module exists to avoid. `NEVER_PUBLISH` still
    # drops `_ground_truth.json`, and the verbatim scan still runs over these.
    "fixtures/**/*.json",
    # Community-contributed tasks (T5, docs/design/2026-09-arena-expansion/
    # t5-submissions-spec.md). Contributions are CC BY 4.0 and the revealed
    # split is published with its gold by design, exactly like a generated
    # revealed task. A private-split contribution ships ONLY its commitment.json
    # (sha256 of the accepted bundle); its payload lives under `private/`, which
    # is gitignored AND blocked by `NEVER_PUBLISH`, so it cannot reach the mirror
    # even if someone force-adds it.
    "contributed/*/commitment.json",
    "contributed/*/bundle.json",
    "contributed/*/provenance.jsonl",
)

#: Per-arena paths that are private no matter which arena they belong to.
#: `tools/build_gold.py` is the gold-AUTHORING path: it reaches into the local
#: `article-finder` skill to resolve real papers. Publishing it would publish
#: the route to the answer key even for an arena whose tasks are seed-generated.
#:
#: `catalogs/abs_dirs_v1_as_published.yaml` is the exact pool the frozen
#: open-practices-repro v1 was generated from; one entry is a real personal
#: directory, so it is kept private and the public catalog carries a placeholder
#: (see the note above `abs_dirs` in that arena's repo_templates.yaml). The
#: `catalogs/*.yaml` glob would otherwise publish it.
PRIVATE_ARENA_PATHS = ("tools/build_gold.py", "catalogs/abs_dirs_v1_as_published.yaml")

#: Packages that exist only in the PRIVATE repo. A mirrored file with an
#: unguarded module-level import of one of these cannot run for anybody who
#: installs the package — not a leak, a breakage, but a public repo with a red X
#: is its own kind of unbacked claim.
#:
#: EMPTY SINCE 2026-08-15, and the emptiness is the point: `players` was the only
#: entry, and publishing the instrument (see PUBLIC_TOP_LEVEL) removed it. Three
#: `framework/tests/*` files that imported `players.adapters.*` and broke the
#: public repo's CI within minutes of the first release (2026-08-07) are
#: therefore mirrored again — `--verify-tests` is what proves they now run.
#:
#: The MECHANISM stays, for the next package that is private on its own terms.
#: Because an empty set makes `imports_a_private_package` unfirable — and an
#: unfirable check is decoration — two things carry the real weight now:
#: `test_the_private_import_check_actually_detects_one` exercises the mechanism
#: against a monkeypatched set, and
#: `test_every_first_party_import_in_the_mirror_resolves_inside_the_mirror`
#: checks the actual property this rule was a proxy for.
PRIVATE_PACKAGES: frozenset[str] = frozenset()

#: True only inside the public mirror. `scripts/` is never mirrored (0 manifest entries), so
#: its build script marks the private repo. Tests that need a private asset skip ONLY when this
#: is True: in the private repo a missing asset must fail loudly, never skip silently
#: (/ship review + Sonnet consult 2026-11-25, docs/consults/2026-11-25-mirror-test-list/).
IN_PUBLIC_MIRROR = not (Path(__file__).resolve().parents[1] / "scripts" / "build_public_mirror.py").is_file()


#: Test files that are bound to PRIVATE data and cannot run in the mirror.
#:
#: Determined empirically by running the mirrored suite (not guessed), then
#: encoded here with the reason. Every one reads something the package does not
#: ship — `players/prompts/*.txt`, `players/registry.yaml`, a private arena's
#: modules, or the private side of the publish boundary itself.
#:
#: This exists because the first release turned the public repo's CI red: the
#: mirror was shipping the private repo's INTEGRATION tests, which reference
#: assets only a checkout has. A public repo with a failing badge is its own kind
#: of claim the project cannot back — it was the first thing anyone following the
#: funder link would have seen.
#:
#: `scripts/build_public_mirror.py --verify-tests` RUNS the mirrored suite, so
#: this list cannot quietly go stale.
PRIVATE_TEST_FILES = frozenset({
    # NINE ENTRIES REMOVED 2026-08-15. Eight arena `test_generator.py` files and
    # `stats-extraction-v1/tests/test_coverage.py` were excluded for one reason —
    # they read a template under `players/prompts/` — and publishing the
    # instrument removed that reason. They are back in the mirrored suite, and
    # `--verify-tests` (not this comment) is what says they pass there.
    #
    # Read gold from a FILE the mirror never ships (`_ground_truth.json`). Only
    # Codex caught these two: Fable and Sonnet both recommended publishing the
    # whole `players` package, which would have shipped them. Note the contrast
    # with `test_effectsize_convert_adapter_smoke.py` and
    # `test_pcurve_adapter_smoke.py`, which call `generator.ground_truth(...)` —
    # that is COMPUTED from the arena's public seed, so it ships fine. The
    # distinction is the source of the answer, not the word "ground_truth".
    "players/adapters/tests/test_metacheck_adapter_smoke.py",
    "players/adapters/tests/test_transparency_tools_smoke.py",
    # Reads a private arena's prompt (i4r-repro-audit-synthetic-v1/prompts/v1.md) and the
    # registry's board entries (2026-11-07).
    "players/adapters/tests/test_i4r_board_adapters.py",
    # Pins the arena to the I4R pilot's private artefacts (pilots/i4r/board_s.py, custody answers).
    "arenas/i4r-repro-audit-synthetic-v1/tests/test_arena.py",
    # Read private arenas, or run the private side of the publish boundary
    # (whose answer differs by construction inside the mirror).
    "framework/tests/test_publish.py",
    # Runs tools/audit_fullpaper_overlap.py (not mirrored) on the private split and the
    # held-out prose bank: the private side of the publish boundary again (d-4333a2).
    "framework/tests/test_fullpaper_overlap_audit.py",
    # Resolve the route to the eval-only gold corpus / assert on the PRIVATE
    # repo's tree. `scan_for_leaks` flagged both on sight (2026-08-13) — correctly:
    # publishing a module that resolves gold publishes the route to the answer key.
    # They exist to police the private repo's own CI, where the corpora are absent
    # by design; the mirror has its own `--verify-tests` pass.
    "framework/tests/_corpora.py",
    "framework/tests/test_clean_checkout.py",
    # Imports `_corpora` at module scope, which aborted pytest COLLECTION in the
    # mirror — no tests ran at all (found 2026-08-15 by
    # `test_every_first_party_import_in_the_mirror_resolves_inside_the_mirror`).
    # Unlike `arenas/stats-extraction-v1/tests/test_task_set_v2.py`, which was
    # fixed with a guarded import because six of its assertions need no corpus,
    # every assertion here is about the PRIVATE repo's own posture. Of its six
    # tests: two are corpora-gated (one of them a strict xfail on a known
    # exposure), one greps tracked files for seed values and skips when the tree
    # holds none, and three need no corpus at all — the scope guard and the two
    # hermetic controls added 2026-09-11. Those three would run in the mirror,
    # but the module stays excluded because its SUBJECT is this repo's seed
    # posture and the xfail asserts a debt that exists only here.
    # `test_clean_checkout.py` runs the inverse assertions on a corpus-free
    # checkout.
    "framework/tests/test_private_seed_not_in_tracked_files.py",
    # RE-DERIVED EMPIRICALLY 2026-08-15 by running the mirrored suite (54 -> 10
    # -> 0 failures). Each of these reads an asset the mirror deliberately does
    # not ship, and none of them is a check the PUBLIC repo could run anyway:
    #   * runs/ — never mirrored, so an audit over run records has nothing to see
    "framework/tests/test_audit.py",
    #   * a PRIVATE arena's catalog (replication-target-lookup-v1)
    "framework/tests/test_fred_frida_only.py",
    #   * scripts/ and .claude/skills/ — this repo's own QA tooling
    "framework/tests/test_qa_checks_documented.py",
    #     ADDED 2026-08-29. Same reason, found by `sync_public_mirror.sh`
    #     refusing to write: this test `spec_from_file_location`s
    #     `scripts/run_health.py` at import time, so in the mirror it does not
    #     fail — it fails to COLLECT, taking the whole public suite down with one
    #     FileNotFoundError. That is the "public repo with a failing badge" this
    #     list exists to prevent, and --verify-tests is what caught it.
    "framework/tests/test_run_health.py",
    #     ADDED 2026-08-29, same run, same reason: it loads
    #     `scripts/verify_records.py`, which `scripts/` never mirrors. Its five
    #     tests were invisible until `test_run_health.py`'s COLLECTION error was
    #     removed -- a collection abort hides every failure behind it, which is
    #     how this repo's CI once stayed red for three days.
    "framework/tests/test_verify_records_archive_rule.py",
    #     ADDED 2026-09-01 with QA check C9. It loads
    #     `scripts/qa_coverage_checks.py`, reads
    #     `scripts/published_field_consumers.yaml`, and searches
    #     `leaderboard-app/{app,components,lib}` for consumers -- none of which
    #     the mirror ships. Unlike `test_run_health.py` it imports the script
    #     inside a fixture rather than at module scope, so it would not abort
    #     COLLECTION; it would simply turn every one of its ten tests red, which
    #     is the failing public badge this list exists to prevent.
    "framework/tests/test_qa_c9_published_fields.py",
    #     ADDED 2026-09-02 with the served-vs-committed drift check. It loads
    #     `scripts/check_deploy_drift.py`, which `scripts/` never mirrors. Unlike
    #     the C9 entry above it would SKIP rather than fail there (its pytestmark
    #     guards on the script's absence) -- which is precisely why it is listed:
    #     a permanently-skipping test in the public repo is not coverage, it is
    #     noise that LOOKS like coverage, and this repo has been bitten by
    #     skipif-guarded tests reading as green six times.
    "framework/tests/test_deploy_drift_check.py",
    #     ADDED 2026-09-03 by the mirror republish, which `sync_public_mirror.sh`
    #     REFUSED at --verify-tests. Both assert the PRIVATE repo's own posture.
    #   * Reads the TRACKED .gitignore and asserts `arenas_private/` and the
    #     held-out rule are in it. Its docstring calls the public checkout "the
    #     only sanctioned skip" because `.gitignore` is not mirrored -- but the
    #     public repo has its OWN tracked .gitignore (7 lines, preserved by
    #     `mirror_sync_tree.PROTECTED_FILES`), so there the skip does NOT fire
    #     and 5 of its 6 tests fail. `--verify-tests` did not see that: its temp
    #     tree has no .gitignore at all, so the tests skipped and the gate read
    #     green (46 skipped there vs 40 in the real checkout, measured
    #     2026-09-03 on the exact tree). A harness that cannot reproduce the
    #     public checkout's own files is a gap in its own right -- see TODO.md.
    "framework/tests/test_arenas_private_is_gitignored.py",
    #   * Reads `arenas/*/runs/*/*.jsonl` and REFUSES a vacuous pass on zero
    #     records. `runs/` is never mirrored, so in the public repo it fails by
    #     its own design (2 failures, measured 2026-09-03).
    "framework/tests/test_provenance_labels.py",
    #     ADDED 2026-09-04, same republish. Reads contract/public_manifest.txt
    #     (never mirrored) and walks every mirrored .py for f-string syntax that
    #     Python 3.11 rejects -- the public repo's 3.11 CI job had failed at
    #     COLLECTION since 2026-08-19 on one such line, invisible to every local
    #     run because this machine and the private CI are both newer than 3.11.
    "framework/tests/test_mirrored_python_parses_on_311.py",
    #   * a PRIVATE arena's label_map.yaml (pdf-section-structure-v1)
    "players/adapters/tests/test_liteparse_heuristics.py",
    #   * stats-extraction-v1's committed _ground_truth.json (NEVER_PUBLISH)
    "arenas/stats-extraction-v1/tests/test_coherent_labels.py",
    "framework/tests/test_parity.py",
    "framework/tests/test_registry_attribution.py",
    "framework/tests/test_retry_failed.py",
    "framework/tests/test_runner_provenance.py",
    "framework/tests/test_scoring_text.py",
    "framework/tests/test_stale_input_audit.py",
    # Asserts PRIVATE-repo layout invariants: the 19-arena module-name collision,
    # the pyproject collection config, and that every arena with a scorer has
    # tests. The mirror has 16 arenas and deliberately omits some tests, so the
    # invariant is legitimately false there.
    "framework/tests/test_test_collection_integrity.py",
    # code-translation-r-v1 builds gold by EXECUTING R over
    # `source_scripts/` — which contains `source_scripts/gold/*.json`. Whether
    # that (revealed) gold should be published is a deliberate disclosure
    # decision for the project owner, not something to infer: under-publishing
    # is reversible, over-publishing is not. Until it is decided, the arena's
    # generator and scorer ship (so the LOGIC is auditable) but these two tests,
    # which need the source scripts to run, do not. See TODO.md.
    "arenas/code-translation-r-v1/tests/test_generator.py",
    "arenas/code-translation-r-v1/tests/test_scorer.py",
    # ADDED 2026-09-16, DERIVED EMPIRICALLY by running the mirrored suite, which
    # came back `26 failed, 1328 passed, 77 skipped` and blocked the republish.
    # Nine modules, one class: each asserts something about PRIVATE
    # INFRASTRUCTURE -- this repo's Next app (`leaderboard-app/`), its QA and ops
    # scripts (`scripts/`), or its own CI workflows (`.github/`) -- none of which
    # the package ships or ever could.
    #
    # THIS IS NOT THE HARNESS BEING WRONG. `--verify-tests` has a known blind
    # spot (see `test_arenas_private_is_gitignored.py` above, where a temp tree
    # with no `.gitignore` read green while the real checkout failed 5). So the
    # real public checkout was checked directly before excluding anything:
    # `contract/public_manifest.txt` and `.github/workflows/sync-public.yml` are
    # absent from `giladfeldman/metasciencearena` too. These failures are real
    # there, not an artefact of the scratch tree.
    #
    # Most arrived with the 12 test files added since the 2026-09-04 sync and
    # were swept in by the blanket `framework/**/*.py` allowlist -- the same
    # mechanism that shipped `framework/gold/` in the first mirror build.
    #
    #   * Cross-engine parity: reads `leaderboard-app/lib/compute.ts` and
    #     `leaderboard-app/scripts/lib/report.mjs` to prove the Python and Node
    #     scorers agree. The mirror ships neither, so the comparison has one arm.
    "framework/tests/test_adherence.py",
    "framework/tests/test_orphan_tasks_are_not_charged_as_errors.py",
    #   * Load `scripts/qa_coverage_checks.py` to assert that the C6 gate and the
    #     QA check share ONE ceiling rule. `scripts/` is never mirrored.
    "framework/tests/test_both_gates_share_one_ceiling_rule.py",
    "framework/tests/test_c6_distinguishes_our_ceiling_from_the_models.py",
    "framework/tests/test_c10_ignores_redaction_and_constant_gold.py",
    #   * Loads `scripts/free_tier_pilot.py`. Same reason.
    "framework/tests/test_free_tier_pilot_stands_in_for_the_real_player.py",
    #   * Assert on THIS repo's CI: that the python job builds the leaderboard
    #     bundle before pytest reads it, and that the sync workflow protects what
    #     the sync script protects. Both read `.github/workflows/*.yml`, which
    #     arrive in the public repo only through MIRROR_RENAMES and under
    #     different names -- `sync-public.yml` has no public counterpart at all,
    #     by design: the public repo does not sync anything.
    "framework/tests/test_ci_builds_the_bundle_before_pytest.py",
    "framework/tests/test_sync_workflow_protects_what_the_script_protects.py",
    #   * Reads `contract/public_manifest.txt` (never mirrored, same as
    #     `test_mirrored_python_parses_on_311.py` above) to prove no published
    #     file names this machine's account. It is a check on the PRIVATE tree's
    #     posture before publishing; running it inside the artefact it licenses
    #     is the wrong side of the boundary.
    "framework/tests/test_public_files_name_no_operator_path.py",
    #   * Reads `arenas/*/runs/` and REFUSES a vacuous pass on zero records --
    #     the same design as `test_provenance_labels.py` above, and it fails for
    #     the same reason: `runs/` is never mirrored, so there is nothing to
    #     audit and the test says so rather than passing emptily.
    "framework/tests/test_record_tool_version_is_self_consistent.py",
    #   * ADDED 2026-09-27. Loads `scripts/check_docs_coverage.py`, which `scripts/`
    #     never mirrors; the documentation-drift gate runs HERE, before a sync.
    "framework/tests/test_docs_coverage_gate.py",
    #   * ADDED 2026-10-12. Imports `framework.article_custody` by name, which
    #     became a gold marker that day (custody-loaded arenas were classified
    #     publishable), so `scan_for_leaks` flags it. It drives the seven held-out
    #     load sites over the PRIVATE custody corpus; the mirror has no corpus.
    "framework/tests/test_custody_envelope_parity.py",
    #   * ADDED 2026-10-21 (measured: `build_public_mirror.py --verify-tests`, 5
    #     collection errors). Each loads a file the mirror never ships: the QA gates
    #     `scripts/custody_gate.py`, `scripts/run_health.py`, `scripts/qa_coverage_checks.py`
    #     (all run HERE, before a sync); ccf's `runs/`; stats-from-pdf-v1's schemas
    #     (a private arena).
    "framework/tests/test_custody_gate.py",
    "framework/tests/test_run_health_standing.py",
    "framework/tests/test_qa_c1_per_tier_sample.py",
    #   * ADDED 2026-11-08 (measured: `sync_public_mirror.sh` dry run, 2 collection
    #     errors). Both load a script the mirror never ships: `scripts/qa_coverage_checks.py`
    #     (C1 provisional exemption) and `scripts/kaggle_release_check.py` (Kaggle release
    #     checks, which read the private splits).
    "framework/tests/test_qa_c1_provisional_exemption.py",
    "framework/tests/test_kaggle_release_check.py",
    #     Same dry run, second pass (22 failed, 53 errors): `scripts/verify_records.py` and
    #     `scripts/rescore_formula.py` are not shipped and both tests read stored run files;
    #     the Kaggle server-compare fixture exports both splits, which needs the private seed.
    "framework/tests/test_verify_records_declared_rescore.py",
    "framework/tests/test_rescore_formula_all_or_nothing.py",
    "framework/tests/test_kaggle_server_compare.py",
    "arenas/citation-claim-fidelity-v1/tests/test_board_agrees_with_guard.py",
    "players/adapters/tests/test_stats_pipeline_mapping.py",
    #   * ADDED 2026-11-02 (measured: `sync_public_mirror.sh` dry run, 1 collection error
    #     that stopped the mirrored suite). Reads stats-from-pdf-v1's schema, prompt,
    #     scorer and ground truth at import time; that arena is private.
    "players/adapters/tests/test_llm_stats_pdf.py",
    #   * ADDED 2026-11-02 (measured: mirrored suite, 2 failures). Both tests compare the
    #     Python held-out reduction with leaderboard-app/scripts/lib/model-call.mjs, and the
    #     site is not in the mirror.
    "framework/tests/test_model_call_site_parity.py",
    #   * Its real-repo half asserts unlisted arenas EXIST (two-sided), and the mirror
    #     by design carries none of them.
    "framework/tests/test_public_mirror_unlisted.py",
    #   * ADDED 2026-10-25 (measured: `--verify-tests` at 3b9cb30b, 28 failures). Every
    #     test in each reads a file the mirror never ships: `tools/dump_revealed_gold.py`
    #     and `framework/pdfforge/universe_manifest*`; ccf's `runs/`. Files where only
    #     SOME tests need a private file skip those tests by name instead (see each).
    "framework/tests/test_dump_revealed_gold_public_only.py",
    "arenas/citation-claim-fidelity-v1/tests/test_published_runs_are_complete.py",
    #   * ADDED 2026-11-24 (measured: `sync_public_mirror.sh` refused at --verify-tests on
    #     ac6c43d4: 31 failed, 29 errors across the mirrored suite). Each file below loads
    #     a `scripts/` tool the mirror never ships, or (prompt_binding) also binds prompts
    #     of private arenas and private player-generating scripts, so every test in it is
    #     private-bound. Files where only SOME tests needed a private asset got a per-test
    #     "not in the public mirror -- NOT verified here" skip instead, keeping the rest public.
    "framework/tests/test_distinct_output_screen.py",       # scripts/distinct_output_screen.py
    "framework/tests/test_rescore_formula_revealed_only.py",  # scripts/rescore_formula.py
    "framework/tests/test_verify_records_no_splits.py",      # scripts/verify_records.py
    "framework/tests/test_verify_records_retired_error.py",  # scripts/verify_records.py
    "framework/tests/test_rescore_plan.py",                  # scripts/rescore_plan.py
    "framework/tests/test_rescore_formula_no_splits.py",     # scripts/rescore_formula.py
    #     Its fixture mutates real, currently-consistent run records; `runs/` is never
    #     mirrored, so every test errors at setup there (20 errors, measured 2026-11-24).
    "framework/tests/test_rescore_checks.py",
    #   * ADDED 2026-11-27 (measured: mirror shard 2/3 on 3dfe9bca, 3 failed). It runs
    #     framework/headroom.py over this checkout's real run records; `runs/` is never
    #     mirrored, so its row-count tests fail there and its other two pass on no rows.
    #     framework/headroom.py and its unit tests (test_headroom.py) stay published.
    "framework/tests/test_headroom_real_records.py",
    #   * ADDED 2026-12-04 (d-58aa5a). The mirror read guard's own test loads
    #     scripts/mirror_read_guard.py, which the mirror never ships.
    "framework/tests/test_mirror_read_guard.py",
    #   * ADDED 2026-12-05 (debt bundle S1). These read paths the mirror never ships (tools/, scripts/, leaderboard-app/,
    #     run_env/ or the private registry), so they would fail or skip there; they run in the maintainer suite.
    "framework/tests/test_check_parity_skips_absent_corpus.py",
    "framework/tests/test_content_hashes_ignore_line_endings.py",
    "framework/tests/test_discovery_strict_for_gates.py",
    "framework/tests/test_manifest_schema_matches_the_js_build.py",
    "framework/tests/test_no_remote_schema_refs.py",
    "framework/tests/test_registry_loads_real.py",
    "framework/tests/test_worker_pools_follow_loadq_width.py",
})

#: Files that contain the marker strings as VOCABULARY rather than as a
#: dependency: this module declares them, and its test exercises them. Without
#: this the rule condemns the rule — the same self-reference that made the theme
#: guard fire on its own documentation.
MARKER_VOCABULARY_FILES = frozenset({
    "framework/publish.py",
    "framework/tests/test_publish.py",
})

#: Belt-and-braces denylist applied AFTER the allowlist.
#:
#: `framework/gold/` and `framework/jats.py` are here because a blanket
#: `framework/**/*.py` allowlist swept them into the first real mirror build
#: (caught by reading the file list, 2026-08-07). `framework/gold/__init__.py`
#: describes itself as "the ONLY way an arena obtains ground truth" and warns
#: that "a player that can read this module can read the answer key" — it is the
#: gold-AUTHORING path, and publishing it publishes the route to every answer.
#: Both reach into the local `article-finder` skill.
#:
#: Note what did NOT catch this: the verbatim scanner. These files contain code
#: that *reads* gold, not gold text, so there was nothing to match. An allowlist
#: that is too broad and a content scan that only sees copied text leave exactly
#: this gap between them.
#: Cached gold that is published only when the file itself says it is the REVEALED split.
REVEALED_CACHE_NAMES = frozenset({"_r_gold.json", "robma_stability.json"})


def _is_revealed_cache(path: Path) -> bool:
    """True only for a JSON object whose `_meta.split` is exactly "revealed" (fail closed)."""
    try:
        meta = json.loads(path.read_text(encoding="utf-8")).get("_meta") or {}
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(meta, dict) and meta.get("split") == "revealed"


NEVER_PUBLISH = re.compile(
    r"(^|/)(_held_out|runs|node_modules|__pycache__|\.venv|\.git)(/|$)"
    r"|(^|/)\.private_seed$"
    r"|(^|/)_ground_truth\.json$"
    r"|(^|/)contributed/[^/]+/private(/|$)"
    r"|(^|/)\.env"
    r"|^framework/gold(/|$)"
    r"|^framework/jats\.py$"
    # The v2 citation-arena gold builder (2026-09-28): it parses the custody JATS
    # into held-out gold, so it is gold-AUTHORING code like framework/jats.py.
    r"|^framework/jats_citations\.py$"
    r"|^framework/tests/test_jats_citations\.py$"
    # Contamination assertions over the registered custody baseline (2026-10-23):
    # it resolves framework.gold through article-finder, so it is private-only.
    r"|^framework/tests/test_holdout_contamination_custody_baseline\.py$"
    # The shortcut-attack package (release 2026-11-27): attacks/degenerate.py names unlisted
    # manuscript arenas, so the manifest drops it, and attacks/library.py imports it. The
    # package is held back whole until those arenas are listed (a partial package would not
    # import). framework/headroom.py does not import it and stays published.
    r"|^framework/attacks(/|$)"
    r"|^framework/tests/test_attack_library\.py$"
    # Its oracle-control test (2026-11-28) imports the same package.
    r"|^framework/tests/test_attack_oracles\.py$"
    # The held-out bank attack tests (2026-12-02) import attacks.heldout and attacks.library.
    r"|^framework/tests/test_heldout_attacks\.py$"
    # The import-shadowing guard (2026-11-28) opens the private ma-* arenas by name.
    r"|^framework/tests/test_import_shadowing\.py$"
    # It imports article-finder's ai_gold_client to prove the root conftest restores the gold
    # folder (release 2026-11-27): it reaches the real-paper gold path, so it is private-only.
    r"|^framework/tests/test_article_finder_root_does_not_leak\.py$"
)

#: Windows that DO overlap held-out material but are not answers.
#:
#: Each entry is a blake2b fingerprint, never the text: this module is itself
#: mirrored, so pasting the overlapping string here would put a fragment of
#: held-out material into the public repo — the very thing the scanner exists to
#: prevent. The reason is what a reviewer audits; the fingerprint is what the
#: code matches.
#:
#: Adding an entry is a deliberate act. It suppresses ONE exact window, so any
#: other overlap in the same file still fails.
ACKNOWLEDGED_OVERLAPS: dict[str, str] = {
    # (Removed 2026-11-01: the code-translation-r-v1 harvest-contract fingerprint. Its file,
    # arenas/code-translation-r-v1/tests/test_scorer.py, is no longer mirrored, so it matched
    # nothing; if the file returns, the scan flags it and the overlap is reviewed afresh.)
    # arenas/open-practices-repro-v1/catalogs/repo_templates.yaml — the stock
    # "data available from the corresponding author upon reasonable request"
    # sentence. It is a published journal cliché the arena GENERATES from, and
    # it is in the catalog precisely so tasks can be synthesised; a held-out
    # case containing it is a coincidence of the phrase being ubiquitous.
    "118dba40a0705026638354af": "open-practices-repro-v1 data-availability boilerplate (1/3)",
    "535aee089e12455d4f39fdbe": "open-practices-repro-v1 data-availability boilerplate (2/3)",
    "ac2083f169dd8ac49d82913b": "open-practices-repro-v1 data-availability boilerplate (3/3)",
    # The same sentence, matched against four held-out pdf-text-fidelity-v1 JATS papers once
    # the scan reads XML as decoded text (d-dd42fb, 2026-11-01): the stock journal wording again.
    "4f79d32def53535ed77613b2": "open-practices-repro-v1 data-availability boilerplate vs held-out JATS (1/4)",
    "b6a6dbccd68514f82bdfc665": "open-practices-repro-v1 data-availability boilerplate vs held-out JATS (2/4)",
    "e54cd99240349fc18eb4fdd8": "open-practices-repro-v1 data-availability boilerplate vs held-out JATS (3/4)",
    "abecf0ea61d4b9033bd14a82": "open-practices-repro-v1 data-availability boilerplate vs held-out JATS (4/4)",
}

#: Whole public files whose overlap with held-out material was reviewed as a SET:
#: ``posix path -> (sha256 of the file's whitespace-normalised text, sha256 of the exact
#: window set it shares, sha256 of the held-out files those windows come from and their
#: content, number of windows, reason)``. Both sides are pinned: any edit to the file, any
#: change in what it shares, or any edit to a held-out file it shares with re-arms the check
#: for that file (the message says the acknowledgement no longer matches). The seed check is
#: never waived. For a file whose shared windows are too many to list one by one above;
#: compute an entry with :func:`file_overlap_acknowledgement` after reviewing the overlap.
ACKNOWLEDGED_FILE_OVERLAPS: dict[str, tuple[str, str, str, int, str]] = {
    # Empty since 2026-11-01. The 13 prereg-deviation-fullpaper-v1 prose files were cleared
    # here after an audit and three consult rounds, but the owner withheld that arena from the
    # mirror instead (MIRROR_WITHHELD_ARENAS, d-6dd964). If it is un-withheld, re-run
    # tools/audit_fullpaper_overlap.py and re-pin each file with file_overlap_acknowledgement().
    #
    # 2026-11-17 (debt-100 /ship QA): publication-bias-v1 v2's REVEALED gold cache, newly mirrored
    # by 19b9f4f3. All 7 shared windows lie in ONE region of its `_meta` block, measured against
    # both held-out files (_held_out/_r_gold.json: 102 stride-1 windows, 1 region;
    # _r_gold.kaggle.json: 87, 1 region): the R script path, the R/JAGS/RoBMA/metafor versions
    # and the RoBMA MCMC seed (20260930), which is the same constant for both splits and is not
    # the private task seed. No gold statistic is shared except values that small-k arithmetic
    # forces to coincide across splits (checked 2026-11-17 by a parsed-leaf comparison: one Begg p,
    # the held-out and public tau have the same magnitude, 0.1333; it names no private task).
    "arenas/publication-bias-v1/task_sets/v2/_r_gold.json": (
        "f5b29448cde5253192d61a502b43a9e7b729ec2d0e8e69b66f8c7e1fc7156cfd",
        "4dfea758ff0fb2bea5a5120a89dde8dce2ba14136e5c551a65130d98c86a1515",
        "4006f133a6c2ade7e5d7d06c9df2cfbb544da687117866400d6abe24931c3dcb",
        7,
        "shared run metadata only (script path, R package versions, RoBMA MCMC seed); no gold value",
    ),
}

#: Length of the verbatim run `scan_for_leaks` detects. Long enough that normal
#: shared boilerplate (licence headers, import blocks) does not collide, short
#: enough to catch a pasted paragraph of a held-out paper.
SHINGLE_CHARS = 96
SHINGLE_STRIDE = 24

_TEXT_SUFFIXES = {
    ".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".toml",
    ".cff", ".csv", ".tsv", ".r", ".R", ".sps", ".do", ".cfg", ".lock",
}
#: Also read by the verbatim leak scan: mirrored text files with no listed suffix
#: (LICENSE, publish_templates/public.gitignore), which it used to skip (2026-11-01).
_LEAK_SCAN_ALSO = frozenset({"", ".gitignore"})


@dataclass
class ArenaPublishability:
    arena_id: str
    root: Path
    has_private_seed: bool
    gold_markers: list[str] = field(default_factory=list)
    #: arena.yaml `revealed_only: <reason>` (2026-11-07): the arena has NO held-out split by
    #: declaration, so there is no secret seed to keep. Honoured only when the arena also
    #: declares no private split (benchmark_splits.private) -- see classify_arenas.
    revealed_only: str | None = None

    @property
    def seed_says_public(self) -> bool:
        return self.has_private_seed or bool(self.revealed_only)

    @property
    def gold_says_public(self) -> bool:
        return not self.gold_markers

    @property
    def publishable(self) -> bool:
        return self.seed_says_public and self.gold_says_public

    @property
    def conditions_agree(self) -> bool:
        return self.seed_says_public == self.gold_says_public

    def why(self) -> str:
        if self.publishable:
            if self.revealed_only and not self.has_private_seed:
                return "revealed-only by declaration, no real-paper gold dependency"
            return "seeded, no real-paper gold dependency"
        bits = []
        if not self.seed_says_public:
            bits.append("no .private_seed (tasks are not seed-reproducible)")
        if self.gold_markers:
            bits.append(f"depends on real-paper gold via {sorted(set(self.gold_markers))}")
        return "; ".join(bits)


def code_only(src: str) -> str:
    """Python source with comments and docstrings removed.

    WHY THIS IS NEEDED
    ------------------
    Marker matching over raw text reads PROSE as if it were a dependency. Two
    arenas were misclassified as unpublishable by exactly that: the matched text
    in `prereg-deviation-v1/generator.py` is a docstring saying *"no
    article-finder registry needed"* — the guard fired on documentation that
    asserted the opposite of what it was accused of.

    String LITERALS are deliberately kept. `AF_DIR = Path.home() / ".claude" /
    "skills" / "article-finder"` is a real dependency expressed as a string, and
    stripping all strings would hide it. Only comments and standalone string
    expressions (docstrings) go.

    Over-stripping is the dangerous direction, which is what
    `test_code_only_keeps_a_real_marker_but_drops_prose` pins.

    IMPLEMENTATION NOTE — WHY SPANS, NOT A TOKEN JOIN
    -------------------------------------------------
    The first version rebuilt the source by joining surviving tokens with a
    space. That silently broke every DOTTED marker: `from framework.jats import
    parse_tables` came back as `from framework . jats import parse_tables`, so
    `"framework.jats"` no longer matched and three real-paper arenas were
    reported as having no gold dependency at all. The self-test missed it
    because its marker was a single string token, which a join preserves.

    So: erase the spans of removed tokens and leave every other byte exactly
    where it was. Nothing that survives can be reshaped by the stripper.
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # Unparseable source: fall back to the raw text. Failing OPEN here would
        # mean a syntactically broken file could smuggle a marker past the check.
        return src

    lines = src.splitlines(keepends=True)
    kill: list[tuple[int, int, int, int]] = []
    at_statement_start = True
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            kill.append((*tok.start, *tok.end))
            continue
        if tok.type == tokenize.STRING and at_statement_start:
            kill.append((*tok.start, *tok.end))  # docstring / bare string expression
            continue
        if tok.type in (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT,
                        tokenize.DEDENT, tokenize.ENCODING):
            at_statement_start = True
            continue
        at_statement_start = False

    # Blank back-to-front so earlier spans keep their coordinates.
    for srow, scol, erow, ecol in reversed(kill):
        si, ei = srow - 1, erow - 1
        if si < 0 or ei >= len(lines):
            continue
        if si == ei:
            lines[si] = lines[si][:scol] + " " * (ecol - scol) + lines[si][ecol:]
        else:
            lines[si] = lines[si][:scol] + "\n"
            for i in range(si + 1, ei):
                lines[i] = "\n"
            lines[ei] = " " * ecol + lines[ei][ecol:]
    return "".join(lines)


def classify_arenas(arenas_root: Path) -> list[ArenaPublishability]:
    """Apply the predicate to every arena under ``arenas_root``."""
    out: list[ArenaPublishability] = []
    for arena in sorted(p for p in arenas_root.iterdir() if (p / "arena.yaml").is_file()):
        # The seed lives at task_sets/<version>/.private_seed, not the arena root.
        has_seed = any(arena.glob("task_sets/*/.private_seed"))
        markers: list[str] = []
        for py in arena.rglob("*.py"):
            if "__pycache__" in py.parts:
                continue
            rel = py.relative_to(arena).as_posix()
            # A marker inside a file that is never mirrored cannot make the
            # ARENA unpublishable — the gold-authoring tool is private on its
            # own terms, and letting it condemn its whole arena would withhold
            # 21 seed-generated task families for no gain.
            if rel in PRIVATE_ARENA_PATHS:
                continue
            try:
                text = py.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            code = code_only(text)
            markers.extend(
                m for m in PRIVATE_GOLD_MARKERS + ARENA_EXTRA_GOLD_MARKERS if m in code
            )
        out.append(ArenaPublishability(arena.name, arena, has_seed, markers,
                                       revealed_only=_declared_revealed_only(arena)))
    return out


#: LISTED arenas whose code stays out of the public mirror, each with its reason. They are on
#: the board (unlike `unlisted:`), but their directory, scorer and generator are not mirrored.
#: Power review (2026-10-31): the generators share arenas/power_review_*.py, which hold the
#: PRIVATE split's phrase banks (split-disjoint wording, so held-out tasks cannot be
#: memorised from the revealed ones). Mirroring them would publish the held-out wording.
MIRROR_WITHHELD_ARENAS = {
    "power-review-audit-v1": "generator modules hold the private split's phrase banks",
    "power-review-rewrite-v1": "generator modules hold the private split's phrase banks",
    "power-review-code-v1": "generator modules hold the private split's phrase banks",
    # Full-paper track (owner, 2026-11-01): the 13 revealed prose banks share verbatim
    # passages with the held-out prose -- ethics/consent text, but also study-specific
    # titles, introductions, manipulations and measures (315 distinct runs, about a third
    # study-specific), so the held-out papers reuse the revealed scenarios. Withheld until
    # that is adjudicated (d-6dd964); the pre-push leak gate refused the push otherwise.
    "prereg-deviation-fullpaper-v1": "revealed prose shares study-specific passages with the held-out prose (d-6dd964)",
    # Never mirrored so far: built 2026-10-27 in design status (no board, not released), and every
    # manifest on main was generated where its seed was absent. With the seed present it classified
    # publishable, and 27 of its tests failed in the mirrored suite (they read its build report,
    # scripts and seed). Kept out until the owner releases it (2026-11-02).
    "code-paper-consistency-v1": "design status, not released; its tests read files the mirror does not ship",
}


def withheld_arena_ids(arenas_root: Path) -> dict[str, str]:
    """Listed arenas kept out of the mirror, with the reason: MIRROR_WITHHELD_ARENAS plus every
    arena whose manifest says `answer_key_public: false`.

    The second rule (2026-11-16): image-duplication-v1 keeps its answer key on the server so a
    student sees feedback only after answering, yet it has a `.private_seed` and no real-paper
    gold marker, so the seed rule alone classified it publishable. Mirroring it would publish
    its generator and `tools/real_sources.json`, i.e. the very key the site withholds. A rule
    rather than a list entry, so the next private-key arena is withheld without anyone
    remembering to add it.
    """
    import yaml

    out = dict(MIRROR_WITHHELD_ARENAS)
    for manifest_path in sorted(arenas_root.glob("*/arena.yaml")):
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        if manifest.get("answer_key_public") is False:
            out.setdefault(manifest_path.parent.name,
                           "answer_key_public: false (the answer key stays on the server)")
    return out


def _declared_revealed_only(arena: Path) -> str | None:
    """The arena's `revealed_only` reason, or None.

    A declaration is honoured only if it can be true: an arena that also declares a private
    split (benchmark_splits.private) is NOT revealed-only, and saying so would let its secret
    seed's tasks be mirrored as if there were none. A contradictory manifest raises.
    """
    import yaml

    manifest = yaml.safe_load((arena / "arena.yaml").read_text(encoding="utf-8")) or {}
    reason = manifest.get("revealed_only")
    if not reason:
        return None
    if ((manifest.get("benchmark_splits") or {}).get("private")) or any(arena.glob("task_sets/*/.private_seed")):
        raise ValueError(f"{arena.name}: declares revealed_only but also a private split or a .private_seed")
    return str(reason)


#: Committed list of arenas that exist in the public mirror.
#:
#: The Next.js app needs this and CANNOT compute it: publishability turns on
#: `.private_seed`, which is gitignored and therefore absent from the Vercel
#: build. Without it the site deep-linked every arena into the public repo, and
#: the six private ones 404'd the moment REPO_URL was switched on — a link the
#: site could not back, which is the exact defect this whole stream exists to
#: remove. `test_publish.py` fails if this file drifts from the computed set.
PUBLISHED_ARENAS_FILE = "contract/published_arenas.json"


def published_arena_ids(arenas_root: Path) -> list[str]:
    """Sorted ids of arenas that appear in the public mirror (never an unlisted one)."""
    unlisted = set(unlisted_arena_ids(arenas_root.parent)) | set(withheld_arena_ids(arenas_root))
    return sorted(a.arena_id for a in classify_arenas(arenas_root)
                  if a.publishable and a.arena_id not in unlisted)


def imports_a_private_package(path: Path) -> str | None:
    """Name of the private package a file imports at module scope, else None.

    MODULE-LEVEL AND UNGUARDED ONLY. An import inside a function, or inside a
    `try: ... except ImportError:`, is a deliberate optional dependency —
    `framework/runner.py` imports `players.adapters` exactly that way so the
    in-repo adapters load in a checkout and are simply absent from an install.
    Flagging those would exclude the runner itself.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, OSError):
        return None
    for node in tree.body:  # tree.BODY: top level only, so no try/except or def
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module.split(".")[0]]
        for name in names:
            if name in PRIVATE_PACKAGES:
                return name
    return None


#: The registry is mirrored, but only its PUBLIC copy: entries declaring
#: `unlisted_with: <arena_id>` belong to an unlisted arena and are dropped, and the
#: file is re-serialised (which also drops its comments). Python twin of
#: leaderboard-app/scripts/lib/listing.mjs `publicRegistry`; both read the same key.
REGISTRY_REL = "players/registry.yaml"


def unlisted_arena_ids(repo_root: Path) -> list[str]:
    """Arena ids whose arena.yaml says `unlisted: <reason>` (owner-gated, off the board)."""
    import yaml
    out = []
    root = repo_root / "arenas"
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        p = d / "arena.yaml"
        if p.is_file() and (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("unlisted"):
            out.append(d.name)
    return out


def _public_registry(repo_root: Path) -> tuple[str, list[str]]:
    import yaml
    unlisted = set(unlisted_arena_ids(repo_root))
    known = {d.name for d in (repo_root / "arenas").iterdir() if (d / "arena.yaml").is_file()}
    kept, dropped = [], []
    for e in yaml.safe_load((repo_root / REGISTRY_REL).read_text(encoding="utf-8")) or []:
        w = e.get("unlisted_with")
        if w is None:
            kept.append(e)
            continue
        if w not in known:
            raise ValueError(f"registry {e['player_id']}: unlisted_with names unknown arena {w!r}")
        if w not in unlisted:
            raise ValueError(f"registry {e['player_id']}: unlisted_with names {w}, which is LISTED")
        dropped.append(e["player_id"])
    return yaml.safe_dump(kept, sort_keys=False, allow_unicode=True, width=10**9), dropped


def mirrored_text(repo_root: Path, rel: Path) -> str:
    """The exact text the mirror writes for `rel` (the registry is filtered)."""
    if rel.as_posix() == REGISTRY_REL:
        return _public_registry(repo_root)[0]
    return (repo_root / rel).read_text(encoding="utf-8", errors="replace")


def unlisted_leaks(repo_root: Path, files: list[Path]) -> list[str]:
    """Mirrored files whose WRITTEN text names an unlisted arena or one of its players."""
    ids = unlisted_arena_ids(repo_root)
    if (repo_root / REGISTRY_REL).is_file():
        ids += _public_registry(repo_root)[1]
    hits = []
    for rel in files:
        try:
            text = mirrored_text(repo_root, rel)
        except (OSError, UnicodeDecodeError):
            continue
        for i in ids:
            if i in text:
                hits.append(f"{rel.as_posix()}: names unlisted id {i}")
                break
    return hits


def public_manifest(repo_root: Path) -> list[Path]:
    """Repo-relative paths that make up the public mirror, sorted."""
    picked: set[Path] = set()

    for pattern in PUBLIC_TOP_LEVEL:
        for p in repo_root.glob(pattern):
            if p.is_file():
                picked.add(p.relative_to(repo_root))

    arenas_root = repo_root / "arenas"
    if arenas_root.is_dir():
        # An unlisted (owner-gated) arena stays out whole, not only the files that
        # happen to name it: its scorer and schemas never do (2026-10-30).
        gated = set(unlisted_arena_ids(repo_root)) | set(withheld_arena_ids(arenas_root))
        for arena in classify_arenas(arenas_root):
            if not arena.publishable or arena.arena_id in gated:
                continue
            for pattern in PUBLIC_ARENA_GLOBS:
                for p in arena.root.glob(pattern):
                    if not p.is_file():
                        continue
                    # PRIVATE_ARENA_PATHS was previously consulted only when
                    # CLASSIFYING an arena, never here — so `tools/build_gold.py`
                    # was excluded from condemning its arena and then cheerfully
                    # mirrored. Both call sites must honour it.
                    if p.relative_to(arena.root).as_posix() in PRIVATE_ARENA_PATHS:
                        continue
                    picked.add(p.relative_to(repo_root))

    kept = [
        p for p in picked
        if not NEVER_PUBLISH.search(p.as_posix())
        # A file that cannot import in the published package must not ship.
        and not (p.suffix == ".py" and imports_a_private_package(repo_root / p))
        and p.as_posix() not in PRIVATE_TEST_FILES
        and (p.name not in REVEALED_CACHE_NAMES or _is_revealed_cache(repo_root / p))
    ]
    # A file that names an UNLISTED arena (e.g. its taxonomy leaf) waits for the arena
    # to be listed; the registry is the exception, mirrored through its public copy.
    unlisted = unlisted_arena_ids(repo_root)
    if unlisted:
        def _names_unlisted(p: Path) -> bool:
            if p.as_posix() == REGISTRY_REL:
                return False
            try:
                text = (repo_root / p).read_text(encoding="utf-8", errors="replace")
            except OSError:
                return False
            return any(a in text for a in unlisted)
        kept = [p for p in kept if not _names_unlisted(p)]
    return sorted(kept)


def _fingerprint(window: str) -> str:
    """Stable digest of one window. Stable ACROSS PROCESSES — see _shingles."""
    return hashlib.blake2b(window.encode("utf-8"), digest_size=12).hexdigest()


def _shingles(text: str, stride: int) -> set[str]:
    """Hashed fixed-length character windows of whitespace-normalised text.

    STRIDE IS NOT SYMMETRIC, AND THAT MATTERS
    -----------------------------------------
    Both sides were originally indexed at the same coarse stride, which meant a
    copied passage was only detected when it happened to land at a multiple of
    that stride. A paste one character off — e.g. wrapped in `SAMPLE = \"\"\"…` —
    produced ZERO overlap. The scanner would have reported clean on the exact
    accident it exists to catch.

    So the candidate side is indexed at stride 1 (every window) and the held-out
    side at the coarse stride. Then any verbatim run of at least
    ``SHINGLE_CHARS + SHINGLE_STRIDE - 1`` characters must contain at least one
    whole coarse window, and that window is guaranteed to be in the candidate's
    stride-1 set regardless of alignment.

    The digest is blake2b rather than the builtin `hash()`: `hash()` is salted
    per process, so an acknowledged-overlap allowlist keyed on it would silently
    stop matching on the next run — and an allowlist that stops matching turns
    into a build failure nobody can reproduce.
    """
    flat = " ".join(text.split())
    if len(flat) < SHINGLE_CHARS:
        return set()
    return {
        _fingerprint(flat[i:i + SHINGLE_CHARS])
        for i in range(0, len(flat) - SHINGLE_CHARS + 1, stride)
    }


#: Shortest verbatim run the scan is guaranteed to catch, at any alignment.
MIN_DETECTED_RUN = SHINGLE_CHARS + SHINGLE_STRIDE - 1


def _json_strings(text: str, suffix: str) -> list[str]:
    """The string values of a .json or .jsonl document in document order; [] if it does not parse.

    Hardened after consult 2026-11-01 (round 3): a leading byte-order mark is dropped
    (json.loads refuses it); JSONL is split on "\\n" only, because str.splitlines() also
    splits on U+2028 inside a string; nesting too deep to parse counts as unparseable, and the
    walk is iterative. test_every_held_out_json_file_parses keeps the raw-only fallback loud.
    """
    text = text.lstrip("﻿")
    if suffix == ".json":
        lines = [text]
    elif suffix == ".jsonl":
        lines = text.split("\n")
    else:
        return []
    docs = []
    for line in lines:
        if not line.strip():
            continue
        try:
            docs.append(json.loads(line))
        except (ValueError, RecursionError):
            continue
    out: list[str] = []
    stack = list(reversed(docs))
    while stack:
        x = stack.pop()
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, dict):
            stack.extend(reversed(list(x.values())))
        elif isinstance(x, list):
            stack.extend(reversed(x))
    return out


#: JATS inline elements: removed without a space so ``<italic>t</italic>-test`` reads as a
#: reader sees it. Every other tag (paragraph, table cell, title, comment, declaration) becomes
#: a space, so blocks written with nothing between them are not glued together (all 30
#: held-out JATS papers have such tags; consult 2026-11-01, round 3).
_XML_INLINE_TAG = re.compile(
    r"</?(?:italic|bold|sup|sub|sc|underline|overline|monospace|roman|sans-serif|xref|ext-link|uri|"
    r"email|named-content|styled-content|inline-formula|abbrev)(?=[\s/>])[^>]*>")
_XML_TAG = re.compile(r"<[^>]*>")


def _decoded_text(text: str, suffix: str) -> str:
    """What a reader of the file sees, where storage encodes it; "" for other files.

    JSON: the string values joined in document order with a space, so a run that crosses two
    values still matches. XML: inline tags removed, other tags read as a space, character
    references resolved.
    """
    if suffix in (".json", ".jsonl"):
        return " ".join(_json_strings(text, suffix))
    if suffix == ".xml":
        return html.unescape(_XML_TAG.sub(" ", _XML_INLINE_TAG.sub("", text)))
    return ""


#: A line's leading quote / comment / bullet marker: markdown "> ", "#" comments and
#: headings, "* " / "- " / "+ " bullets, "//" and ";" comments, R/LaTeX "%".
#: Also "--" comments (SQL, Lua, Haskell), numbered items ("1. ", "2) ") and table pipes
#: ("| "), all added after the Sonnet consult of 2026-11-08 reproduced them unflagged.
_LINE_PREFIX = re.compile(r"^[ \t]*(?:(?:>|#+|//|--|;+|%+|\||\d{1,3}[.)](?=\s)|[*+-](?=\s))[ \t]*)+",
                          re.MULTILINE)
#: Adjacent string literals split across lines ("abc "\n    "def"), also joined by a comma
#: or a "+" ("abc ",\n "def" / "abc " +\n "def"), or continued with a trailing backslash.
_ADJACENT_LITERALS = re.compile(r"""(["'])[ \t]*[,+]?[ \t]*\\?\r?\n[ \t]*[+]?[ \t]*\1""")


#: A markdown table row's closing pipe.
_LINE_SUFFIX = re.compile(r"[ \t]*\|[ \t]*$", re.MULTILINE)


def _unprefixed_text(text: str) -> str:
    """The text with per-line prefixes and literal splits removed; "" when that changes nothing.

    d-4577ae (measured 2026-11-01): a ~430-character held-out passage wrapped at 70
    characters and pasted as a blockquote, as # comments, as bullets, or as adjacent
    string literals shared no window with the held-out text, because a marker every
    70 characters is closer together than MIN_DETECTED_RUN.
    """
    out = _ADJACENT_LITERALS.sub("", _LINE_SUFFIX.sub("", _LINE_PREFIX.sub("", text)))
    return out if out != text else ""


def _text_shingles(text: str, suffix: str, stride: int) -> set[str]:
    """Windows of a file's text as stored and, for JSON and XML, as a reader sees it.

    Raw JSON escapes every quotation mark and line break (and, with json.dumps' default,
    every non-ASCII character); raw XML interrupts prose with inline tags and character
    references. A passage stored that way and the same passage pasted into a .md or .py file
    share no raw window once those interruptions fall closer together than MIN_DETECTED_RUN.
    Measured 2026-11-01 (d-dd42fb): a 1,213-character held-out passage with a quotation mark
    every ~90 characters, pasted decoded into a public .md, went unflagged; 121 of 1,874 long
    paragraphs of the held-out JATS papers had no clean run that long. Both sides decode, so
    the mirror case (plain held-out text escaped by a public JSON file) is caught too.
    Not decoded: Python string escapes and CSV doubled quotes (no held-out CSV uses them).
    """
    windows = _shingles(text, stride)
    decoded = _decoded_text(text, suffix.lower())
    if decoded:
        windows |= _shingles(decoded, stride)
    if stride == 1:  # the candidate side only: held-out text is matched as stored
        unprefixed = _unprefixed_text(text)
        if unprefixed:
            windows |= _shingles(unprefixed, stride)
    return windows


#: Every held-out corpus the leak scan must compare against (d-e70d05). The scan used
#: to refuse only when it found ZERO held-out files, so a checkout missing one arena's
#: corpus passed, and a WORKTREE (where every session ships from) held none of them:
#: its pre-push scan compared the mirror against seeds only. Gitignored, so they live
#: only in the main checkout's working tree; `held_out_dirs` reads them from there
#: when this checkout lacks them, and `scan_for_leaks` refuses when neither has one.
#: A new corpus is added here when it is minted (test_every_held_out_corpus_on_disk_is_declared).
REQUIRED_HELD_OUT_CORPORA = (
    "arenas/code-translation-r-v1/task_sets/v1/_held_out",
    "arenas/pdf-section-structure-v1/task_sets/v1/_held_out",
    "arenas/pdf-text-fidelity-v1/task_sets/v1/_held_out",
    "arenas/prereg-deviation-fullpaper-v1/task_sets/v1/_held_out",
    "arenas/publication-bias-v1/task_sets/v2/_held_out",
)


def main_checkout_root(repo_root: Path) -> Path | None:
    """The main working tree of the repository `repo_root` belongs to; None if not a git worktree."""
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             cwd=str(repo_root), capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    common = (out.stdout or "").strip()
    if out.returncode != 0 or not common:
        return None
    root = Path(common).parent
    return root if root.resolve() != Path(repo_root).resolve() else None


def held_out_dirs(repo_root: Path, *, main_root: Path | None | bool = True) -> tuple[list[Path], list[str]]:
    """(held-out directories to fingerprint, required corpora found nowhere).

    Every `_held_out` directory with at least one file under `repo_root`, then, for each
    REQUIRED corpus absent here, the same path in the main checkout (pass `main_root` to
    name it, or False to look only here). A directory that exists but holds no file counts
    as absent: an emptied corpus is the accident this guards against.
    """
    def _populated(d: Path) -> bool:
        return d.is_dir() and any(p.is_file() for p in d.rglob("*"))

    if main_root is True:
        main_root = main_checkout_root(repo_root)
    roots = [repo_root] + ([Path(main_root)] if main_root else [])
    # BOTH checkouts, always (Sonnet consult 2026-11-08): a partial or stale local copy of a
    # corpus must not hide the main checkout's complete one, and a corpus minted after
    # REQUIRED_HELD_OUT_CORPORA was last edited is still scanned from a worktree.
    dirs = [d for r in roots for d in sorted(r.glob("arenas/*/task_sets/*/_held_out")) if _populated(d)]
    missing = []
    for rel in REQUIRED_HELD_OUT_CORPORA:
        if not any((r / Path(rel).parents[2] / "arena.yaml").is_file() for r in roots):
            continue  # neither checkout carries the arena (a fixture repo)
        if any(_populated(r / rel) for r in roots):
            continue
        missing.append(rel)
    return dirs, missing


def held_out_shingles(repo_root: Path, *, found: tuple[list[Path], list[str]] | None = None
                       ) -> tuple[set[str], int]:
    """Fingerprints of every held-out artifact, plus how many files fed them.

    The count is returned so callers can refuse a VACUOUS scan: matching zero
    files against an empty fingerprint set proves nothing, and would report a
    clean bill of health on a repo whose held-out corpora had simply been moved.
    """
    shingles: set[str] = set()
    n_files = 0
    ho_dirs, _missing = found if found is not None else held_out_dirs(repo_root)
    for held_out_dir in ho_dirs:
        for p in held_out_dir.rglob("*"):
            if not p.is_file():
                continue
            n_files += 1
            try:
                shingles |= _text_shingles(p.read_text(encoding="utf-8", errors="replace"), p.suffix,
                                           SHINGLE_STRIDE)
            except OSError:
                continue

    # THE PAPERS THEMSELVES ARE NO LONGER ON DISK, and they used to be counted
    # above. article-finder took custody of them on 2026-09-05; each paper dir
    # keeps a `source.json` naming the exact bytes by content hash.
    #
    # Resolving them here is not tidiness. Measured the day they were deleted,
    # this set fell from ~3.42M shingles over 143 files to 437k over 107 -- 12.8%
    # retained -- and the gate still reported a clean build, because the vacuity
    # guard only refuses a count of ZERO and 107 walks straight past it. Article
    # PROSE was never at risk (`jats.xml` and `gold.json` stayed, and a pasted
    # paragraph is the realistic accident this scan backstops); what was lost was
    # a held-out paper's own bytes reaching a mirrored file. A gate that quietly
    # covers less than it did is worse than one that never covered it.
    #
    # This RAISES rather than skipping when custody cannot answer: emitting a
    # mirror against a silently smaller fingerprint set is the failure mode this
    # whole function is shaped to refuse. The population affected is unchanged --
    # a checkout without the article repository is the same checkout that has no
    # held-out corpora, and the build already refuses there.
    from framework.article_custody import SOURCE_RECORD, held_out_pdf_bytes

    for held_out_dir in ho_dirs:
        for record in held_out_dir.rglob(SOURCE_RECORD):
            data = held_out_pdf_bytes(record.parent)
            if data is None:
                continue
            n_files += 1
            shingles |= _shingles(data.decode("utf-8", errors="replace"), SHINGLE_STRIDE)
    # Seeds are short, so they are matched verbatim rather than by shingle.
    return shingles, n_files


def private_seed_values(repo_root: Path) -> set[str]:
    """Every private seed's literal content. Any occurrence anywhere is a leak."""
    values = set()
    for p in repo_root.glob("arenas/*/task_sets/*/.private_seed"):
        try:
            v = p.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if v:
            values.add(v)
    return values


#: The two halves of the leak gate, split by what they NEED to run.
#:
#: "allowlist" — the path/marker half. Needs only the repo, so it runs anywhere,
#:               including CI, and protects every PR.
#: "all"       — that half PLUS the verbatim held-out scan, which needs the
#:               private corpora and therefore only runs where they exist
#:               (a dev machine, the pre-push hook).
#:
#: Why a mode flag and not "skip the scan when the corpora are absent": absence
#: is ALSO what a misconfigured arenas root looks like, so an auto-skip would
#: reintroduce exactly the false green `test_leak_scan_is_not_vacuous` exists to
#: prevent. The caller must SAY which gate it is running; "all" still refuses to
#: certify when it finds nothing to compare against.
#: Account names too generic to identify anyone. A CI runner's home is
#: `/home/runner`; flagging "runner" would only ever produce false alarms.
GENERIC_ACCOUNT_NAMES = frozenset({
    "root", "runner", "user", "admin", "administrator", "ubuntu", "vscode",
    "circleci", "default", "public", "shared", "testuser", "student",
})


def personal_identity(repo_root: Path) -> tuple[set[str], set[str]]:
    """(account names, email addresses) that identify whoever builds the mirror.

    Read from THIS machine at run time -- the OS account and home directory name,
    and git's configured user.name / user.email -- so no real name is written in
    a published file for the check to be able to find it. On the owner's machine
    this is the owner; on anyone else's it is them, which is the right answer in
    both places.
    """
    import getpass
    import subprocess

    names: set[str] = set()
    try:
        names.add(Path.home().name)
    except RuntimeError:  # no HOME/USERPROFILE; getuser() below may still answer
        pass
    try:
        names.add(getpass.getuser())
    except Exception:
        pass
    if not names:
        # Refuse to certify rather than scan for nobody: with no account name the
        # path half of the gate would match nothing and read as a clean pass.
        raise RuntimeError(
            "personal-path gate: could not read this machine's account name "
            "(Path.home() and getpass.getuser() both failed); refusing to certify"
        )
    emails: set[str] = set()
    for key, bucket in (("user.name", names), ("user.email", emails)):
        try:
            out = subprocess.run(["git", "config", key], cwd=str(repo_root),
                                 capture_output=True, text=True, timeout=10).stdout or ""
        except Exception:
            out = ""
        value = out.strip()
        if not value:
            continue
        if key == "user.name":
            bucket.update(value.split())
        else:
            bucket.add(value)
    names = {n for n in names
             if len(n) >= 3 and n.lower() not in GENERIC_ACCOUNT_NAMES}
    return names, {e for e in emails if "@" in e}


def personal_path_hits(text: str, names: set[str], emails: set[str]) -> list[str]:
    r"""Personal identifiers in `text`: a home-directory PATH naming one of
    `names` (`C:/Users/<n>`, `C:\Users\<n>`, `/home/<n>`, `/c/Users/<n>`),
    or any of `emails` verbatim. Case-insensitive.

    Path-shaped on purpose: a bare account name is also a substring of ordinary
    words ("profiling", "filing"), and a bare-substring rule would fire on clean
    files until someone turned it off.
    """
    hits: list[str] = []
    for n in sorted(names):
        pat = re.compile(r"(?:Users|home)[\\/]+" + re.escape(n) + r"(?![A-Za-z0-9_.-])",
                         re.IGNORECASE)
        hits += sorted({m.group(0) for m in pat.finditer(text)})
    low = text.lower()
    hits += sorted(e for e in emails if e.lower() in low)
    return hits


GATE_MODES = ("all", "allowlist")


def scan_for_leaks(repo_root: Path, files: list[Path], *, gates: str = "all") -> list[str]:
    """Reasons the given files must NOT be mirrored. Empty list == clean.

    WHAT THIS CATCHES
      * any file containing a private seed value verbatim;
      * any file sharing a {MINRUN}-character verbatim run (at ANY alignment)
        with a held-out
        artifact — i.e. a paragraph of a held-out paper pasted into a scorer
        fixture, an arena.yaml, or a comment, none of which a path rule sees.

    WHAT IT DOES NOT CATCH
      * paraphrase, translation, or summarisation of held-out content;
      * a gold ANSWER that never appears in a `_held_out/` file (e.g. one only
        ever computed at run time);
      * verbatim runs shorter than {MINRUN} characters.

    It is a backstop for copy-paste, which is the realistic accident. It is not
    a proof of non-disclosure, and the docs must not claim it is.
    """
    if gates not in GATE_MODES:
        raise ValueError(f"gates must be one of {GATE_MODES}, got {gates!r}")
    reasons: list[str] = []
    # Unlisted (owner-gated) arenas: checked in every gate mode, on the bytes the
    # mirror would WRITE, so the filtered registry passes and the raw one would not.
    reasons += unlisted_leaks(repo_root, files)
    seeds = private_seed_values(repo_root)
    # One look at the corpora per scan: each call runs git and walks every corpus (review 2026-11-08).
    ho_found = held_out_dirs(repo_root)
    ho_shingles, ho_files = held_out_shingles(repo_root, found=ho_found)
    ho_by_file: dict[str, tuple[str, set[str]]] | None = None  # built only if a file acknowledgement is met

    # A module that REACHES the gold path is as dangerous as gold itself, and
    # the verbatim scan below cannot see it: such a file contains code that
    # reads the answer key, not the answer key. `framework/gold/` reached the
    # first mirror build through a blanket `framework/**/*.py` allowlist, and
    # only a human reading the file list caught it. So the marker check that
    # already governs ARENAS now runs over every mirrored Python file too.
    for rel in files:
        if rel.suffix != ".py" or rel.as_posix() in MARKER_VOCABULARY_FILES:
            continue
        try:
            code = code_only((repo_root / rel).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        hits = sorted({m for m in PRIVATE_GOLD_MARKERS if m in code})
        if hits:
            reasons.append(
                f"{rel}: reaches the real-paper gold path ({', '.join(hits)}). Publishing a "
                f"module that resolves gold publishes the route to the answer key, even "
                f"though the file contains no gold text for the verbatim scan to find."
            )

    # A home-directory path or email that identifies whoever is building the
    # mirror. `repo_templates.yaml` carried the owner's real Windows profile path
    # as a "synthetic" bad-path example and this gate could not
    # see it: it compares against seeds and held-out text, and a personal path is
    # neither. Runs in both gate modes -- it needs no corpora.
    names, emails = personal_identity(repo_root)
    for rel in files:
        p = repo_root / rel
        if p.suffix not in _TEXT_SUFFIXES:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        found = personal_path_hits(text, names, emails)
        if found:
            reasons.append(
                f"{rel}: names the person building this mirror ({len(found)} "
                f"identifier(s): a home-directory path or email). Replace it with an "
                f"invented placeholder of the same shape."
            )

    # The path/marker half is complete. In "allowlist" mode that is the whole
    # contract, so return WITHOUT running the non-vacuity refusal below — which
    # would otherwise fire on every machine that legitimately has no corpora
    # (CI), and which is the reason this gate was red on every push for a week.
    # The caller asked for the half that does not need the corpora; it gets
    # exactly that, and the printed mode says so.
    if gates == "allowlist":
        return reasons

    # Non-vacuity. A scan that examined nothing must not report "clean" —
    # that is the exact shape of false confidence this project keeps re-learning.
    if not seeds and not ho_shingles:
        reasons.append(
            "REFUSING TO CERTIFY: found no private seeds and no held-out material to "
            "scan against. Either the arenas root is wrong or the corpora moved — "
            "a scan with nothing to compare cannot clear anything."
        )
        return reasons
    # Partial vacuity (d-e70d05): one missing corpus is one arena's private text the scan
    # cannot see, and the count-of-zero guard above walks past it.
    _dirs, missing_corpora = ho_found
    if missing_corpora:
        reasons.append(
            f"REFUSING TO CERTIFY: {len(missing_corpora)} required held-out corpus/corpora "
            f"found neither in this checkout nor in the main checkout: {', '.join(missing_corpora)}. "
            "The verbatim scan cannot clear text it has nothing to compare against. Restore "
            "the corpus, or remove it from framework/publish.py REQUIRED_HELD_OUT_CORPORA if "
            "the arena no longer has one."
        )

    for rel in files:
        p = repo_root / rel
        if p.suffix not in _TEXT_SUFFIXES and p.suffix not in _LEAK_SCAN_ALSO:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            reasons.append(f"{rel}: unreadable ({exc}) — cannot certify, so not mirrored")
            continue
        for seed in seeds:
            if seed in text:
                reasons.append(f"{rel}: contains a .private_seed value verbatim")
        if ho_shingles:
            # Stride 1 on the candidate: see _shingles for why symmetry here
            # silently defeats the whole check.
            overlap = (_text_shingles(text, p.suffix, 1) & ho_shingles) - set(ACKNOWLEDGED_OVERLAPS)
            ack = ACKNOWLEDGED_FILE_OVERLAPS.get(rel.as_posix())
            if (overlap and ack and ack[:2] == (_normalised_sha256(text), _window_set_sha256(overlap))
                    and ack[3] == len(overlap)):
                if ho_by_file is None:
                    ho_by_file = _held_out_file_shingles(repo_root, found=ho_found)
                if ack[2] == _sources_sha256(overlap, ho_by_file):
                    continue
            if overlap:
                stale = (" A file acknowledgement for it no longer matches (the file, what it shares, or a held-out "
                         "file it shares with changed): review the overlap again before renewing it." if ack else "")
                reasons.append(
                    f"{rel}: shares {len(overlap)} verbatim {SHINGLE_CHARS}-char window(s) "
                    f"with held-out material. If a window is shared BOILERPLATE rather "
                    f"than an answer, add its fingerprint to ACKNOWLEDGED_OVERLAPS with "
                    f"a reason: {sorted(overlap)[:3]}.{stale}"
                )
    return reasons


def _normalised_sha256(text: str) -> str:
    """The text as the shingler sees it (whitespace-normalised), so line endings do not matter."""
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _window_set_sha256(windows: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(windows)).encode("utf-8")).hexdigest()


def _held_out_file_shingles(repo_root: Path, *, found: tuple[list[Path], list[str]] | None = None
                            ) -> dict[str, tuple[str, set[str]]]:
    """``posix path -> (normalised text sha256, coarse-stride windows)`` for every local held-out file."""
    out: dict[str, tuple[str, set[str]]] = {}
    for held_out_dir in (found if found is not None else held_out_dirs(repo_root))[0]:
        # Keyed relative to the checkout that holds the corpus, so a key is the same
        # path whether the scan runs in the main checkout or a worktree.
        base = held_out_dir.parents[4]  # <root>/arenas/<arena>/task_sets/<v>/_held_out
        for p in held_out_dir.rglob("*"):
            if not p.is_file():
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            out[p.relative_to(base).as_posix()] = (_normalised_sha256(text),
                                                         _text_shingles(text, p.suffix, SHINGLE_STRIDE))
    return out


def _sources_sha256(overlap: set[str], ho_by_file: dict[str, tuple[str, set[str]]]) -> str:
    """Pin the HELD-OUT side: which held-out files the shared windows come from, at what content.

    The window set alone misses a held-out file that changes around windows it still shares
    (consult 2026-11-01, Sonnet): the public text is unchanged, but what it sits next to in the
    held-out item is not, so the overlap must be reviewed again. Windows no local held-out file
    accounts for (custody papers) are counted, so a change in them shows too.
    """
    lines, seen = [], set()
    for path in sorted(ho_by_file):
        text_sha, windows = ho_by_file[path]
        if windows & overlap:
            lines.append(f"{path}\t{text_sha}")
            seen |= windows & overlap
    lines.append(f"unattributed\t{len(overlap - seen)}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def file_overlap_acknowledgement(repo_root: Path, rel: Path) -> tuple[str, str, str, int]:
    """``(text sha256, window-set sha256, held-out sources sha256, n windows)`` for an
    ACKNOWLEDGED_FILE_OVERLAPS entry.

    Run only after the file's overlap has been reviewed; the entry then holds until the file,
    what it shares, or a held-out file it shares with changes.
    """
    ho_found = held_out_dirs(repo_root)
    ho_shingles, _ = held_out_shingles(repo_root, found=ho_found)
    text = (repo_root / rel).read_text(encoding="utf-8", errors="replace")
    overlap = (_text_shingles(text, rel.suffix, 1) & ho_shingles) - set(ACKNOWLEDGED_OVERLAPS)
    return (_normalised_sha256(text), _window_set_sha256(overlap),
            _sources_sha256(overlap, _held_out_file_shingles(repo_root, found=ho_found)), len(overlap))


scan_for_leaks.__doc__ = (scan_for_leaks.__doc__ or "").replace("{MINRUN}", str(MIN_DETECTED_RUN))
