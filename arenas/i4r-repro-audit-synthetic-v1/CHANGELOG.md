# Changelog

## 2026-11-16 — debt-100 text stream
- formula `i4rs-board-s-v3-max-matching-clean-unstated` (d-ffcea7): on the clean twin, an answer whose findings are all `unstated` (no claim checked) is not measured (primary None) instead of 1.0. metacheck-0-4-3-3-i4rs's stored clean-twin record (13 unstated findings, 1.0) is affected; because other players scored the twin, the board's unscoreable policy would count it 0.0 at re-score. Test: `tests/test_clean_twin_unstated.py`. Known defect, not fixed (owner decision, d-455f91): one finding listing many claim keywords matches several gold claims; `tests/test_keyword_dump_probe.py` holds it as a strict xfail.

## 0.1.0 (2026-11-07)

- No gold in the repository: the leaderboard build computes it with the generator
  (`ground_truth_from: generator`). Without custody the generator rebuilds the package with
  `framework/pkgforge` and checks it against pinned sha256s (identical to custody, same fingerprint).
- Declared `revealed_only`, so the arena is publishable and mirrored with `framework/pkgforge`.
- The baseline player is wired (`pilots/i4r/variant/r8_baseline.sh`): it makes the task's own
  Phase-1 snapshot without an auditor call, then runs the baseline once.

- Task set v1: package `noise_wm-001`, error and clean twins, read from custody and checked by sha256.
  Revealed only.
- Prompt v1 is byte-identical to the I4R pilot's Board S prompt. The scorer is an exact port of
  Board S scorer v3.
- Pass bars were committed before any player was scored through this arena: error-twin recall
  ≥ 0.75, and clean twin 1.0.
- **The pilot's Board S scores predate these bars** (`pilots/i4r/REPORT.md`, 2026-11-06). They were
  produced outside the MSA runner and are not results of this arena. No player has run here yet.
