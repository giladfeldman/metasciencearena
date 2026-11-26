# stats-extraction-v1

Synthetic, adversarial benchmark for stats extraction (NHST + effect sizes + CIs) across 6 difficulty tiers with deception injection. **First trial.**

See the design spec: `docs/superpowers/specs/2026-04-29-stats-extraction-arena-design.md`.

In v1, all "players" are invoked by us — this is not a public-submission tournament.

## Run

```bash
# Use the project venv — a bare `python` on the dev box resolves to a different
# interpreter with an incomplete package set. R tools also need RSCRIPT_BINARY.
RSCRIPT_BINARY="C:/Program Files/R/R-4.4.0/bin/Rscript.exe" PYTHONPATH=$(pwd) \
  .venv/Scripts/python.exe -m framework run --arena stats-extraction-v1 --task-set v1 \
  --players statcheck escimate claude-opus-4-8-stats claude-sonnet-5-stats claude-haiku-4-5-stats
.venv/Scripts/python.exe -m framework leaderboard --arena stats-extraction-v1 --task-set v1
```

## Known defects of the published task sets (dated 2026-11-16)

- **A span that contains the gold anchor localises it (d-08021c).** Task sets v1-v6 (formula
  `stats-extraction-PxRxV-v3`) match an extraction to a gold value when either span contains
  the other, so one span covering the whole input localises every value; only kind and value
  then decide the match. Task set v7 (formula `-v4`, not yet run) locates each quote in the
  input and refuses one longer than 200 characters or running across a sentence break
  (`tests/test_scorer_v7.py::test_a_quote_running_across_sentences_matches_nothing`; the v6
  control `test_control_v6_credits_a_whole_text_span` pins the old behaviour). v2, v3, v5
  and v6 hold held-out records, so by the owner's 2026-11-16 decision their scores stand
  under this note until v7 replaces them.
- **Two v1-v6 report columns read 1.0 when nothing was measured** (d-c011d5):
  `verification_score` when no matched item is checkable, and `calibration` when there is no
  extraction. In primary, the 1.0 verification factor is the intended drop-out (the head has
  no evidence either way), so primary is right; only the reported column claims a perfect
  score it did not measure. v7 reports such a component as not measured.
