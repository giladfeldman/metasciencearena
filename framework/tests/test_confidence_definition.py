"""One definition of confidence everywhere: P(your answer is correct) (d-de6e39, d-ba7723).

Every arena whose scorer reads a player's `confidence` scores it against correctness (a Brier
score or 1 - |confidence - correct|). A prompt that leaves confidence undefined invites the
other reading, P(the item has a problem / the effect is evidential), under which a perfect
answer scores 0.18-0.29 (audit 2026-11-08). Each such arena's NEWEST prompt version must state
the definition. Older versions stay as they are: stored runs used them (never edit a used
prompt); the next run of each arena uses the version listed here.
"""
import re
from pathlib import Path

import pytest

from framework.publish import IN_PUBLIC_MIRROR

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "players" / "prompts"

#: arena -> its newest prompt version, which must define confidence as P(correct).
NEWEST = {
    "effect-size-conversion-v1": "effect_size_conversion_v2.txt",
    "grim-consistency-v1": "grim_consistency_v2.txt",
    "open-practices-repro-v1": "open_practices_repro_v2.txt",
    "p-curve-v1": "pcurve_evidential_v3.txt",
    "power-reporting-v1": "power_reporting_v2.txt",
    "prereg-deviation-fullpaper-v1": "prereg_deviation_fullpaper_v2.txt",
    "prereg-deviation-v1": "prereg_deviation_v4.txt",  # task set v4 (draft, 2026-11-28): hit-minus-false-alarm scoring
    "prereg-extraction-v1": "prereg_extraction_v2.txt",
    "reference-integrity-v1": "reference_integrity_v3.txt",
    "reporting-completeness-v1": "reporting_completeness_v3.txt",
    "significance-language-v1": "significance_language_v2.txt",
    "sprite-plausibility-v1": "sprite_plausibility_v2.txt",
    "stats-extraction-v1": "stats_extraction_v2.txt",
    "transparency-statements-v1": "transparency_statements_v2.txt",
    "zcurve-evidential-v1": "zcurve_evidential_v2.txt",
}
#: Scorers that read `confidence` although the current prompt asks for none (with why).
NOT_ASKED = {
    "publication-bias-v1": "task set v2's statistics prompt (publication_bias_v2.txt) asks for no confidence",
}

DEFINITION = re.compile(
    r"probability, from 0 to 1, that [^.\n]*\bcorrect"
    r"|certainty that you (?:read|TRANSCRIBED) (?:this|the) value correctly", re.I)


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not all((ROOT / "arenas" / a).is_dir() for a in {**NEWEST, **NOT_ASKED}),
                    reason="every arena this list names (some are private) is not in the public mirror -- NOT verified here")
def test_every_confidence_reading_scorer_is_covered():
    reading = {p.parent.name for p in (ROOT / "arenas").glob("*/scorer.py")
               if re.search(r"""["']confidence["']""", p.read_text(encoding="utf-8"))}
    assert reading == set(NEWEST) | set(NOT_ASKED)


@pytest.mark.parametrize("arena", sorted(NEWEST))
def test_the_newest_prompt_defines_confidence_as_p_correct(arena):
    text = (PROMPTS / NEWEST[arena]).read_text(encoding="utf-8")
    assert DEFINITION.search(text), f"{NEWEST[arena]} does not define confidence as P(correct)"


@pytest.mark.parametrize("arena", sorted(NEWEST))
def test_no_newer_prompt_version_is_missed(arena):
    name = NEWEST[arena]
    stem = re.sub(r"_v\d+$", "", name[:-4])
    versions = [p.name for p in PROMPTS.glob(f"{stem}_v*.txt") if re.fullmatch(rf"{stem}_v\d+\.txt", p.name)]
    newest = max(versions, key=lambda n: int(re.search(r"_v(\d+)\.txt$", n).group(1)), default=name)
    assert newest == name, f"{arena}: {newest} is newer than the listed {name}"


#: Versions minted for the definition (2026-11-12): each must equal its predecessor except
#: for lines that mention confidence, so no earlier fix is lost by copying the wrong base.
#: prereg_deviation_v4.txt was minted later for a scoring change, not for the definition, so it is
#: checked by the newest-prompt test above and v3 keeps its minted-version check here.
MINTED_2026_11_12 = sorted((set(NEWEST.values()) | {"reporting_completeness_v2.txt", "reference_integrity_v2.txt",
                                                    "prereg_deviation_v3.txt"})
                           - {"stats_extraction_v2.txt", "sprite_plausibility_v2.txt", "prereg_deviation_v4.txt"})
#: Versions minted for another fix on top of a confidence version: the lines each may change.
OTHER_FIX = {
    # task set v2 (d-a6994c): r, b and the other effect-size statistics count as an effect size
    "reporting_completeness_v3.txt": ("- missing_effect_size:",),
    # task set v2 (d-e05f73, d-4010ed): real-work framing, sharper kinds, replication rule
    "reference_integrity_v3.txt": ("Every reference names a real published work", "- metadata_mismatch:",
                                   "- miscitation:", "- replication_uncited:", "- invalid_doi:",
                                   "Return ONE record per reference"),
    # task set v3 (2026-11-12): full preregistration + short paper about one study
    "prereg_deviation_v3.txt": ("The preregistration and the paper are full documents about ONE study.",),
}


def _predecessor(name):
    stem, n = re.match(r"(.+)_v(\d+)\.txt$", name).groups()
    return f"{stem}.txt" if int(n) == 2 else f"{stem}_v{int(n) - 1}.txt"


@pytest.mark.parametrize("name", MINTED_2026_11_12)
def test_a_minted_version_changes_only_the_confidence_lines(name):
    def body(n):
        lines = (PROMPTS / n).read_text(encoding="utf-8").splitlines()
        return [ln for ln in lines if "confidence" not in ln.lower() and ln.strip()
                and not ln.startswith(OTHER_FIX.get(name, ("@@ never a line start @@",)))]
    assert body(name) == body(_predecessor(name))
