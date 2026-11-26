"""Error taxonomy v0 for planted errors.

v0 is coded from the five Institute for Replication (I4R) comments supplied to the pilot
(three AI-pipeline comments, two human comments; custody:
$ARTICLE_REPOSITORY/ground_truth/i4r-pilot-2026-11/comments/). Each kind names the comment(s)
where the real counterpart was documented. Wider coding (I4R discussion-paper series, Brodeur
et al. 2026 Nature, Brodeur et al. 2026 PNAS) is a later version; v0 does not claim frequencies.
"""
from __future__ import annotations

KINDS = {
    "multiplicity_mislabel": {
        "domain": "statistics",
        "desc": "p-values described as multiplicity-adjusted are unadjusted; a claim rests on the unadjusted value",
        "seen_in": ["ai_I4R_on_Askew_2026 (Bonferroni-described p equal unadjusted contrasts)",
                    "ai_I4R_on_heldout_real_paper / human_Mikula (family-wise p = .068 vs printed .034)"],
    },
    "descriptive_mismatch": {
        "domain": "text_vs_data",
        "desc": "a printed descriptive statistic differs from the deposited data",
        "seen_in": ["human_Mikula (3 descriptives differ, 57/58 match)", "ai_I4R_on_heldout_real_paper"],
    },
    "missing_variable": {
        "domain": "missing_materials",
        "desc": "a variable needed for a reported analysis is absent from the deposit",
        "seen_in": ["ai_I4R_on_heldout_real_paper (no torque variables)", "human_Mikula"],
    },
    "code_cannot_run": {
        "domain": "code",
        "desc": "the deposited script cannot run on the deposited data as organised",
        "seen_in": ["ai_I4R_on_Bertin_2025 (script cannot run on the deposited data)",
                    "human_Gonzalez (processed data missing)"],
    },
    "sample_size_inconsistency": {
        "domain": "text_vs_data",
        "desc": "the sample size stated in one place contradicts the analysed sample",
        "seen_in": ["ai_I4R_on_Bertin_2025 (deposit holds one fan fewer than reported)", "human_Gonzalez"],
    },
    "out_of_range_value": {
        "domain": "data_integrity",
        "desc": "a response lies outside the stated measurement scale",
        "seen_in": ["human_Mikula (one response outside the stated scale)"],
    },
    "indirect_identifiers": {
        "domain": "privacy",
        "desc": "the public deposit carries indirect identifiers",
        "seen_in": ["ai_I4R_on_Bertin_2025 (indirect identifiers + free text)",
                    "ai_I4R_on_heldout_real_paper (age, sex, height, weight, BMI)"],
    },
    "statistic_inconsistent": {
        "domain": "statistics",
        "desc": "a printed test statistic is inconsistent with its own df and p-value",
        "seen_in": ["ai_I4R_on_Askew_2026 (attribution of p < .001 ambiguous)",
                    "generic reporting-error class (statcheck)"],
    },
}
