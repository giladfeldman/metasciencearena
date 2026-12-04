"""Rule A (one instrument, one config) compares Gemini sampling keys too (d-3a8523).

MECHANISM. ``_declared_settings`` read the OpenAI-shaped inference config and cli_effort, but not
``gemini_temperature`` / ``gemini_seed`` / ``gemini_response_json``; two Gemini entries that differ
only in seed or JSON mode could share an instrument name. One known violation is exempted by name
with an expiry, owner decision pending (D3 in the private decision log, 2026-12-02).
"""
import datetime as dt

from framework import identity


def _g(pid, **kw):
    e = {"player_id": pid, "player_version": "gemini-x", "instrument": "gem-x",
         "adapter_class": "GeminiGenerateContentAdapter", "gemini_model": "gemini-x"}
    e.update(kw)
    return e


def test_seed_difference_under_one_name_is_a_violation():
    probs = identity.audit_registry([_g("a", gemini_seed=7), _g("b")])
    assert any("DIFFERENT inference configs" in p for p in probs)


def test_temperature_and_json_mode_differences_are_violations():
    assert identity.audit_registry([_g("a", gemini_temperature=0), _g("b", gemini_temperature=1)])
    assert identity.audit_registry([_g("a", gemini_response_json=True), _g("b")])


def test_same_sampling_is_clean():
    assert identity.audit_registry([_g("a", gemini_seed=7), _g("b", gemini_seed=7)]) == []


def test_the_exemption_covers_only_its_named_instrument_and_expires():
    name, (debt, expires) = next(iter(identity.RULE_A_PENDING_RENAMES.items()))
    assert debt == "d-3a8523"
    clean = identity.audit_registry([_g("a", instrument=name, gemini_seed=7), _g("b", instrument=name)],
                                    today=dt.date(2026, 12, 2))
    assert clean == []
    late = identity.audit_registry([_g("a", instrument=name, gemini_seed=7), _g("b", instrument=name)],
                                   today=dt.date.fromisoformat(expires) + dt.timedelta(days=1))
    assert any("DIFFERENT inference configs" in p for p in late)


def test_an_exemption_with_no_violation_left_is_reported(monkeypatch):
    # Judged as a WHOLE registry (the private repo). The mirror's filtered copy may drop
    # one arm of the pair, so there the report is suppressed (next test).
    from framework import publish
    monkeypatch.setattr(publish, "IN_PUBLIC_MIRROR", False)
    name = next(iter(identity.RULE_A_PENDING_RENAMES))
    probs = identity.audit_registry([_g("a", instrument=name, gemini_seed=7)], today=dt.date(2026, 12, 2))
    assert any("no longer needed" in p for p in probs)


def test_the_public_subset_does_not_report_a_split_pair_as_stale(monkeypatch):
    from framework import publish
    monkeypatch.setattr(publish, "IN_PUBLIC_MIRROR", True)
    name = next(iter(identity.RULE_A_PENDING_RENAMES))
    probs = identity.audit_registry([_g("a", instrument=name, gemini_seed=7)], today=dt.date(2026, 12, 2))
    assert not any("no longer needed" in p for p in probs)
