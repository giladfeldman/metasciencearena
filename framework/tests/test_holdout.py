"""Unit tests for the framework.holdout redaction contract."""
from __future__ import annotations

import json

from framework.holdout import (
    gold_keys,
    held_out_leak_reasons,
    is_held_out,
    redact_ground_truth_entry,
    redact_held_out_record,
    strip_gold,
)
import pytest

from framework.publish import IN_PUBLIC_MIRROR
from pathlib import Path


def test_is_held_out_defaults_to_true_when_unlabeled() -> None:
    assert is_held_out({"visibility": "held_out"}) is True
    assert is_held_out({"visibility": "public"}) is False
    assert is_held_out({}) is True            # safe direction: over-redact
    assert is_held_out(None) is True


def test_gold_keys_and_strip_gold() -> None:
    gt = {"doc_id": "x", "section_count": 3, "gold_sections": [1], "gold_full_text": "S"}
    assert sorted(gold_keys(gt)) == ["gold_full_text", "gold_sections"]
    assert strip_gold(gt) == {"doc_id": "x", "section_count": 3}
    assert strip_gold(None) == {}


def test_redact_ground_truth_entry_strips_held_out_gold_keeps_metadata() -> None:
    entry = {
        "envelope": {"visibility": "held_out", "difficulty": {"a": 1}},
        "ground_truth": {"doc_id": "PMC1", "source_kind": "real-pmc",
                         "section_count": 3, "gold_sections": [1, 2], "gold_full_text": "SECRET"},
    }
    out = redact_ground_truth_entry(entry)
    assert out["ground_truth"] == {"doc_id": "PMC1", "source_kind": "real-pmc", "section_count": 3}
    assert out["envelope"]["difficulty"] == {"a": 1}        # metadata preserved
    assert held_out_leak_reasons(out, kind="ground_truth") == []
    # original object not mutated
    assert "gold_full_text" in entry["ground_truth"]


def test_redact_ground_truth_entry_passes_public_through() -> None:
    entry = {"envelope": {"visibility": "public"}, "ground_truth": {"gold_x": "KEEP"}}
    assert redact_ground_truth_entry(entry)["ground_truth"] == {"gold_x": "KEEP"}


def test_redact_held_out_record_blanks_output_hash_breakdown_keeps_primary() -> None:
    rec = {
        "task_visibility": "held_out",
        "output": {"full_text": "SECRET", "sections": [1]},
        "input_hash": "deadbeef",
        "score": {"primary": 0.8, "breakdown": {"heading_f1": 0.5, "n_sections_gold": 4},
                  "findings": [{"category": "c", "count": 2}]},
    }
    out = redact_held_out_record(rec)
    assert out["output"] == {}
    assert out["input_hash"] == "<redacted>"                # schema needs the key
    assert out["score"]["breakdown"] == {}
    assert out["score"]["primary"] == 0.8                   # ranking survives
    assert out["score"]["findings"] == [{"category": "c", "count": 2}]  # untouched
    assert held_out_leak_reasons(out, kind="record") == []
    # original not mutated
    assert rec["output"]["full_text"] == "SECRET"


def test_redact_held_out_record_keeps_error_TYPE_but_drops_the_message() -> None:
    """The error marker survives redaction; its message body does not.

    This test previously asserted the FULL message was preserved
    ("TimeoutError: boom"). That was the defect, not the contract: the ``error``
    key exempts a held-out breakdown from every other check in the module, so
    an unbounded string there is an uncontrolled channel out of a held-out task.
    Found by cross-model review (codex, 2026-08-07) and reproduced — see
    ``test_held_out_error_message_body_is_a_leak`` below for the payload that
    used to pass clean.

    The type is kept because that is the part maintainers actually act on
    (timeout vs HTTP vs scorer crash), and it carries no task content.
    """
    rec = {"task_visibility": "held_out", "output": {},
           "score": {"primary": 0.0, "breakdown": {"error": "TimeoutError: boom"}}}
    out = redact_held_out_record(rec)
    assert out["score"]["breakdown"] == {"error": "TimeoutError"}
    assert held_out_leak_reasons(out, kind="record") == []


def test_held_out_error_message_body_is_a_leak() -> None:
    """A gold value smuggled into an error string must NOT read as clean."""
    leaking = {"task_visibility": "held_out", "output": {}, "input_hash": "<redacted>",
               "score": {"primary": 0.0, "breakdown": {"error": "AssertionError: expected 'THE GOLD'"}}}
    reasons = held_out_leak_reasons(leaking, kind="record")
    assert reasons, "an error message body must be reported as a leak"
    assert "message body" in reasons[0]
    # And redaction must actually remove it.
    assert redact_held_out_record(leaking)["score"]["breakdown"] == {"error": "AssertionError"}


def test_held_out_error_breakdown_may_not_smuggle_other_keys() -> None:
    """`error` exempts the breakdown — it must not become a container."""
    rec = {"task_visibility": "held_out", "output": {}, "input_hash": "<redacted>",
           "score": {"primary": 0.0, "breakdown": {"error": "TimeoutError", "per_task": "SECRET"}}}
    reasons = held_out_leak_reasons(rec, kind="record")
    assert any("beside 'error'" in r for r in reasons), reasons


def test_redact_held_out_record_passes_public_through() -> None:
    rec = {"task_visibility": "public", "output": {"a": 1}, "input_hash": "h",
           "score": {"primary": 1.0, "breakdown": {"x": 1}}}
    out = redact_held_out_record(rec)
    assert out["output"] == {"a": 1}
    assert out["input_hash"] == "h"
    assert out["score"]["breakdown"] == {"x": 1}


def test_leak_reasons_flags_each_channel() -> None:
    leaky_gt = {"envelope": {"visibility": "held_out"}, "ground_truth": {"gold_x": 1}}
    assert held_out_leak_reasons(leaky_gt, kind="ground_truth")
    leaky_rec = {"task_visibility": "held_out", "output": {"a": 1}, "input_hash": "h",
                 "score": {"breakdown": {"k": 1}}}
    reasons = held_out_leak_reasons(leaky_rec, kind="record")
    assert any("output" in r for r in reasons)
    assert any("input_hash" in r for r in reasons)
    assert any("breakdown" in r for r in reasons)


def test_held_out_envelope_input_is_redacted():
    """The held-out INPUT can itself be the secret, not just the gold.

    Added 2026-08-04 with code-translation-r-v1's real `_held_out/` corpus. For a
    document arena the bytes were already omitted upstream, so stripping only
    `ground_truth` sufficed. But here the held-out SOURCE SCRIPT is the very
    thing players must not have seen — publishing it in the tracked dump would
    defeat the split entirely while every existing contamination test still
    passed (they only look at gold fields).
    """
    from framework.holdout import redact_ground_truth_entry, REDACTED_INPUT

    entry = {
        "envelope": {
            "task_id": "t-holdout", "visibility": "held_out",
            "difficulty": {"tier": 2},
            "input": {"source_language": "spss",
                      "source_code": "T-TEST PAIRS=pre WITH post (PAIRED).",
                      "required_statistics": ["t_statistic"]},
        },
        "ground_truth": {"tier": 2, "gold_statistics": {"t_statistic": -7.93}},
    }
    out = redact_ground_truth_entry(entry)

    assert out["envelope"]["input"]["source_code"] == REDACTED_INPUT
    assert not [k for k in out["ground_truth"] if k.startswith("gold")]
    # Non-revealing metadata must survive — the leaderboard renders the split.
    assert out["envelope"]["input"]["required_statistics"] == ["t_statistic"]
    assert out["envelope"]["difficulty"] == {"tier": 2}
    # And the original must not be mutated.
    assert entry["envelope"]["input"]["source_code"].startswith("T-TEST")


def test_held_out_document_inputs_are_redacted_from_the_dump():
    """Paper, preregistration, repository, dataset and pre-rendered prompt inputs
    (code-paper-consistency-v1, prereg-deviation-*, citation-claim-fidelity-v1) are the
    held-out secret exactly as a source script is, so the dump must blank them too."""
    from framework.holdout import redact_ground_truth_entry, REDACTED_INPUT

    secret = {"paper": {"title": "T", "text": "Method ..."}, "preregistration": "We will ...",
              "repository": {"files": [{"path": "run_all.R", "content": "x <- 1"}]},
              "dataset": {"path": "data/d.csv", "csv": "pid\n1\n"},
              "prompt_fields": {"paper": "Method ...", "repository": "1 | x <- 1"}}
    entry = {"envelope": {"task_id": "t-held", "visibility": "held_out", "difficulty": {"n": 1},
                          "input": {**secret, "group_size": 3}},
             "ground_truth": {"mistake_kinds": ["model_mismatch"], "gold_mismatches": [{"type": "x"}]}}
    out = redact_ground_truth_entry(entry)
    for key in secret:
        assert out["envelope"]["input"][key] == REDACTED_INPUT, key
    assert out["envelope"]["input"]["group_size"] == 3          # non-revealing metadata survives
    assert not [k for k in out["ground_truth"] if k.startswith("gold")]
    assert entry["envelope"]["input"]["paper"]["title"] == "T"  # not mutated
    public = {**entry, "envelope": {**entry["envelope"], "visibility": "public"}}
    assert redact_ground_truth_entry(public)["envelope"]["input"]["dataset"] == secret["dataset"]


def test_public_envelope_input_is_untouched():
    """Redaction must not blank a PUBLIC task's input — players need it."""
    from framework.holdout import redact_ground_truth_entry

    entry = {
        "envelope": {"task_id": "t-pub", "visibility": "public",
                     "input": {"source_code": "DESCRIPTIVES VARIABLES=age."}},
        "ground_truth": {"gold_statistics": {"mean_age": 42.0}},
    }
    out = redact_ground_truth_entry(entry)
    assert out["envelope"]["input"]["source_code"] == "DESCRIPTIVES VARIABLES=age."
    assert out["ground_truth"]["gold_statistics"] == {"mean_age": 42.0}


# --- provenance.seed is a held-out leak channel (2026-08-09) ------------------


def test_redaction_strips_provenance_seed_for_held_out_records():
    """The private SEED is the entire secret, and it rode in `provenance.seed`.

    `redact_held_out_record` closed output / input_hash / score.breakdown but left
    `provenance.seed` untouched, and private run files ARE tracked (13 of them).
    That is half of the original stats-extraction-v1 exposure — the module docstring
    of `test_private_seed_not_in_tracked_files.py` names both channels: "36 tracked
    run records carry `provenance.seed` verbatim, and the same integer is embedded
    in every one of their `task_id`s".

    Task set v2 fixed the task_id channel (hashed discriminator) and, on the first
    private run, republished the freshly-rotated seed through this one. Anyone with
    repo access could read it straight out of the committed JSONL and regenerate the
    entire held-out split, gold included.

    Nothing legitimately consumes the raw seed from a record: reproducing a private
    run requires `.private_seed` regardless.
    """
    record = {
        "task_id": "t-tier1-d1-0-sabc12345",
        "task_visibility": "held_out",
        "output": {"x": 1},
        "input_hash": "a" * 64,
        "score": {"primary": 0.5, "breakdown": {"precision": 1.0}},
        "provenance": {"seed": 987654321, "split": "private", "host": "box"},
    }
    out = redact_held_out_record(record)
    assert out["provenance"]["seed"] != 987654321
    assert "987654321" not in json.dumps(out), "the seed survived somewhere in the record"
    # The key must remain so the record shape is stable for consumers.
    assert "seed" in out["provenance"]
    # Non-secret provenance is untouched.
    assert out["provenance"]["host"] == "box"
    assert out["provenance"]["split"] == "private"


def test_redaction_leaves_public_record_provenance_alone():
    """The revealed seed is committed in arena.yaml — publishing it aids reproduction."""
    record = {
        "task_id": "t-tier1-d1-0-s5feceb66",
        "task_visibility": "public",
        "output": {"x": 1},
        "input_hash": "b" * 64,
        "score": {"primary": 0.5, "breakdown": {"precision": 1.0}},
        "provenance": {"seed": 0, "split": "revealed"},
    }
    out = redact_held_out_record(record)
    assert out["provenance"]["seed"] == 0


# ---------------------------------------------------------------------------
# Regression: `usage` must be stripped from held-out records.
#
# Found 2026-08-14 while wiring token/cost capture through to the published
# mirror (R2). The run_record schema has documented since 2026-08-13 that a
# held-out record's `usage` is stripped "where prompt_tokens is a near-exact
# proxy for input document length" — but NEITHER redaction boundary implemented
# it (`framework.holdout.redact_held_out_record`, nor `redactHeldOutRecord` in
# leaderboard-app/scripts/build-data.mjs), and `leak_reasons` did not look for
# it either.
#
# Latent until now only because no record carried `usage` at all. Publishing
# tokens turns it into a live egress of a document-length proxy for every
# held-out PDF — i.e. the schema promised a redaction the code never performed.
# ---------------------------------------------------------------------------


def _held_out_record_with_usage() -> dict:
    return {
        "run_id": "r1",
        "arena_id": "pdf-text-fidelity-v1",
        "task_set_version": "v1",
        "task_id": "t1",
        "player_id": "p1",
        "player_version": "1.0.0",
        "player_type": "ai-model",
        "task_visibility": "held_out",
        "input_hash": "sha256:deadbeef",
        "output": {"text": "..."},
        "score": {"primary": 0.5, "breakdown": {"f1": 0.5}},
        "timestamp_utc": "2026-08-14T00:00:00Z",
        # prompt_tokens is a near-exact proxy for the length of the held-out PDF.
        "usage": {"prompt_tokens": 41234, "completion_tokens": 812, "total_tokens": 42046},
    }


def test_redact_held_out_record_strips_usage():
    out = redact_held_out_record(_held_out_record_with_usage())
    assert "usage" not in out, (
        "held-out record kept `usage`; prompt_tokens leaks input document length"
    )


def test_leak_reasons_flags_usage_on_held_out_record():
    reasons = held_out_leak_reasons(_held_out_record_with_usage(), kind="record")
    assert any("usage" in r for r in reasons), (
        f"held_out_leak_reasons ignored a held-out record carrying usage; got {reasons}"
    )


def test_redact_held_out_record_keeps_usage_on_public_record():
    rec = _held_out_record_with_usage()
    rec["task_visibility"] = "public"
    out = redact_held_out_record(rec)
    assert out.get("usage", {}).get("prompt_tokens") == 41234, (
        "public records must keep usage — that is the whole point of capturing it"
    )


def test_leak_reasons_flag_an_unreduced_model_call_block_and_pass_a_reduced_one():
    # Review 2026-11-02: the guard had no model_call check, so a held-out record whose CLI
    # call block kept a session id or a host-skills digest passed it.
    block = {"recorder_version": 1, "session_id": "s", "started_utc": "t",
             "launch": {"binary": "claude", "argv": ["claude", "--session-id", "s"]},
             "facts": {"effort_sent": "medium", "context_injections": {"host_skills_text": "d"}},
             "checks": {"effort_applied": True, "context_injections": {"host_skills_text": "d"}}}
    rec = {"task_visibility": "held_out", "model_call": block}
    assert any("model_call" in r for r in held_out_leak_reasons(rec, kind="record"))
    assert held_out_leak_reasons(redact_held_out_record(rec), kind="record") == []
    # A public record is not checked.
    assert held_out_leak_reasons({**rec, "task_visibility": "public"}, kind="record") == []


def test_a_held_out_task_id_that_carries_the_seed_is_refused_not_published() -> None:
    """Sol 6.1 (tier-3 consult 2026-11-08): `grim-t1-0-s123456789` kept its seed through
    redaction (only provenance.seed was replaced) and the leak check returned []. With
    our open generators that id regenerates the whole private split."""
    import pytest

    rec = {"task_visibility": "held_out", "task_id": "grim-t1-0-s123456789", "output": {"x": 1},
           "input_hash": "d" * 64, "provenance": {"seed": 123456789},
           "score": {"primary": 1.0, "breakdown": {}}}
    with pytest.raises(ValueError, match="seed"):
        redact_held_out_record(rec)
    redacted_elsewhere = dict(rec, output={}, input_hash="<redacted>", provenance={"seed": "<redacted>"})
    assert any("seed" in r for r in held_out_leak_reasons(redacted_elsewhere, kind="record"))
    # two-sided: a seed-free private id (stats-extraction v2+ style) passes
    clean = dict(redacted_elsewhere, task_id="se-t1-0-private-3f2a9c")
    assert held_out_leak_reasons(clean, kind="record") == []
    assert redact_held_out_record(dict(rec, task_id="se-t1-0-private-3f2a9c"))["provenance"]["seed"] == "<redacted>"


def test_only_a_named_retired_task_set_may_keep_seed_shaped_ids() -> None:
    rec = {"task_visibility": "held_out", "task_id": "se-t1-0-s1234567", "output": {},
           "input_hash": "<redacted>", "score": {"primary": 1.0, "breakdown": {}}}
    assert held_out_leak_reasons(dict(rec, arena_id="stats-extraction-v1", task_set_version="v1"), kind="record") == []
    assert held_out_leak_reasons(dict(rec, arena_id="stats-extraction-v1", task_set_version="v2"), kind="record")


def test_strip_gold_keeps_only_named_safe_metadata() -> None:
    """d-8892dd: strip_gold removed only `gold*` keys, so `mistake_kinds` (the injected trap's
    type), `scheme` and any answer stored under another name survived into held-out dumps
    (reproduced on review-flaw-detection-v1 and in the tracked code-translation-r v1 dump).
    It is an allowlist now: an unknown key is dropped, the fail-safe direction."""
    gt = {"doc_id": "x", "section_count": 3, "source_kind": "real", "tier": 2,
          "gold_sections": [1], "mistake_kinds": ["paired_vs_independent"], "scheme": "s",
          "records": [{"label": "flag"}], "some_new_answer": 1}
    assert strip_gold(gt) == {"doc_id": "x", "section_count": 3, "source_kind": "real", "tier": 2}


@pytest.mark.skipif(IN_PUBLIC_MIRROR and not any(Path(__file__).resolve().parents[2].glob("arenas/*/task_sets/*/_ground_truth.json")),
                    reason="the tracked _ground_truth.json dumps is not in the public mirror -- NOT verified here")
def test_every_tracked_held_out_dump_carries_only_safe_metadata() -> None:
    import json
    import subprocess
    from pathlib import Path
    from framework.holdout import HELD_OUT_SAFE_GT_KEYS
    root = Path(__file__).resolve().parents[2]
    files = subprocess.run(["git", "ls-files", "arenas/*/task_sets/*/_ground_truth.json"], cwd=root,
                           capture_output=True, text=True, check=True).stdout.split()
    assert len(files) >= 20, "control: the tracked dumps must be found"
    bad, seen = [], 0
    for f in files:
        d = json.loads((root / f).read_text(encoding="utf-8"))
        ents = d.get("tasks") if isinstance(d, dict) and "tasks" in d else (list(d.values()) if isinstance(d, dict) else d)
        for e in ents or []:
            if isinstance(e, dict) and is_held_out(e.get("envelope")) and "envelope" in e:
                seen += 1
                extra = set(e.get("ground_truth") or {}) - HELD_OUT_SAFE_GT_KEYS
                if extra:
                    bad.append((f, (e["envelope"] or {}).get("task_id"), sorted(extra)))
    assert seen >= 100, f"control: expected the held-out dump entries, saw {seen}"
    assert not bad, bad
