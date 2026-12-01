"""The local Cohere spend cap (framework/cohere_spend.py) refuses BEFORE a call, books the worst
case, settles at reported usage, keeps the worst case when usage is unknown, and stops a run
through runner._play_one instead of becoming an errored record."""
import json
from pathlib import Path

import pytest

from framework import cohere_spend, runner

ROOT = Path(__file__).resolve().parents[2]
ENTRY = {"player_id": "cohere-test", "player_version": "cohere/command-a-03-2025",
         "player_type": "ai-model", "openai_model": "command-a-03-2025",
         "openai_api_key_env": "COHERE_API_KEY", "openai_extra_body": {"max_tokens": 1000},
         "adapter_class": "OpenAIChatCompletionsAdapter", "deterministic": False}
ENV = {"input": {"text": "x" * 1000}, "task_id": "t1", "task_set_version": "v1",
       "visibility": "public"}


@pytest.fixture
def ledger_env(tmp_path, monkeypatch):
    monkeypatch.setenv(cohere_spend.LEDGER_ENV, str(tmp_path / "l.jsonl"))
    cohere_spend._unsettled_streak.clear()
    return tmp_path / "l.jsonl"


def test_unset_budget_refuses(monkeypatch, ledger_env):
    monkeypatch.delenv(cohere_spend.BUDGET_ENV, raising=False)
    called = []
    with pytest.raises(cohere_spend.CohereBudgetExceeded):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: called.append(1), lambda: None)
    assert not called


def test_worst_case_bounds_input_and_output():
    w = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT)
    # >= (1000 bytes + 512 overhead) * $3/M + 1000 * $12/M
    assert w >= (1512 * 3.0 + 1000 * 12.0) / 1e6


def test_over_cap_is_refused_before_the_call(monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "0.001")  # below one task's reservation
    called = []
    with pytest.raises(cohere_spend.CohereBudgetExceeded):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: called.append(1), lambda: None)
    assert not called
    assert not ledger_env.exists() or "reserve" not in ledger_env.read_text()


def test_settles_at_reported_usage(monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "1")
    cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: {"ok": 1},
                            lambda: {"prompt_tokens": 100, "completion_tokens": 10})
    led = cohere_spend.Ledger.from_env()
    assert led.spent_usd() == pytest.approx((100 * 3.0 + 10 * 12.0) / 1e6, abs=1e-6)


def test_unknown_usage_keeps_worst_case(monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "1")

    def boom():
        raise TimeoutError("lost")
    with pytest.raises(TimeoutError):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, boom, lambda: None)
    led = cohere_spend.Ledger.from_env()
    one = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT)
    assert led.spent_usd() == pytest.approx(one * cohere_spend.RETRY_ATTEMPTS, abs=1e-6)


def test_cap_accumulates_and_stops(monkeypatch, ledger_env):
    w = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT) * cohere_spend.RETRY_ATTEMPTS
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, str(w * 2.5))
    for _ in range(2):  # unknown usage -> each keeps its worst case
        with pytest.raises(RuntimeError):
            cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: (_ for _ in ()).throw(RuntimeError()),
                                    lambda: None)
    with pytest.raises(cohere_spend.CohereBudgetExceeded):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: None, lambda: None)


def test_unpriced_model_refused(monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "100")
    e = dict(ENTRY, openai_model="command-unknown-2099")
    with pytest.raises(cohere_spend.CohereBudgetExceeded):
        cohere_spend.guard_play(e, ENV, ROOT, lambda: None, lambda: None)


def test_non_cohere_entry_untouched():
    assert not cohere_spend.is_cohere(dict(ENTRY, openai_api_key_env="GROQ_API_KEY"))


class _Adapter:
    def __init__(self):
        self.calls = 0

    def play_task(self, envelope, *, timeout_s):
        self.calls += 1
        return {}

    def last_usage(self):
        return None


def test_runner_play_one_propagates_the_stop(monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "0.000001")
    a = _Adapter()
    with pytest.raises(cohere_spend.CohereBudgetExceeded):
        runner._play_one(ENV, {}, ENTRY, a, scorer_mod=None, output_validator=None, timeout_s=5,
                         arena_id="x", trials=1, seed=0, split="revealed")
    assert a.calls == 0


def test_every_registry_cohere_model_has_a_ceiling_price():
    import yaml
    reg = yaml.safe_load((ROOT / "players" / "registry.yaml").read_text(encoding="utf-8"))
    ents = reg if isinstance(reg, list) else reg.get("players", [])
    models = {e["openai_model"] for e in ents if isinstance(e, dict) and cohere_spend.is_cohere(e)}
    assert models
    for m in models:
        cohere_spend.ceiling_prices(m)


# --- consult 2026-11-12 (Sonnet, round1) fixes -------------------------------------------

def test_retry_attempts_matches_the_adapter():
    from players.adapters import openai_compatible
    assert cohere_spend.RETRY_ATTEMPTS == openai_compatible._MAX_ATTEMPTS


def test_earlier_attempts_are_booked_at_worst_case(monkeypatch, ledger_env):
    """Sonnet item 1: a retried task books one worst case per failed earlier attempt."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: {}, lambda: {"prompt_tokens": 100, "completion_tokens": 10},
                            lambda: {"attempts": 3}, lambda: {})
    one = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT)
    got = cohere_spend.Ledger.from_env().spent_usd()
    assert got == pytest.approx((100 * 3.0 + 10 * 12.0) / 1e6 + 2 * one, abs=1e-6)


def test_first_attempt_rejection_settles_to_zero(monkeypatch, ledger_env):
    """Sonnet item 2: a 400 is rejected before generation; it must not book a worst case."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    def bad():
        raise RuntimeError("HTTP 400")
    with pytest.raises(RuntimeError):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, bad, lambda: None, lambda: None,
                                lambda: {"http_status": 400, "attempts": 1})
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(0.0, abs=1e-9)


def test_exhausted_429_keeps_reservation(monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    with pytest.raises(RuntimeError):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: (_ for _ in ()).throw(RuntimeError()),
                                lambda: None, lambda: None, lambda: {"http_status": 429, "attempts": 4})
    one = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT)
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(one * 4, abs=1e-6)


def test_consecutive_unsettled_tasks_halt_the_run(monkeypatch, ledger_env):
    """Round 2 finding 3: the halt is raised at the START of the next task, before anything is
    reserved, so the third (paid) task still returns its answer."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    for _ in range(cohere_spend.MAX_CONSECUTIVE_UNSETTLED - 1):
        with pytest.raises(TimeoutError):
            cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: (_ for _ in ()).throw(TimeoutError()),
                                    lambda: None)
    assert cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: {"answer": 1}, lambda: None) == {"answer": 1}
    before = ledger_env.read_text().count('"reserve"')
    called = []
    with pytest.raises(cohere_spend.CohereRunHalted):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: called.append(1), lambda: None)
    assert not called and ledger_env.read_text().count('"reserve"') == before


def test_a_success_resets_the_halt_streak(monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    def fail():
        raise TimeoutError()
    ok = lambda: {"prompt_tokens": 1, "completion_tokens": 1}
    for _ in range(cohere_spend.MAX_CONSECUTIVE_UNSETTLED - 1):
        with pytest.raises(TimeoutError):
            cohere_spend.guard_play(ENTRY, ENV, ROOT, fail, lambda: None)
    cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: {}, ok)
    for _ in range(cohere_spend.MAX_CONSECUTIVE_UNSETTLED - 1):  # streak restarted: no halt yet
        with pytest.raises(TimeoutError):
            cohere_spend.guard_play(ENTRY, ENV, ROOT, fail, lambda: None)


def test_output_booked_from_total_when_larger():
    """Reasoning safety: never book fewer output tokens than total - prompt."""
    u = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 1010}
    assert cohere_spend.usage_usd("command-a-03-2025", u) == pytest.approx((10 * 3.0 + 1000 * 12.0) / 1e6)


def test_period_is_fixed_not_configurable(monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    monkeypatch.setenv("SCIENCEARENA_COHERE_PERIOD", "fresh-zero")
    assert cohere_spend.Ledger.from_env().period == cohere_spend.GRANT_PERIOD


def test_pdftotext_input_bound_is_inflated():
    e = dict(ENTRY, document_to_text="pdftotext")
    assert cohere_spend.input_token_bound(e, ENV, ROOT) > cohere_spend.input_token_bound(ENTRY, ENV, ROOT) * 2


def test_lock_serialises_reservations(monkeypatch, ledger_env):
    """Two processes racing on the last dollars: exactly one reservation wins."""
    import subprocess, sys, textwrap
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "1.0")
    code = textwrap.dedent("""
        import sys; sys.path.insert(0, %r)
        import time
        from framework import cohere_spend
        _orig = cohere_spend.Ledger.remaining_usd
        def slow(self):
            r = _orig(self); time.sleep(0.5); return r   # widen the read-check-append window
        cohere_spend.Ledger.remaining_usd = slow
        start = float(sys.argv[1])
        while time.time() < start:
            time.sleep(0.005)
        led = cohere_spend.Ledger.from_env()
        try:
            led.reserve(0.6, "race"); print("WON")
        except cohere_spend.CohereBudgetExceeded:
            print("LOST")
    """ % str(ROOT))
    import time
    start = str(time.time() + 4.0)
    procs = [subprocess.Popen([sys.executable, "-c", code, start], stdout=subprocess.PIPE, text=True) for _ in range(4)]
    outs = [p.communicate(timeout=60)[0].strip() for p in procs]
    assert outs.count("WON") == 1, outs


def test_contributions_refuse_cohere_players(tmp_path):
    """Round 2 finding 7: behaviour, not a source grep. favouring() plays adapters directly
    (outside _play_one), so a Cohere player must be refused before any play."""
    from framework import contributions
    (tmp_path / "arena.yaml").write_text("task_set_versions: []", encoding="utf-8")
    played = []
    with pytest.raises(contributions.CloudEgressRefused, match="Cohere grant"):
        contributions.favouring(tmp_path, [{"x": 1}], [None], [], registry=[ENTRY],
                                include=[ENTRY["player_id"]],
                                play=lambda e, env, t: played.append(1) or {})
    assert not played


# --- consult 2026-11-12 round 2 (Sonnet) fixes -------------------------------------------

def test_nothing_sent_settles_to_zero_and_does_not_count_toward_the_halt(monkeypatch, ledger_env):
    """Finding 5: a task that failed before any request (pdftotext, str.format KeyError)."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    for _ in range(cohere_spend.MAX_CONSECUTIVE_UNSETTLED + 1):
        with pytest.raises(KeyError):
            cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: {}["missing"], lambda: None,
                                    None, None, lambda: False)
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(0.0, abs=1e-12)


def test_unknown_send_state_keeps_the_reservation(monkeypatch, ledger_env):
    """None means unknown (container crashed / host timeout): never read as 'not sent'."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    with pytest.raises(RuntimeError):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: (_ for _ in ()).throw(RuntimeError()),
                                lambda: None, None, None, lambda: None)
    one = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT)
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(one * 4, abs=1e-9)


def test_zero_prompt_tokens_is_unknown_not_free():
    """Finding 6: a usage block with prompt_tokens 0 is broken, not a $0 call."""
    assert cohere_spend.usage_usd("command-a-03-2025", {"prompt_tokens": 0, "completion_tokens": 0}) is None


def test_settle_above_reservation_is_booked_and_halts(monkeypatch, ledger_env):
    """Finding 6: if the bound or a price row is wrong, the real figure is booked and the run stops."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "100")
    huge = {"prompt_tokens": 5_000_000, "completion_tokens": 10}
    cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: {"a": 1}, lambda: huge)
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(
        cohere_spend.usage_usd("command-a-03-2025", huge), abs=1e-6)
    with pytest.raises(cohere_spend.CohereRunHalted, match="above its"):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: {}, lambda: None)


def test_is_cohere_by_base_url_alone():
    """Finding 10: an entry pointing at Cohere's URL with another key env still spends the grant."""
    e = dict(ENTRY, openai_api_key_env="OTHER_KEY", openai_base_url_env="COHERE_BASE_URL")
    assert cohere_spend.is_cohere(e)


def test_registry_cohere_key_and_url_sets_are_equal():
    import yaml
    reg = yaml.safe_load((ROOT / "players" / "registry.yaml").read_text(encoding="utf-8"))
    ents = [e for e in (reg if isinstance(reg, list) else reg.get("players", [])) if isinstance(e, dict)]
    by_key = {e["player_id"] for e in ents if e.get("openai_api_key_env") == "COHERE_API_KEY"}
    by_url = {e["player_id"] for e in ents if e.get("openai_base_url_env") == "COHERE_BASE_URL"}
    assert by_key == by_url and by_key


# Finding 7: drive the REAL adapter (mocked HTTP) through guard_play, so the coupling on the
# `attempts` / `http_status` keys is tested, not hand-fed.
class _Resp:
    def __init__(self, status, body):
        self.status_code, self._body, self.headers = status, body, {}
        self.text = json.dumps(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        import requests
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


_OK = {"id": "x", "model": "command-a-03-2025",
       "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps({"ok": True})}}],
       "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}
_ERR = {"message": "server error"}


def _real(tmp_path, monkeypatch, statuses):
    from players.adapters import openai_compatible as oc
    tpl = tmp_path / "p.txt"
    tpl.write_text("Return JSON.\n{{INPUT_TEXT}}", encoding="utf-8")
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    monkeypatch.setenv("COHERE_BASE_URL", "https://api.invalid/compatibility/v1")
    seq = list(statuses)
    posted = []

    def post(*a, **k):
        posted.append(k.get("timeout"))
        st = seq.pop(0)
        if isinstance(st, BaseException):
            raise st
        return _Resp(st, _OK if st == 200 else _ERR)
    monkeypatch.setattr(oc.requests, "post", post)
    monkeypatch.setattr(oc.time, "sleep", lambda s: None)
    a = oc.OpenAIChatCompletionsAdapter(
        player_id=ENTRY["player_id"], player_version=ENTRY["player_version"], player_type="ai-model",
        confidence_strategy="native", deterministic=False, openai_model="command-a-03-2025",
        prompt_template_path=str(tpl), openai_base_url_env="COHERE_BASE_URL",
        openai_api_key_env="COHERE_API_KEY", openai_extra_body={"max_tokens": 1000})
    return a, runner.cohere_spend_request_sent(a), posted


def _guard(a, sent):
    return cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: a.play_task(ENV, timeout_s=5), a.last_usage,
                                   a.last_response_meta, a.last_raw_response, sent)


def test_real_adapter_two_503_then_200(tmp_path, monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [503, 503, 200])
    assert _guard(a, sent) == {"ok": True}
    assert len(posted) == 3
    one = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT)
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(
        (100 * 3.0 + 10 * 12.0) / 1e6 + 2 * one, abs=1e-9)


def test_real_adapter_four_503_keeps_the_reservation(tmp_path, monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [503, 503, 503, 503])
    with pytest.raises(Exception):
        _guard(a, sent)
    assert len(posted) == 4
    one = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT)
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(4 * one, abs=1e-9)


def test_real_adapter_first_400_settles_to_zero(tmp_path, monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [400])
    with pytest.raises(Exception):
        _guard(a, sent)
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(0.0, abs=1e-12)


def test_real_adapter_failure_before_send_settles_to_zero(tmp_path, monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [])
    a.prompt_format = "str.format"  # the envelope has no prompt_fields -> raises before any request
    with pytest.raises(RuntimeError):
        _guard(a, sent)
    assert not posted
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(0.0, abs=1e-12)


class _CohereAdapterNoUsage:
    def __init__(self):
        self.calls = 0

    def play_task(self, envelope, *, timeout_s):
        self.calls += 1
        return {"answer": self.calls}

    def last_usage(self):
        return None


def test_runner_keeps_the_paid_record_that_trips_the_halt(monkeypatch, ledger_env):
    """Finding 7: through _play_one, three paid tasks with no usage each return a record; the
    fourth is stopped before its call."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a = _CohereAdapterNoUsage()
    kw = dict(scorer_mod=None, output_validator=None, timeout_s=5, arena_id="x", trials=1, seed=0,
              split="revealed")
    for i in range(cohere_spend.MAX_CONSECUTIVE_UNSETTLED):
        assert runner._play_one(dict(ENV, task_id=f"t{i}"), {}, ENTRY, a, **kw) is not None
    with pytest.raises(cohere_spend.CohereRunHalted):
        runner._play_one(dict(ENV, task_id="t9"), {}, ENTRY, a, **kw)
    assert a.calls == cohere_spend.MAX_CONSECUTIVE_UNSETTLED


def test_container_timeout_covers_every_adapter_attempt():
    """Finding 9: the host must outwait 4 attempts + backoff, or it orphans a billing container."""
    from framework import container
    from players.adapters import openai_compatible as oc
    assert container.ADAPTER_MAX_ATTEMPTS == oc._MAX_ATTEMPTS
    assert container.ADAPTER_MAX_BACKOFF_S >= oc._MAX_TOTAL_BACKOFF_S
    assert container.host_timeout_s(100) >= oc._MAX_ATTEMPTS * 100 + oc._MAX_TOTAL_BACKOFF_S


def test_container_request_sent_is_unknown_without_a_result():
    from framework import container
    cls = next(c for c in vars(container).values()
               if isinstance(c, type) and hasattr(c, "last_request_sent"))
    c = cls.__new__(cls)
    c._res = {}
    assert c.last_request_sent() is None
    c._res = {"request_body": None}
    assert c.last_request_sent() is False
    c._res = {"request_body": {"model": "m"}}
    assert c.last_request_sent() is True


def test_runner_settles_an_unsent_task_to_zero(tmp_path, monkeypatch, ledger_env):
    """The runner must hand guard_play the adapter's send state (mutation 'runner-passes-sent')."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, _sent, posted = _real(tmp_path, monkeypatch, [])
    a.prompt_format = "str.format"  # fails before any request is built
    rec = runner._play_one(ENV, {}, ENTRY, a, scorer_mod=None, output_validator=None, timeout_s=5,
                           arena_id="x", trials=1, seed=0, split="revealed")
    assert rec is not None and not posted
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(0.0, abs=1e-12)


# --- consult 2026-11-12 round 3 (Sonnet) fixes -------------------------------------------

def _trip_halt():
    for _ in range(cohere_spend.MAX_CONSECUTIVE_UNSETTLED):
        try:
            cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: (_ for _ in ()).throw(TimeoutError()),
                                    lambda: None)
        except TimeoutError:
            pass


def test_halt_persists_across_processes_until_acknowledged(monkeypatch, ledger_env):
    """Finding 3: a halt on the LAST task, or a fresh retry-failed process, must not skip it."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    _trip_halt()
    cohere_spend._unsettled_streak.clear()  # what a new process starts with
    called = []
    with pytest.raises(cohere_spend.CohereRunHalted, match="ack"):
        cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: called.append(1), lambda: None)
    assert not called
    # Round 4: grant-wide - every other Cohere player is stopped too.
    other = dict(ENTRY, player_id="cohere-other", openai_model="command-r7b-12-2024")
    with pytest.raises(cohere_spend.CohereRunHalted):
        cohere_spend.guard_play(other, ENV, ROOT, lambda: called.append(1), lambda: None)
    assert not called
    assert cohere_spend._main(["ack"]) == 0
    assert cohere_spend._main(["ack"]) == 1  # nothing left to acknowledge; nothing written
    cohere_spend.guard_play(other, ENV, ROOT, lambda: {}, lambda: {"prompt_tokens": 1, "completion_tokens": 1})
    cohere_spend.guard_play(ENTRY, ENV, ROOT, lambda: {}, lambda: {"prompt_tokens": 1, "completion_tokens": 1})


def test_halt_entries_book_no_money(monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    led = cohere_spend.Ledger.from_env()
    assert led.acknowledge_halt() is False  # no halt: refused, nothing written
    led.halt("p", "why")
    assert "why" in led.halted()
    assert led.acknowledge_halt() is True
    assert led.spent_usd() == 0.0 and led.halted() is None


def test_settle_takes_the_ledger_lock(monkeypatch, ledger_env):
    """Finding 4: settle appends under the same lock as reserve."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    led = cohere_spend.Ledger.from_env()
    rid = led.reserve(0.01)
    taken = []
    real = cohere_spend.Ledger._lock
    monkeypatch.setattr(cohere_spend.Ledger, "_lock", lambda self: taken.append(1) or real(self))
    led.settle(rid, 0.0)
    assert taken


def test_container_play_omits_request_body_when_the_getter_raises(tmp_path, monkeypatch):
    """Finding 1: a raising getter must read as unknown on the host, never as 'not sent'."""
    from framework import container_play, player_adapter

    class _A:
        def prepare(self):
            pass

        def play_task(self, envelope, *, timeout_s):
            raise RuntimeError("after send")

        def last_usage(self):
            return None

        def last_request_max_tokens(self):
            return None

        def last_request_body(self):
            raise ValueError("getter broke")

        def last_raw_response(self):
            return None

        def resolved_tool_version(self):
            return None

        def cleanup(self):
            pass
    monkeypatch.setattr(player_adapter, "build_adapter", lambda entry: _A())
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"entry": {}, "envelope": {}, "timeout_s": 5}), encoding="utf-8")
    out = tmp_path / "out.json"
    container_play.main([str(job), str(out)])
    res = json.loads(out.read_text(encoding="utf-8"))
    assert "request_body" not in res
    from framework import container
    cls = next(c for c in vars(container).values()
               if isinstance(c, type) and hasattr(c, "last_request_sent"))
    c = cls.__new__(cls)
    c._res = res
    assert c.last_request_sent() is None


# --- 2026-11-13 calibration batch: never-sent failures settle at 0 (d-e66550), egress probe (d-7c8e12) ---
# Class: "a failure that happened before any byte reached the provider is booked as if it may have
# been billed". Members: proxy unreachable, connect timeout, failure before the task container
# launched (probe, docker, missing key), plus the controls that must NOT read as unsent (an earlier
# attempt got a response; a read timeout after connecting).

def _proxy_error(cause=None):
    """A ProxyError built the way requests builds it: MaxRetryError -> urllib3 ProxyError ->
    original error. Default cause = the 2026-11-13 failure (proxy refused the CONNECT tunnel)."""
    import requests
    from urllib3.exceptions import MaxRetryError, ProxyError as U3ProxyError
    cause = cause if cause is not None else OSError("Tunnel connection failed: 500 Unable to connect")
    return requests.exceptions.ProxyError(
        MaxRetryError(None, "/v2/chat", U3ProxyError("Unable to connect to proxy", cause)))


@pytest.mark.parametrize("cause_name", ["RemoteDisconnected", "ConnectionResetError", "bare"])
def test_proxy_error_after_send_stays_unknown(tmp_path, monkeypatch, ledger_env, cause_name):
    """Control (2026-11-13, found reading urllib3): http.client closes the connection when the
    server drops it after the request was written, which resets urllib3's has_connected_to_proxy,
    so a post-send drop ALSO surfaces as ProxyError. Only the cause may prove "not sent"."""
    import http.client, requests
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    exc = {"RemoteDisconnected": _proxy_error(http.client.RemoteDisconnected("closed")),
           "ConnectionResetError": _proxy_error(ConnectionResetError(10054, "reset")),
           "bare": requests.exceptions.ProxyError("Unable to connect to proxy")}[cause_name]
    a, sent, posted = _real(tmp_path, monkeypatch, [exc])
    with pytest.raises(Exception):
        _guard(a, sent)
    assert a.last_request_sent() is None
    one = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT)
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(one * cohere_spend.RETRY_ATTEMPTS)


def test_proxy_error_from_failed_tcp_connect_settles_at_zero(tmp_path, monkeypatch, ledger_env):
    from urllib3.exceptions import NewConnectionError
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [_proxy_error(NewConnectionError(None, "refused"))])
    with pytest.raises(Exception):
        _guard(a, sent)
    assert a.last_request_sent() is False
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(0.0, abs=1e-12)


def test_plain_connection_error_stays_unknown(tmp_path, monkeypatch, ledger_env):
    import requests
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [requests.exceptions.ConnectionError("aborted")])
    with pytest.raises(Exception):
        _guard(a, sent)
    assert a.last_request_sent() is None


def test_proxy_error_on_first_attempt_settles_at_zero(tmp_path, monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [_proxy_error()])
    with pytest.raises(Exception):
        _guard(a, sent)
    assert len(posted) == 1 and a.last_request_sent() is False
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(0.0, abs=1e-12)


def test_connect_timeout_settles_at_zero(tmp_path, monkeypatch, ledger_env):
    import requests
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [requests.exceptions.ConnectTimeout("connect")])
    with pytest.raises(Exception):
        _guard(a, sent)
    assert a.last_request_sent() is False
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(0.0, abs=1e-12)


def test_proxy_error_after_a_503_is_still_sent(tmp_path, monkeypatch, ledger_env):
    """Control: attempt 1 reached Cohere (503), attempt 2 could not connect -> booked, not 0."""
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [503, _proxy_error()])
    with pytest.raises(Exception):
        _guard(a, sent)
    assert a.last_request_sent() is True
    assert cohere_spend.Ledger.from_env().spent_usd() > 0


def test_read_timeout_is_unknown_not_unsent(tmp_path, monkeypatch, ledger_env):
    """Control: a read timeout happens after the request was written; it may be billed."""
    import requests
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [requests.exceptions.ReadTimeout("read")])
    with pytest.raises(Exception):
        _guard(a, sent)
    assert a.last_request_sent() is None
    one = cohere_spend.worst_case_usd(ENTRY, ENV, ROOT)
    assert cohere_spend.Ledger.from_env().spent_usd() == pytest.approx(one * cohere_spend.RETRY_ATTEMPTS)


def test_success_reads_as_sent_and_connect_timeout_is_capped(tmp_path, monkeypatch, ledger_env):
    from players.adapters import openai_compatible as oc
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    a, sent, posted = _real(tmp_path, monkeypatch, [200])
    a.play_task(ENV, timeout_s=300)
    assert a.last_request_sent() is True
    assert posted == [(oc.CONNECT_TIMEOUT_S, 300)]


def test_container_play_reports_request_sent_false_on_proxy_error(tmp_path, monkeypatch):
    from framework import container_play, player_adapter
    from players.adapters import openai_compatible as oc
    a, _, _ = _real(tmp_path, monkeypatch, [_proxy_error()])
    monkeypatch.setattr(player_adapter, "build_adapter", lambda entry: a)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"entry": {}, "envelope": ENV, "timeout_s": 5}), encoding="utf-8")
    out = tmp_path / "out.json"
    container_play.main([str(job), str(out)])
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["request_sent"] is False and "ProxyError" in res["error"]


def _cadapter(monkeypatch, run=None, probe=None):
    from framework import container
    monkeypatch.setattr(container, "provider_host", lambda entry: "api.invalid")
    monkeypatch.setattr(container, "probe_egress", probe or (lambda host, runner: None))
    if run is not None:
        monkeypatch.setattr(container, "run_in_container", run)
    return container, container.ContainerizedAdapter({"player_id": "cohere-test"}, {"image": "x"})


def test_containerized_adapter_honours_explicit_request_sent(monkeypatch):
    def run(entry, envelope, timeout_s, runner, host, state=None):
        state["launched"] = True
        return {"output": None, "error": "RuntimeError: ProxyError", "request_sent": False,
                "request_body": {"model": "m"}}
    container, ad = _cadapter(monkeypatch, run)
    with pytest.raises(RuntimeError):
        ad.play_task(ENV, timeout_s=5)
    assert ad.last_request_sent() is False


def test_failure_before_container_launch_reads_as_unsent(monkeypatch):
    def run(entry, envelope, timeout_s, runner, host, state=None):
        from framework.container import RunnerUnavailable
        raise RunnerUnavailable("COHERE_API_KEY is not set")
    container, ad = _cadapter(monkeypatch, run)
    with pytest.raises(container.RunnerUnavailable):
        ad.play_task(ENV, timeout_s=5)
    assert ad.last_request_sent() is False


def test_failure_after_container_launch_stays_unknown(monkeypatch):
    def run(entry, envelope, timeout_s, runner, host, state=None):
        state["launched"] = True
        raise RuntimeError("RunnerContainerTimeout: killed")
    container, ad = _cadapter(monkeypatch, run)
    with pytest.raises(RuntimeError):
        ad.play_task(ENV, timeout_s=5)
    assert ad.last_request_sent() is None


def test_probe_reruns_after_a_failed_task_and_stops_unsent(monkeypatch):
    probes = []

    def probe(host, runner):
        probes.append(host)
        if len(probes) == 2:
            from framework.container import RunnerUnavailable
            raise RunnerUnavailable("egress probe failed")
    results = iter([{"output": {"a": 1}, "request_sent": True},
                    {"output": None, "error": "RuntimeError: ProxyError", "request_sent": False}])

    def run(entry, envelope, timeout_s, runner, host, state=None):
        state["launched"] = True
        return next(results)
    container, ad = _cadapter(monkeypatch, run, probe)
    ad.prepare = lambda: None  # ensure_proxy needs Docker; the probe is what is under test
    ad.play_task(ENV, timeout_s=5)          # probe 1 (first task)
    with pytest.raises(RuntimeError):
        ad.play_task(ENV, timeout_s=5)      # no probe: the previous task was fine
    with pytest.raises(container.RunnerUnavailable):
        ad.play_task(ENV, timeout_s=5)      # probe 2 after the ProxyError ... fails
    assert len(probes) == 2
    assert ad.last_request_sent() is False


def test_probe_egress_needs_an_http_status(monkeypatch):
    from framework import container

    class CP:
        def __init__(self, rc, out):
            self.returncode, self.stdout, self.stderr = rc, out, ""
    monkeypatch.setattr(container, "ensure_proxy", lambda host: "sa-egress-x")
    for rc, out, ok in [(0, "HTTP 404", True), (3, "ProxyError Unable to connect", False),
                        (0, "", False), (125, "", False)]:
        monkeypatch.setattr(container, "_docker", lambda *a, **k: CP(rc, out))
        if ok:
            container.probe_egress("api.invalid", {"image": "x"})
        else:
            with pytest.raises(container.RunnerUnavailable):
                container.probe_egress("api.invalid", {"image": "x"})


def test_runner_unavailable_stops_the_run_not_an_errored_record():
    from framework import container

    class _Down:
        def play_task(self, envelope, *, timeout_s):
            raise container.RunnerUnavailable("docker is down")

        def __getattr__(self, name):
            return lambda *a, **k: None

    class _Val:
        def iter_errors(self, output):
            return []
    entry = {"player_id": "p", "player_type": "tool", "adapter_class": "X"}
    with pytest.raises(container.RunnerUnavailable):
        runner._play_one(ENV, {}, entry, _Down(), None, _Val(), 5, "a", trials=1, seed=0, split="revealed")


def test_run_in_container_marks_launch_before_docker_run(monkeypatch):
    from framework import container
    seen = []

    class CP:
        returncode, stdout, stderr = 1, "", "boom"

    def docker(*args, **k):
        seen.append(args[0])
        return CP()
    monkeypatch.setattr(container, "ensure_proxy", lambda host: "sa-egress-x")
    monkeypatch.setattr(container, "_docker", docker)
    state = {}
    res = container.run_in_container({"player_id": "p"}, ENV, 5, {"image": "x"}, "api.invalid", state)
    assert seen == ["run"] and state.get("launched") is True and "RunnerContainerFailed" in res["error"]


def test_prepare_probes_the_route(monkeypatch):
    from framework import container
    probes = []
    monkeypatch.setattr(container, "provider_host", lambda entry: "api.invalid")
    monkeypatch.setattr(container, "ensure_proxy", lambda host: "sa-egress-x")
    monkeypatch.setattr(container, "probe_egress", lambda host, runner: probes.append(host))
    container.ContainerizedAdapter({"player_id": "p"}, {"image": "x"}).prepare()
    assert probes == ["api.invalid"]


# --- round 6 (Sonnet, 2026-11-13): other members of the class ---------------------------------
# F1 a subclass that overrides play_task must read unknown, never "not sent";
# F2 consecutive free "never reached Cohere" tasks trip the halt (host-exempt players have no probe);
# F3 one player's failure re-probes the relay for every player on that host, and an unknown-outcome
#    error re-probes too; F4 an ambiguous attempt is never un-sent by a later tunnel refusal.

@pytest.fixture(autouse=True)
def _clear_route_suspect():
    from framework import container
    container._ROUTE_SUSPECT.clear()
    yield
    container._ROUTE_SUSPECT.clear()


def test_subclass_with_own_play_task_reads_unknown(tmp_path, monkeypatch):
    a, _, _ = _real(tmp_path, monkeypatch, [])

    def own_play(envelope, *, timeout_s):  # what PowerReviewFreeAdapter does: never calls the base
        raise RuntimeError("Provider transport failed: TRANSPORT_FAILED")
    a.play_task = own_play
    with pytest.raises(RuntimeError):
        a.play_task(ENV, timeout_s=5)
    assert a.last_request_sent() is None


def test_power_review_free_adapter_never_reads_unsent():
    from players.adapters.power_review_free import PowerReviewFreeAdapter
    from players.adapters.openai_compatible import OpenAIChatCompletionsAdapter
    assert "__init__" not in PowerReviewFreeAdapter.__dict__  # inherits the base __init__ ...
    assert "play_task" in PowerReviewFreeAdapter.__dict__     # ... but not the base play_task
    a = PowerReviewFreeAdapter.__new__(PowerReviewFreeAdapter)
    a._sent_tracked = False  # what the inherited __init__ sets; its play_task never changes it
    a._last_request_body = None
    assert a.last_request_sent() is None
    assert "_sent_tracked" not in __import__("inspect").getsource(PowerReviewFreeAdapter)


def test_ambiguous_attempt_is_not_unsent_by_a_later_refusal(tmp_path, monkeypatch):
    import requests
    a, _, _ = _real(tmp_path, monkeypatch, [requests.exceptions.ReadTimeout("read")])
    with pytest.raises(Exception):
        a.play_task(ENV, timeout_s=5)
    assert a._ambiguous_attempt is True
    a._presend_failure = True  # what a later tunnel refusal on a retry would set
    assert a.last_request_sent() is None


def test_consecutive_unsent_tasks_halt(tmp_path, monkeypatch, ledger_env):
    monkeypatch.setenv(cohere_spend.BUDGET_ENV, "10")
    for _ in range(cohere_spend.MAX_CONSECUTIVE_UNSETTLED):
        a, sent, _ = _real(tmp_path, monkeypatch, [_proxy_error()])
        with pytest.raises(Exception):
            _guard(a, sent)
    led = cohere_spend.Ledger.from_env()
    assert led.spent_usd() == pytest.approx(0.0, abs=1e-12)
    assert led.halted(ENTRY["player_id"])
    a, sent, _ = _real(tmp_path, monkeypatch, [200])
    with pytest.raises(cohere_spend.CohereRunHalted):
        _guard(a, sent)


def test_one_players_failure_reprobes_the_shared_relay(monkeypatch):
    probes = []
    container, a = _cadapter(monkeypatch, None, lambda host, runner: probes.append(host))
    b = container.ContainerizedAdapter({"player_id": "cohere-test-b"}, {"image": "x"})
    for ad in (a, b):
        ad._probe_due = False  # both prepared
    results = {"a": {"output": None, "error": "RuntimeError: ProxyError", "request_sent": False},
               "b": {"output": {"x": 1}, "request_sent": True}}

    def run(entry, envelope, timeout_s, runner, host, state=None):
        state["launched"] = True
        return results["a" if entry["player_id"] == "cohere-test" else "b"]
    monkeypatch.setattr(container, "run_in_container", run)
    with pytest.raises(RuntimeError):
        a.play_task(ENV, timeout_s=5)
    assert probes == []
    b.play_task(ENV, timeout_s=5)          # B must re-check the relay A found broken
    assert probes == ["api.invalid"]
    b.play_task(ENV, timeout_s=5)          # route confirmed and B succeeded: no further probe
    assert probes == ["api.invalid"]


def test_unknown_outcome_error_reprobes(monkeypatch):
    probes = []
    res = iter([{"output": None, "error": "RuntimeError: ReadTimeout"},
                {"output": {"x": 1}}])

    def run(entry, envelope, timeout_s, runner, host, state=None):
        state["launched"] = True
        return next(res)
    container, ad = _cadapter(monkeypatch, run, lambda host, runner: probes.append(host))
    ad._probe_due = False
    with pytest.raises(RuntimeError):
        ad.play_task(ENV, timeout_s=5)
    ad.play_task(ENV, timeout_s=5)
    assert probes == ["api.invalid"]


def test_success_without_request_sent_key_does_not_reprobe(monkeypatch):
    probes = []

    def run(entry, envelope, timeout_s, runner, host, state=None):
        state["launched"] = True
        return {"output": {"x": 1}}  # an adapter that does not report request_sent
    container, ad = _cadapter(monkeypatch, run, lambda host, runner: probes.append(host))
    ad._probe_due = False
    for _ in range(3):
        ad.play_task(ENV, timeout_s=5)
    assert probes == []


def test_container_crash_reprobes(monkeypatch):
    """The exception path (host timeout / container crash after launch) re-arms the probe too."""
    probes = []
    calls = iter([RuntimeError("RunnerContainerTimeout: killed"), {"output": {"x": 1}}])

    def run(entry, envelope, timeout_s, runner, host, state=None):
        state["launched"] = True
        r = next(calls)
        if isinstance(r, BaseException):
            raise r
        return r
    container, ad = _cadapter(monkeypatch, run, lambda host, runner: probes.append(host))
    ad._probe_due = False
    with pytest.raises(RuntimeError):
        ad.play_task(ENV, timeout_s=5)
    ad.play_task(ENV, timeout_s=5)
    assert probes == ["api.invalid"]
