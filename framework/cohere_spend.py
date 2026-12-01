"""Local hard cap on Cohere grant spend (owner, 2026-11-12: "make sure we can't/don't spend
more than what we got").

The Cohere Catalyst grant is a fixed US$1,000 credit (accepted 2026-09-01, expires ~2027-09-01).
Cohere's own dashboard is the authority on what is left; this module is the local brake that
stops a run on THIS machine before a request that could take spend past the cap is sent.

WHERE IT SITS. On the host, in ``framework.runner._play_one``, around every task played by a
player whose key env is ``COHERE_API_KEY`` - whether that player runs in the runner container
or host-exempt. The container never sees the ledger; the host decides whether the task is
played at all. ``framework.contributions`` refuses Cohere players outright (it plays adapters
directly, outside ``_play_one``).

HOW (same reserve/settle discipline as players/adapters/_anthropic_budget.py):
- One request's worst case: input tokens <= UTF-8 bytes of (prompt template + task input) + 512
  (a BPE token is at least one byte; 512 covers the chat wrapper; x3 for pdftotext players, whose
  extracted text is not bounded by the PDF's size), output tokens = the ``max_tokens`` the entry
  sends, priced at the CEILING prices in ``framework/contract/cohere_guard_prices.json``.
- The adapter retries HTTP 429/5xx up to ``RETRY_ATTEMPTS`` times inside one task and reports only
  the final attempt's usage. Whether Cohere bills a failed 5xx attempt is NOT known, so each task
  RESERVES ``RETRY_ATTEMPTS`` worst cases and SETTLES at reported usage plus one worst case per
  earlier attempt (consult 2026-11-12, Sonnet item 1).
- A final HTTP 4xx other than 408/429 means the request was rejected before generation: settled
  at the earlier attempts' worst cases only (0 for a first-attempt rejection). Timeouts,
  connection errors, 5xx and exhausted 429s keep the full reservation (fate unknown).
- ``MAX_CONSECUTIVE_UNSETTLED`` tasks in a row without reported usage stop the run
  (``CohereRunHalted``): a monthly call cap or an outage must neither quietly book worst cases
  until the cap trips nor burn the grant on calls that produce nothing (Sonnet item 2). The halt
  is raised at the start of the NEXT task, so the paid task that tripped it keeps its record.
- A task that failed before any request was sent settles at 0; a settle above its reservation
  is booked at the real figure and halts the run (a price row or input bound is wrong).
- Output is booked as max(completion_tokens, total_tokens - prompt_tokens), so reasoning tokens
  cannot be under-booked even if a provider stops folding them into completion_tokens. (Measured
  2026-11-12: Cohere reports reasoning INSIDE completion_tokens, e.g. A+ completion 49 of which
  reasoning 48, total 56 = 7 + 49.)
- One ledger, one grant: the period label is fixed (``GRANT_PERIOD``), so a typo cannot start a
  fresh $0 total; read-check-append runs under an exclusive file lock.
Reconcile the ledger against the dashboard after every phase.

Configuration (live environment only, no default that spends):
  SCIENCEARENA_COHERE_BUDGET_USD   required; the most the grant ledger may book
  SCIENCEARENA_COHERE_LEDGER       optional; default ~/.sciencearena/cohere_spend.jsonl
                                   (outside every repo/worktree, so all share one ledger)
A model with no ceiling price is refused.
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

KEY_ENV = "COHERE_API_KEY"
BASE_URL_ENV = "COHERE_BASE_URL"
BUDGET_ENV = "SCIENCEARENA_COHERE_BUDGET_USD"
LEDGER_ENV = "SCIENCEARENA_COHERE_LEDGER"
#: Fixed: one ledger total for the whole grant. Deliberately not configurable.
GRANT_PERIOD = "catalyst-2026-11"
#: Must equal players/adapters/openai_compatible._MAX_ATTEMPTS (pinned by a test).
RETRY_ATTEMPTS = 4
MAX_CONSECUTIVE_UNSETTLED = 3
CHAT_OVERHEAD_TOKENS = 512
PDFTOTEXT_FACTOR = 3
#: The adapter's ceiling when an entry sets none (players/adapters/openai_compatible.py).
DEFAULT_MAX_TOKENS_FALLBACK = 32768

_PRICES_PATH = Path(__file__).resolve().parent / "contract" / "cohere_guard_prices.json"


class CohereBudgetExceeded(RuntimeError):
    """Raised BEFORE a Cohere request is sent when its worst case would breach the cap."""


class CohereRunHalted(CohereBudgetExceeded):
    """Too many consecutive Cohere tasks ended with no reported usage; stop and diagnose."""


def is_cohere(entry: dict) -> bool:
    """Key env OR base-URL env names Cohere: an entry that borrows only one of the two still
    spends the grant (consult 2026-11-12 round 2, Sonnet finding 10)."""
    return ((entry.get("openai_api_key_env") or "") == KEY_ENV
            or (entry.get("openai_base_url_env") or "") == BASE_URL_ENV)


def ceiling_prices(model: str, path: Path = _PRICES_PATH) -> tuple[float, float]:
    rows = json.loads(path.read_text(encoding="utf-8"))["usd_per_1m"]
    row = rows.get(model)
    if not row:
        raise CohereBudgetExceeded(
            f"no ceiling price for Cohere model {model!r} in {path.name}; refusing to send a "
            "request whose worst-case cost cannot be bounded")
    return float(row["input"]), float(row["output"])


def entry_max_tokens(entry: dict) -> int:
    body = entry.get("openai_extra_body") or {}
    mt = body.get("max_tokens")
    if isinstance(mt, int) and not isinstance(mt, bool) and mt > 0:
        return mt
    return DEFAULT_MAX_TOKENS_FALLBACK


def input_token_bound(entry: dict, envelope: dict, repo_root: Path) -> int:
    tpl = entry.get("prompt_template_path")
    tpl_bytes = 0
    if tpl:
        p = Path(tpl)
        p = p if p.is_absolute() else repo_root / p
        if p.exists():
            tpl_bytes = p.stat().st_size
    payload = envelope.get("input")
    if isinstance(payload, dict) and "text" in payload and isinstance(payload["text"], str):
        in_bytes = len(payload["text"].encode("utf-8"))
    else:
        in_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    if entry.get("document_to_text"):
        in_bytes *= PDFTOTEXT_FACTOR
    return tpl_bytes + in_bytes + CHAT_OVERHEAD_TOKENS


def worst_case_usd(entry: dict, envelope: dict, repo_root: Path) -> float:
    """Worst case of ONE request."""
    pin, pout = ceiling_prices(entry["openai_model"])
    return (input_token_bound(entry, envelope, repo_root) * pin
            + entry_max_tokens(entry) * pout) / 1_000_000.0


def usage_usd(model: str, usage: dict) -> float | None:
    def n(k):
        v = usage.get(k)
        return v if isinstance(v, int) and not isinstance(v, bool) else None
    p, c = n("prompt_tokens"), n("completion_tokens")
    # A real request has a non-empty prompt: prompt_tokens <= 0 (or negative output) is a
    # broken usage block, booked as UNKNOWN rather than as a $0 settle (round 2, finding 6).
    if p is None or c is None or p <= 0 or c < 0:
        return None
    t = n("total_tokens")
    if t is not None and t - p > c:
        c = t - p
    pin, pout = ceiling_prices(model)
    return (p * pin + c * pout) / 1_000_000.0


@dataclass
class Ledger:
    path: Path
    period: str
    budget_usd: float

    @classmethod
    def from_env(cls) -> "Ledger":
        raw = os.environ.get(BUDGET_ENV, "").strip()
        if not raw:
            raise CohereBudgetExceeded(
                f"{BUDGET_ENV} must be set before any Cohere call. "
                "There is deliberately no default: an unset budget stops the run.")
        try:
            budget = float(raw)
        except ValueError as exc:
            raise CohereBudgetExceeded(f"{BUDGET_ENV}={raw!r} is not a number") from exc
        if budget <= 0:
            raise CohereBudgetExceeded(f"{BUDGET_ENV} must be positive, got {budget}")
        default = Path.home() / ".sciencearena" / "cohere_spend.jsonl"
        return cls(Path(os.environ.get(LEDGER_ENV, "").strip() or default), GRANT_PERIOD, budget)

    def _entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except ValueError:
                raise CohereBudgetExceeded(
                    f"unreadable line in {self.path}; fix it by hand before spending more")
            if e.get("period") == self.period:
                out.append(e)
        return out

    def spent_usd(self) -> float:
        state: dict[str, dict] = {}
        for e in self._entries():
            state[e["id"]] = e
        return sum(float(e["usd"]) for e in state.values() if e["kind"] in ("reserve", "settle"))

    def remaining_usd(self) -> float:
        return self.budget_usd - self.spent_usd()

    def _append(self, kind: str, rid: str, usd: float, detail: str = "") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "period": self.period, "kind": kind, "id": rid,
                           "usd": round(float(usd), 6), "detail": detail})
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _lock(self):
        """Exclusive lock on a sidecar file, so two runs cannot both pass the check."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path.with_suffix(".lock"), "a+b")
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    return fh
                except OSError:
                    time.sleep(0.2)
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        return fh

    @staticmethod
    def _unlock(fh) -> None:
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            fh.close()

    def reserve(self, usd: float, detail: str = "") -> str:
        fh = self._lock()
        try:
            remaining = self.remaining_usd()
            if usd > remaining:
                raise CohereBudgetExceeded(
                    f"refusing to send: worst case ${usd:.4f} exceeds the ${remaining:.4f} left "
                    f"of the ${self.budget_usd:.2f} Cohere cap ({self.path})")
            rid = uuid.uuid4().hex
            self._append("reserve", rid, usd, detail)
            return rid
        finally:
            self._unlock(fh)

    def settle(self, rid: str, usd: float, detail: str = "") -> None:
        # Under the same lock as reserve, so a concurrent reserve never reads a torn line
        # (consult 2026-11-12 round 3, Sonnet finding 4).
        fh = self._lock()
        try:
            self._append("settle", rid, usd, detail)
        finally:
            self._unlock(fh)

    # --- persisted halts (round 3, finding 3): a halt survives the process that decided it, so
    # neither a halt on the LAST task of a run nor a fresh `retry-failed` process can skip it.
    # GRANT-WIDE (round 4): the causes it guards against - a monthly call cap, an outage, a wrong
    # price row - are provider- or model-wide, so one halt stops EVERY Cohere player.
    HALT_ID = "halt:grant"

    def halt(self, pid: str, reason: str) -> None:
        fh = self._lock()
        try:
            self._append("halt", self.HALT_ID, 0.0, f"[{pid}] {reason}")
        finally:
            self._unlock(fh)

    def acknowledge_halt(self) -> bool:
        """Clear the active halt. False (and nothing written) when there is none to clear."""
        fh = self._lock()
        try:
            if self.halted() is None:
                return False
            self._append("ack", self.HALT_ID, 0.0, "acknowledged by the operator")
            return True
        finally:
            self._unlock(fh)

    def halted(self, pid: str | None = None) -> str | None:
        """The active grant-wide halt's reason, or None. ``pid`` is accepted for call-site
        clarity and ignored: a halt applies to every Cohere player."""
        last = None
        for e in self._entries():
            if e.get("id") == self.HALT_ID:
                last = e
        return last.get("detail") if last and last.get("kind") == "halt" else None


_unsettled_streak: dict[str, int] = {}


def _attempts_and_status(meta, raw) -> tuple[int, int | None]:
    attempts, status = 1, None
    for src in (meta, raw):
        if isinstance(src, dict):
            a = src.get("attempts")
            if isinstance(a, int) and not isinstance(a, bool) and a >= 1:
                attempts = max(attempts, a)
            st = src.get("http_status")
            if isinstance(st, int) and not isinstance(st, bool):
                status = st
    return attempts, status


def _record_halt(ledger: "Ledger", pid: str, reason: str) -> None:
    """Persist the halt; it is raised at the start of the player's next task in ANY process, so
    the paid task that tripped it still gets its record written (round 2 F3, round 3 F3)."""
    ledger.halt(pid, reason)
    print(f"[cohere_spend] HALT recorded for {pid}: {reason}", file=sys.stderr, flush=True)


def guard_play(entry: dict, envelope: dict, repo_root: Path, play, last_usage,
               last_response_meta=None, last_raw_response=None, request_sent=None):
    """Run ``play()`` for a Cohere entry under the cap (rules in the module docstring).

    Raises CohereBudgetExceeded before ``play`` when the cap would be breached, and
    CohereRunHalted at the start of the task AFTER one that tripped a halt condition
    (``MAX_CONSECUTIVE_UNSETTLED`` tasks in a row with no usage, or a settle above its
    reservation). ``request_sent`` returns True / False / None (unknown); only an explicit
    False on a raised task settles at 0 - nothing went on the wire (round 2, finding 5)."""
    pid = entry["player_id"]
    ledger = Ledger.from_env()
    halted = ledger.halted(pid)
    if halted:
        raise CohereRunHalted(
            f"{halted} [persisted in {ledger.path}; after diagnosing, clear it with: "
            f"python -m framework.cohere_spend ack]")
    one = worst_case_usd(entry, envelope, repo_root)
    reserved = one * RETRY_ATTEMPTS
    rid = ledger.reserve(reserved,
                         detail=f"{pid} {envelope.get('task_id')} worst1={one:.6f} x{RETRY_ATTEMPTS}")
    raised = False
    exc_raised: BaseException | None = None
    try:
        return play()
    except BaseException as exc:
        raised = True
        exc_raised = exc
        raise
    finally:
        def read(fn):
            try:
                return fn() if fn else None
            except Exception:
                return None
        usage = read(last_usage)
        attempts, status = _attempts_and_status(read(last_response_meta), read(last_raw_response))
        earlier = (attempts - 1) * one
        cost = usage_usd(entry["openai_model"], usage) if isinstance(usage, dict) else None
        if cost is not None:
            settled = cost + earlier
            ledger.settle(rid, settled, detail=f"attempts={attempts} " + json.dumps(usage)[:200])
            _unsettled_streak[pid] = 0
            if settled > reserved + 1e-9:
                _record_halt(ledger, pid, (
                    f"{pid}: task {envelope.get('task_id')} settled at ${settled:.6f}, above its "
                    f"${reserved:.6f} reservation - a ceiling price row or the input bound is wrong. "
                    "The ledger holds the real figure; fix the bound before resuming."))
        elif raised and read(request_sent) is False:
            ledger.settle(rid, 0.0, detail="nothing sent: the task failed before any request")
            # Free. A task's own input failing before any request (unreadable PDF, template
            # KeyError) must not halt the run (round 2, F5). A CONNECTION failure must: a run
            # of them means the route is down, and host-exempt players have no egress probe to
            # stop them (round 6, F2). Containerised players' errors arrive as RuntimeError text
            # and are stopped by the relay probe instead.
            if _is_connection_failure(exc_raised):
                _bump_streak(ledger, pid, "could not reach Cohere (route down?)")
        else:
            if status is not None and 400 <= status < 500 and status not in (408, 429):
                ledger.settle(rid, earlier, detail=f"rejected HTTP {status} attempts={attempts}")
            _bump_streak(ledger, pid, f"no reported usage (last HTTP status {status})")


def _is_connection_failure(exc: BaseException | None) -> bool:
    try:
        import requests
    except ImportError:  # pragma: no cover - requests is a runtime dependency
        return False
    return isinstance(exc, requests.exceptions.ConnectionError)


def _bump_streak(ledger: "Ledger", pid: str, why: str) -> None:
    _unsettled_streak[pid] = _unsettled_streak.get(pid, 0) + 1
    if _unsettled_streak[pid] >= MAX_CONSECUTIVE_UNSETTLED:
        _unsettled_streak[pid] = 0
        _record_halt(ledger, pid, (
            f"{pid}: {MAX_CONSECUTIVE_UNSETTLED} consecutive Cohere tasks ended with {why}; "
            "stopping the run. Diagnose (monthly call cap? outage? relay?) before resuming "
            "with retry-failed."))


def _main(argv: list[str]) -> int:
    """Operator commands that need no budget: `status` and `ack`."""
    default = Path.home() / ".sciencearena" / "cohere_spend.jsonl"
    led = Ledger(Path(os.environ.get(LEDGER_ENV, "").strip() or default), GRANT_PERIOD, float("inf"))
    if argv == ["status"]:
        print(f"ledger {led.path}  period {led.period}  booked ${led.spent_usd():.6f}")
        reason = led.halted()
        print(f"HALTED (all Cohere players): {reason}" if reason else "no active halt")
        return 0
    if argv == ["ack"]:
        if led.acknowledge_halt():
            print("halt acknowledged; Cohere players may run again")
            return 0
        print("no active halt to acknowledge; nothing written", file=sys.stderr)
        return 1
    print("usage: python -m framework.cohere_spend status | ack", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
