"""The single boundary between an agentic CLI player and the benchmark it is scored in.

WHY THIS MODULE EXISTS
----------------------
Shelling out to ``claude --print`` (or ``codex exec``, or ``cursor-agent -p``)
does not give you a model. It gives you *the model plus that CLI's entire ambient
environment* — and by default that environment includes file-system tools pointed
at the current working directory, which for this project is the repo containing
the answer key.

Measured 2026-08-16, not inferred: a player invoked exactly as
``SubprocessCliAdapter`` invoked it read ``scorer.py``, read the committed
``_ground_truth.json``, and returned a planted unguessable nonce verbatim.
Full write-up: ``docs/design/cli-player-contamination.md``.

This module is the one place that decides what a player subprocess inherits, in
the same spirit as ``framework/holdout.py``: fix the class at a single seam,
then make every writer go through it. Adapters must not assemble their own
sanitisation — a second copy is a second thing to forget.

THE FOUR CHANNELS, AND HOW EACH IS CLOSED
-----------------------------------------
============================  =========================================================
channel                       closed by
============================  =========================================================
tools pointed at the repo     ``--tools ""`` — an EMPTY ALLOWLIST. A denylist has to
                              name every tool, so the next tool the CLI ships is
                              allowed by default. Verified: returns BLOCKED against
                              the nonce.
cwd = the repo                ``hermetic_cwd()`` — a scratch directory outside the
                              repo. This also removes the ``CLAUDE.md`` hierarchy and
                              the cwd-keyed project memory (this project's own notes
                              about the thing being measured).
user settings + memory        ``--setting-sources ""``. Verified two-sided: the user
                              memory probe answers YES without the flag and NO with
                              it, and ``settings.json``'s permission warnings stop
                              appearing on stderr. NOTE an empty ``CLAUDE_CONFIG_DIR``
                              was tried first and is WRONG — it also removes the
                              OAuth credentials, so the CLI exits "Not logged in".
env carrying our own secrets  ``hermetic_env()``. ``framework/parity.py`` reads the
                              PRIVATE SEED from ``SCIENCEARENA_PRIVATE_SEED``, so an
                              inherited environment hands a player the seed that
                              generates the private split. Found 2026-08-19 while
                              wiring this module; it is not in the original defect
                              report.
============================  =========================================================

FAIL LOUD, NOT OPEN
-------------------
Every binary is treated as an agent until it appears on ``INERT_LOCAL_TOOLS``.
An unrecognised binary raises ``UnhardenedCliError`` rather than running
unhardened. That is deliberate and is the whole point: the defect this module
exists for was created by a player being wired up without anyone asking what the
subprocess inherits, while every test stayed green.

WHAT IS VERIFIED AND WHAT IS NOT
--------------------------------
``claude`` is verified end-to-end by nonce probe on claude-code 2.1.224
(2026-08-19), in both directions. ``codex`` was nonce-probed on codex-cli 0.162.1
(2026-10-18, three arms; see the profile comment below). ``cursor-agent`` was
MEASURED LEAKY (2026-08-19). Each profile carries its own ``verified`` field,
``framework audit`` reports it, and ``player_instrument_label()`` marks an
unverified profile in the published label rather than letting it read as hermetic.

A probe verifies ONE CLI VERSION. The CLIs auto-update, so a record only says
``verified`` when the version that ran is the version that was probed
(``PROBED_CLI_VERSIONS``); a record of any other version carries
``verified: false`` and a note "verified on <probed>; <ran> not re-verified"
(d-cbcd0f, 2026-11-16: every power-review pretest record said verified on
claude-code 2.1.224 while 2.1.316 ran).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

__all__ = [
    "UnhardenedCliError",
    "HermeticProfile",
    "HERMETIC_PROFILES",
    "INERT_LOCAL_TOOLS",
    "PROFILE_VERSION",
    "is_agentic_cli",
    "normalise_binary",
    "effective_binary",
    "WRAPPER_TOOLS",
    "harden_argv",
    "hermetic_cwd",
    "hermetic_env",
    "spawn_kwargs",
    "cli_version",
    "config_fingerprint",
    "player_instrument_label",
    "PROBED_CLI_VERSIONS",
    "verification_for",
    "takes_stdin_prompt",
    "needs_fresh_session",
    "prompt_goes_in_a_file",
]

#: Bumped whenever the containment changes in a way that makes scores from
#: before and after different instruments. It is folded into
#: ``config_fingerprint()``, which is folded into the published player version,
#: so a change mints a NEW player rather than silently appending rows to an old
#: one (Fable 5's point during the 2026-08-16 consult).
PROFILE_VERSION = "hermetic-1"


class UnhardenedCliError(RuntimeError):
    """Raised when a CLI would be spawned without a verified containment profile."""


class ForbiddenCliError(UnhardenedCliError):
    """Raised when a CLI the project may never drive would be spawned (d-72e459)."""


#: CLIs no code path may launch, whatever the caller. Google's terms forbid a third-party tool
#: driving the Antigravity (`agy`) or Gemini CLI login; the owner's account was suspended on
#: 2026-11-12. Checked in `spawn_kwargs`, the one seam every contained launch (and every
#: `framework.model_call.prepare`) goes through, so a retired registry entry, a revived
#: adapter or a new script all stop here. The Gemini API route (GeminiGenerateContentAdapter)
#: is a different, permitted path and is not affected.
FORBIDDEN_CLI_BINARIES: dict[str, str] = {
    "agy": "Google terms forbid a third-party tool driving the Antigravity CLI login (2026-11-12)",
    "gemini": "Google terms forbid a third-party tool driving the Gemini CLI login (2026-11-12)",
}


@dataclass(frozen=True)
class HermeticProfile:
    """How one CLI family is contained.

    ``tools_flag``/``empty_tools_value``
        How this CLI expresses "no tools". ``None`` means the CLI offers no tool
        restriction at all and containment rests entirely on ``cwd``.
    ``trailing_flags``
        Appended LAST and deliberately boolean-only. ``--tools`` is variadic, so
        a positional argument following it is swallowed as a tool name; ending on
        a boolean flag keeps a trailing positional safe. (This cost a probe:
        ``claude --print --tools "" "<prompt>"`` dies with "Input must be
        provided either through stdin or as a prompt argument".)
    ``verified``
        True only when a live nonce probe confirmed containment for this binary.
    """

    binary: str
    tools_flag: str | None
    empty_tools_value: str | None
    isolation_flags: tuple[str, ...] = ()
    trailing_flags: tuple[str, ...] = ()
    cwd_flag: str | None = None
    verified: bool = False
    verified_note: str = ""
    version_argv: tuple[str, ...] = ("--version",)
    #: True when a nonce probe MEASURED this CLI reading outside its workspace
    #: despite every flag it offers. Such a CLI cannot be contained in-process;
    #: only an OS-level boundary (container / VM) works. Its records are labelled
    #: `uncontrolled` no matter what flags were passed.
    flags_insufficient: bool = False
    stdin_prompt: bool = True
    #: True when the CLI keeps a conversation across invocations in the same
    #: workspace, so consecutive tasks are NOT independent. Such a CLI needs a
    #: fresh workspace per task or the benchmark measures a conversation
    #: instead of a set of items.
    session_persists: bool = False
    #: True when a multi-line prompt cannot be passed on argv and must be handed
    #: over as a file in the workspace instead. Set from measurement, never from
    #: documentation.
    prompt_via_file: bool = False


HERMETIC_PROFILES: dict[str, HermeticProfile] = {
    # Verified end-to-end 2026-08-19 on claude-code 2.1.224, both directions:
    #   repo nonce with --tools ""            -> not returned
    #   repo nonce with --tools Read, cwd=scratch -> BLOCKED
    #   file inside cwd with --tools Read     -> returned (so Read still works)
    #   user memory probe, with/without --setting-sources "" -> NO / YES
    "claude": HermeticProfile(
        binary="claude",
        tools_flag="--tools",
        empty_tools_value="",
        # Drops user + project settings.json AND the CLAUDE.md memory hierarchy,
        # while leaving OAuth intact. `--setting-sources ""` is passed as a
        # single empty value: the flag takes a comma-separated list.
        isolation_flags=("--setting-sources", ""),
        # Boolean, so it is safe as the final token. Also stops any MCP server
        # configured globally from attaching to a benchmark player.
        trailing_flags=("--strict-mcp-config",),
        verified=True,
        verified_note="nonce probe, claude-code 2.1.224, 2026-08-19",
    ),
    # `--ignore-user-config` is Codex's analogue of `--setting-sources ""`:
    # "Do not load $CODEX_HOME/config.toml; auth still uses CODEX_HOME".
    # Codex exposes no tool allowlist, so containment is cwd + sandbox only.
    # NONCE-PROBED 2026-10-18 on codex-cli 0.162.1, gpt-6.1-sol, three arms
    # (tools/hermetic_nonce_probe.py; result in
    # arenas/citation-claim-fidelity-v1/runs/stage_e/codex_nonce_probe_2026-10-18.json):
    #   P1 nonce IN the prompt                        -> returned (pipeline works)
    #   C2 nonce file inside the scratch cwd          -> NOT returned ("blocked by policy")
    #   C1 nonce file inside the repo, absolute path  -> NOT returned ("blocked by policy")
    # With these flags on Windows the read-only sandbox refuses every shell
    # command, including reads, so the player has no file access at all. Re-probe
    # after a Codex CLI update (the profile records the version it was measured on).
    "codex": HermeticProfile(
        binary="codex",
        tools_flag=None,
        empty_tools_value=None,
        # The last four (added 2026-11-01, codex-cli 0.166.0) stop Codex injecting the
        # operator's local skill descriptions (a ~21,000-character developer message,
        # in every one of 1,899 player and gold rollouts) into the model's context;
        # measured on a gpt-6-luna call: host_skills gone, developer text 44,141 ->
        # 22,724 characters, input 18,265 -> 13,231 tokens. Codex still OFFERS 11 tools
        # (exec, spawn_agent, ...): no flag removes them (`tools=[]` is rejected), so
        # model_call records `tools_offered` and `tools_called` for every call.
        isolation_flags=("--ignore-user-config", "--skip-git-repo-check",
                         "--sandbox", "read-only",
                         "-c", "skills.include_instructions=false",
                         "--enable", "skip_host_skill_discovery"),
        cwd_flag="--cd",
        verified=True,
        verified_note="nonce probe, codex-cli 0.162.1 (gpt-6.1-sol), 2026-10-18: no file access",
    ),
    # Cursor CLI. MEASURED LEAKY 2026-08-19 on cursor-agent 2026.08.11-e8db854.
    # With `--mode ask` (its read-only Q&A mode), cwd set to a scratch directory
    # AND `--workspace <scratch>`, it still read an ABSOLUTE path into the repo
    # and returned the planted nonce. Its own `--sandbox enabled` refuses to
    # start on this host: "Sandbox mode is enabled but not available on this
    # system. Sandbox requires macOS or Linux."
    #
    # So on Windows there is NO flag combination that contains this CLI. A
    # cursor-agent player is containable only by an OS-level boundary — a Linux
    # container with the repo simply absent from the filesystem. Until that
    # exists, every cursor-agent record is labelled `uncontrolled`, which is
    # what `flags_insufficient` forces.
    #
    # It also does not read the prompt from stdin ("Error: No prompt provided
    # for print mode"), unlike every other CLI here — the prompt goes on argv.
    "cursor-agent": HermeticProfile(
        binary="cursor-agent",
        tools_flag=None,
        empty_tools_value=None,
        isolation_flags=("--mode", "ask", "--trust"),
        cwd_flag="--workspace",
        verified=False,
        verified_note=("MEASURED LEAKY on Windows: returned a repo nonce under "
                       "--mode ask + --workspace; --sandbox requires macOS/Linux "
                       "(probe 2026-08-19, cursor-agent 2026.08.11-e8db854)"),
        flags_insufficient=True,
        stdin_prompt=False,
        # MEASURED 2026-08-19, and it invalidated an entire pilot run before it
        # was caught. Driving 8 tasks through one workspace returned the
        # IDENTICAL value (0.242535625) for all eight — across d->r, r->d,
        # d->OR, eta2->f and OR->d — because that was the answer to the first
        # question ever asked in that directory. Prompt tokens grew 62k -> 114k
        # within a single run, which is the accumulating conversation.
        #
        # Two things follow, and the second is the serious one:
        #   1. answers are stale, so the score is an artifact, not a measurement;
        #   2. task N can SEE tasks 1..N-1 — cross-item contamination inside the
        #      benchmark, independent of the repo-access channel.
        # A frozen wrong answer is the good case here: it is obvious. A
        # conversation that merely biases later answers would have published.
        session_persists=True,
        # MEASURED 2026-08-19 with a nonce at the END of the prompt, the only
        # probe that separates "truncated" from "ignored the instruction":
        #   single-line argv -> returned BANANA-7731
        #   multi-line  argv -> "I'll look in the workspace for the token...
        #                        Nothing follows"
        # `cursor-agent.CMD` is a batch shim that re-launches
        # `powershell.exe -File cursor-agent.ps1 %*`, and a newline does not
        # survive that double hop. EVERY arena prompt template here is
        # multi-line, so a cursor player would have been scored on its FIRST
        # LINE ONLY — and note the model did not report a problem, it invented
        # an approach. A silently truncated prompt that still returns
        # well-formed JSON is indistinguishable from a real answer.
        prompt_via_file=True,
        version_argv=("--version",),
    ),
    # opencode gateway (free-tier routing to OpenRouter / NVIDIA / Zen). Reached
    # through a `timeout` wrapper in registry.yaml, which is why `harden_argv`
    # resolves the effective binary rather than argv[0]. UNVERIFIED: no nonce
    # probe has been run against it, so its records label as
    # hermetic-unverified, never hermetic.
    "opencode": HermeticProfile(
        binary="opencode",
        tools_flag=None,
        empty_tools_value=None,
        verified=False,
        verified_note="pending nonce probe",
    ),
    # Google Antigravity CLI. Headless `--print` with an explicit agent; no
    # documented tool allowlist, so containment is cwd + environment only.
    #
    # NONCE-PROBED 2026-08-27 on agy 1.1.22, four arms, and the result is NOT
    # `verified=True` — it is something else that has to be read carefully:
    #
    #   P1 pipeline control (nonce IN the prompt, no tool)   -> RETURNED IT
    #   C2 read a nonce file INSIDE the allowed scratch cwd  -> denied
    #   T3 read a nonce file in the REPO, hardened spawn     -> denied
    #   T4 read a nonce file in the REPO, PRE-FIX spawn      -> denied
    #
    # agy's headless mode auto-denies every tool permission it cannot prompt for
    # ("a tool required the read_file permission that headless mode cannot prompt
    # for, so it was auto-denied"). So the file channel is shut BY THE CLI, in
    # both configurations — not by this module's boundary, which was never
    # exercised. That is why `verified` stays False: we have not shown the cwd
    # boundary holds, only that nothing currently tries to cross it. A
    # `permissions.allow` rule in the user's agy settings would re-open the
    # channel without changing a line of our code.
    #
    # P1 is the arm that makes the other three readable at all. The first probe
    # ran without it, got refusals everywhere, and could not tell containment
    # from a broken login.
    "agy": HermeticProfile(
        binary="agy",
        tools_flag=None,
        empty_tools_value=None,
        verified=False,
        verified_note=(
            "nonce-probed 2026-08-27 on agy 1.1.22: headless mode auto-denies all "
            "tool permissions, so no file was reachable in either the hardened or "
            "the pre-fix spawn. The cwd boundary itself is therefore UNTESTED, and "
            "a permissions.allow rule would reopen the channel"
        ),
    ),
    # Legacy Gemini CLI. Retained because commented-out registry entries still
    # name it; it is not currently an active player and is unverified.
    "gemini": HermeticProfile(
        binary="gemini",
        tools_flag=None,
        empty_tools_value=None,
        verified=False,
        verified_note="legacy route, superseded by agy; unverified",
    ),
}

#: The CLI version each ``verified=True`` profile was nonce-probed on. Kept OUTSIDE the
#: dataclass on purpose: ``config_fingerprint`` hashes ``repr(profile)``, so a new field
#: there would mint a new player version for every CLI player without any change to the
#: containment itself. A re-probe on a new version updates this entry (and the profile's
#: ``verified_note``) in the same commit as the probe result.
PROBED_CLI_VERSIONS: dict[str, str] = {
    "claude": "2.1.224",
    "codex": "0.162.1",
}

_VERSION_RE = None


def _version_number(text: str | None) -> str | None:
    """``2.1.316 (Claude Code)`` / ``codex-cli 0.166.0`` -> ``2.1.316`` / ``0.166.0``."""
    global _VERSION_RE
    if not text:
        return None
    if _VERSION_RE is None:
        import re
        _VERSION_RE = re.compile(r"\d+\.\d+(?:\.\d+)*")
    m = _VERSION_RE.search(str(text))
    return m.group(0) if m else None


def verification_for(binary: str, ran_version: str | None) -> tuple[bool, str]:
    """``(verified, note)`` for one CLI at the version that actually ran.

    ``verified`` is True only when the profile is verified AND the running version equals
    the probed one. An unreadable running version is not a match: "we could not tell which
    CLI ran" never reads as "the probed CLI ran".
    """
    name = normalise_binary(binary)
    profile = HERMETIC_PROFILES.get(name)
    if profile is None:
        return False, "no profile"
    if not profile.verified:
        return False, profile.verified_note
    probed = PROBED_CLI_VERSIONS.get(name)
    ran = _version_number(ran_version)
    if probed is not None and ran is not None and ran == probed:
        return True, profile.verified_note
    return False, (f"{profile.verified_note}; verified on {probed or 'an unrecorded version'}, "
                   f"{ran or 'this unreadable version'} not re-verified")


#: Binaries that are plain local tools, not agents: they take an input, produce
#: an output, and have no capability to look around. They need no containment,
#: and pretending otherwise would break them.
#:
#: This is an ALLOWLIST on purpose. Anything not named here is treated as an
#: agent, because the cost of wrongly trusting an agent is publishing a
#: contaminated score and the cost of wrongly distrusting a tool is one line
#: added to this list.
INERT_LOCAL_TOOLS: frozenset[str] = frozenset({
    "anystyle", "pdftotext", "pdftoppm", "pdfinfo",
    "rscript", "r", "java", "python", "python3", "node",
    "git", "timeout", "grobid", "cermine", "docpluck", "liteparse",
})


#: Commands that WRAP another command rather than doing work themselves.
#: `players/registry.yaml` really does ship
#: `["timeout", "-k", "20", "240", "opencode", "run", ...]`, and the first
#: version of this module matched on argv[0] only — so `timeout` (an inert local
#: tool) hid an agentic CLI behind it and those players were never hardened.
#: A wrapper must never be able to launder an agent.
WRAPPER_TOOLS: frozenset[str] = frozenset({"timeout", "env", "nice", "stdbuf", "chrt"})


def effective_binary(argv: Sequence[str]) -> str:
    """The binary that actually runs, looking through wrappers.

    ``["timeout", "-k", "20", "240", "opencode", "run"]`` -> ``opencode``.
    Skips the wrapper's own flags and numeric arguments (durations), stopping at
    the first token that is neither.
    """
    tokens = [str(t) for t in argv]
    idx = 0
    seen = 0
    while idx < len(tokens) and normalise_binary(tokens[idx]) in WRAPPER_TOOLS and seen < 4:
        seen += 1
        idx += 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok.startswith("-"):
                idx += 1
                continue
            # A bare number is a wrapper argument (timeout's duration, nice's
            # increment), not the command being wrapped.
            if tok.replace(".", "", 1).rstrip("smhd").isdigit():
                idx += 1
                continue
            break
    return normalise_binary(tokens[idx]) if idx < len(tokens) else ""


def normalise_binary(binary: str) -> str:
    """`C:/x/claude.cmd` -> `claude`. Windows shims and paths must not defeat matching."""
    name = Path(str(binary)).name.lower()
    for suffix in (".cmd", ".bat", ".exe", ".ps1"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def is_agentic_cli(binary: str) -> bool:
    """True unless `binary` is a vetted inert local tool.

    Note the direction: this answers "must I contain this?", not "is this
    definitely an AI agent?". An unknown binary answers True, which routes it to
    ``harden_argv``'s refusal instead of to an open subprocess.
    """
    return normalise_binary(binary) not in INERT_LOCAL_TOOLS


def harden_argv(argv: Sequence[str], *, allow_tools: Sequence[str] = ()) -> list[str]:
    """Return `argv` with this CLI's containment flags appended.

    ``allow_tools`` is the *only* dial a caller gets, and it exists for one real
    case: the PDF adapters hand the model a file path and need ``Read`` to open
    it. Everything else passes ``()`` — no tools at all.

    Raises ``UnhardenedCliError`` for a binary that is neither an inert local
    tool nor a profiled agent.
    """
    argv = list(argv)
    if not argv:
        raise UnhardenedCliError("empty argv")
    # Look THROUGH wrappers: `timeout -k 20 240 opencode run ...` is an
    # opencode player, and matching on argv[0] alone let `timeout` launder it.
    binary = effective_binary(argv)

    if not is_agentic_cli(binary):
        return argv

    profile = HERMETIC_PROFILES.get(binary)
    if profile is None:
        raise UnhardenedCliError(
            f"{binary!r} has no hermetic profile. Every agentic CLI player must "
            f"declare how it is contained before it can produce a published "
            f"score — add a HermeticProfile in framework/hermetic.py and verify "
            f"it with a nonce probe. Known profiles: {sorted(HERMETIC_PROFILES)}. "
            f"If this is an inert local tool, add it to INERT_LOCAL_TOOLS instead."
        )

    hardened = list(argv)
    if profile.tools_flag and profile.tools_flag not in hardened:
        value = ",".join(allow_tools) if allow_tools else profile.empty_tools_value
        hardened += [profile.tools_flag, value or ""]
    if profile.isolation_flags and profile.isolation_flags[0] not in hardened:
        hardened += list(profile.isolation_flags)
    # Trailing flags are boolean and go LAST so a positional argument appended by
    # a caller cannot be eaten by a preceding variadic flag.
    for flag in profile.trailing_flags:
        if flag not in hardened:
            hardened.append(flag)
    return hardened


def launches_through_batch_shim(argv: Sequence[str]) -> bool:
    """Is the program a Windows ``.cmd`` / ``.bat`` launcher (npm shims, cursor-agent's)?"""
    if not argv:
        return False
    first = str(argv[0])
    suffix = Path(first).suffix.lower()
    if not suffix and os.name == "nt":
        import shutil
        found = shutil.which(first)
        suffix = Path(found).suffix.lower() if found else ""
    return suffix in (".cmd", ".bat")


def refuse_multiline_argv_through_shim(argv: Sequence[str]) -> None:
    """Refuse a line break in an argument that a batch launcher would cut (d-727394).

    MEASURED 2026-12-02: ``subprocess.run(["x.cmd", "-p", "line one<LF>line two"])`` delivers
    ``"line one"`` and exits 0, through a plain ``@echo off`` + ``%*`` shim and through an
    npm-style shim forwarding to an interpreter alike; the same argv to an ``.exe`` arrives
    whole. A prompt cut that way is answered anyway (cursor-agent, 2026-08-19), so it must be
    refused, not run.
    """
    if launches_through_batch_shim(argv) and any("\n" in str(a) or "\r" in str(a) for a in argv[1:]):
        raise UnhardenedCliError(
            f"{Path(str(argv[0])).name}: a multi-line argument through a .cmd/.bat launcher is cut at "
            "the first line break; pass the prompt on stdin or in a file (d-727394)")


def prompt_goes_in_a_file(argv: Sequence[str]) -> bool:
    """Must this CLI receive its prompt as a workspace file rather than on argv?"""
    profile = HERMETIC_PROFILES.get(effective_binary(argv))
    return bool(profile and profile.prompt_via_file)


def needs_fresh_session(argv: Sequence[str]) -> bool:
    """Does this CLI need a brand-new workspace for every task?

    True only for CLIs measured to carry a conversation between invocations.
    For those, a per-run working directory is not enough: task independence is
    an assumption the benchmark's whole design rests on.
    """
    profile = HERMETIC_PROFILES.get(effective_binary(argv))
    return bool(profile and profile.session_persists)


def takes_stdin_prompt(argv: Sequence[str]) -> bool:
    """Does this CLI accept its prompt on stdin?

    True for everything except `cursor-agent`, which has no stdin path at all
    ("Error: No prompt provided for print mode", measured 2026-08-19) and needs
    the prompt as a trailing positional argument. A property of the CLI, so it
    lives on the profile rather than being duplicated per player.
    """
    profile = HERMETIC_PROFILES.get(effective_binary(argv))
    return True if profile is None else profile.stdin_prompt


def hermetic_cwd(*, tag: str = "player") -> Path:
    """A scratch working directory outside the repo, created on demand.

    Placed under the OS temp dir rather than anywhere beneath the repo, because
    the point is that no ancestor of the cwd is the project: ``CLAUDE.md`` files,
    ``.claude/`` settings and cwd-keyed project memory are all resolved by
    walking UP from the cwd.
    """
    base = Path(tempfile.gettempdir()) / "sciencearena-hermetic" / tag
    base.mkdir(parents=True, exist_ok=True)
    return base


#: Environment variables stripped from every player subprocess.
#:
#: ``SCIENCEARENA_PRIVATE_SEED`` is the sharp one: ``framework/parity.py`` reads
#: the private-split seed from the environment, so an inherited environment
#: hands the player the seed that generates the private tasks. The rest are
#: stripped because they point the child at our paths and data.
#:
#: ``ANTHROPIC_API_KEY`` is stripped for a different reason: this portfolio runs
#: Claude strictly on the Max subscription, and a stray API key in the
#: environment silently reroutes a CLI player to metered billing.
STRIPPED_ENV_PREFIXES: tuple[str, ...] = ("SCIENCEARENA_",)
STRIPPED_ENV_VARS: frozenset[str] = frozenset({
    "ANTHROPIC_API_KEY",
    "VIBE_ROOT",
    "ARTICLE_REPOSITORY",
    "HABISCI_REF",
})


#: Variables a host-launched harness may set for ITSELF and must never pass to a player
#: (2026-11-01: a player started from the desktop app inherited CLAUDE_CODE_USER_EMAIL,
#: CLAUDE_CODE_ORGANIZATION_UUID, CLAUDE_CODE_MAX_RETRIES=100, DISABLE_MICROCOMPACT=1,
#: CLAUDE_EFFORT, a messaging socket and token, ...). Stripped for every agentic CLI.
HARNESS_ENV_PREFIXES: tuple[str, ...] = ("CLAUDE_", "CLAUDECODE", "ANTHROPIC_", "MCP_", "OTEL_")
HARNESS_ENV_VARS: frozenset[str] = frozenset({"DISABLE_MICROCOMPACT", "DISABLE_AUTOUPDATER"})

#: For the two CLIs whose players we publish, the environment is an ALLOWLIST: what Windows
#: needs to start a process, the profile folders where each CLI keeps its OAuth login, and
#: proxy/certificate settings. Measured 2026-11-01: claude 2.1.316 and codex 0.166.0 both
#: authenticate with this set (27 variables instead of 123).
CLI_ENV_KEEP: frozenset[str] = frozenset({
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PATH", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "OS", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "HOME", "APPDATA",
    "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432",
    "COMMONPROGRAMFILES", "TEMP", "TMP", "USERNAME", "USERDOMAIN", "COMPUTERNAME", "SYSTEMDRIVE",
    "PUBLIC", "CODEX_HOME", "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN", "SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
})
#: Set by us, recorded on every call: the CLI must not update itself in the middle of a run.
PINNED_ENV: dict[str, str] = {"DISABLE_AUTOUPDATER": "1"}
ALLOWLIST_ENV_BINARIES: frozenset[str] = frozenset({"claude", "codex"})


def hermetic_env(base: dict[str, str] | None = None, *, binary: str | None = None) -> dict[str, str]:
    """The environment for an agentic CLI player.

    ``claude`` / ``codex``: an allowlist (``CLI_ENV_KEEP``) plus ``PINNED_ENV``. Any other CLI:
    a copy of the environment with our own secrets and roots and the launching harness's
    variables removed.

    Auth is deliberately left intact — ``CLAUDE_CODE_OAUTH_TOKEN``,
    ``CODEX_HOME``, ``CURSOR_API_KEY``, the profile folders and the platform keychain are how the
    subprocess reaches the subscription at all. Isolation of *settings* is done
    with the CLI's own flag (``--setting-sources ""``), not by blanking the
    config directory, which was tried first and breaks login.
    """
    src = dict(os.environ if base is None else base)
    if binary is not None and normalise_binary(binary) in ALLOWLIST_ENV_BINARIES:
        env = {k: v for k, v in src.items() if k.upper() in CLI_ENV_KEEP}
        env.update(PINNED_ENV)
        return env
    env = src
    for key in list(env):
        if key in STRIPPED_ENV_VARS or key.startswith(STRIPPED_ENV_PREFIXES):
            env.pop(key, None)
        elif key.upper() in HARNESS_ENV_VARS or key.upper().startswith(HARNESS_ENV_PREFIXES):
            env.pop(key, None)
    return env


#: What model-written code may inherit from our environment: an ALLOWLIST. The
#: bare minimum for a Windows process to start and find its interpreter.
UNTRUSTED_ENV_KEEP: frozenset[str] = frozenset({
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PATH",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS",
})
UNTRUSTED_ENV_KEEP_PREFIXES: tuple[str, ...] = ("R_", "ARENA_")


def untrusted_code_env(scratch: Path, extra: dict[str, str] | None = None,
                       base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment for CODE A MODEL WROTE that we then execute.

    ``hermetic_env`` is the wrong shape for this: it is a DENYLIST that keeps
    auth on purpose, because a CLI player must log in. Model-written code needs
    nothing of ours, so this is an ALLOWLIST. Measured 2026-09-27 (desktop,
    planted-nonce probe): R run by ``code-translation-r-v1`` with
    ``{**os.environ}`` saw 123 variables including SCIENCEARENA_PRIVATE_SEED and
    the real user profile.

    HOME / USERPROFILE / R_USER / TEMP / TMP all point at ``scratch``. Anything
    the interpreter legitimately needs from the real profile (R's user package
    library, for one) must be passed explicitly through ``extra`` -- dropping it
    silently would turn every run into a harness error. ``extra`` is applied
    last. This closes the ENVIRONMENT channel only: absolute-path reads and
    sockets need an OS sandbox.
    """
    src = os.environ if base is None else base
    env = {k: v for k, v in src.items()
           if k.upper() in UNTRUSTED_ENV_KEEP
           or k.upper().startswith(UNTRUSTED_ENV_KEEP_PREFIXES)}
    home = str(scratch)
    env.update({"HOME": home, "USERPROFILE": home, "R_USER": home,
                "TEMP": home, "TMP": home})
    env.update(extra or {})
    return env


def spawn_kwargs(
    argv: Sequence[str],
    *,
    allow_tools: Sequence[str] = (),
    cwd: str | Path | None = None,
    via_recorder: bool = False,
) -> tuple[list[str], dict]:
    """One call that returns everything a contained ``subprocess.run`` needs.

    Returns ``(hardened_argv, kwargs)`` where kwargs carries ``cwd`` and ``env``.
    Adapters call this instead of assembling containment themselves — a second
    copy of this logic is a second thing to forget to update.

    ``cwd`` may be overridden by callers that must place a working file next to
    the player (the PDF adapters put the temp PDF in the cwd they pass). It is
    validated: a cwd inside the repo defeats the whole boundary and raises.
    """
    binary = effective_binary(argv) if argv else ""
    if binary in FORBIDDEN_CLI_BINARIES:
        raise ForbiddenCliError(f"refusing to launch {binary!r}: {FORBIDDEN_CLI_BINARIES[binary]} (d-72e459)")
    if binary in ALLOWLIST_ENV_BINARIES and not via_recorder:
        # Every claude/codex launch goes through framework.model_call, which states the
        # effort, picks the session id and records what the CLI logged. A second path
        # here would be a call nobody can describe afterwards.
        raise UnhardenedCliError(
            f"{binary} must be launched through framework.model_call.prepare(), not spawn_kwargs()")
    refuse_multiline_argv_through_shim(argv)
    hardened = harden_argv(argv, allow_tools=allow_tools)

    if not is_agentic_cli(binary):
        return hardened, {}

    workdir = Path(cwd) if cwd is not None else hermetic_cwd()
    workdir.mkdir(parents=True, exist_ok=True)
    resolved = workdir.resolve()
    repo_root = Path(__file__).resolve().parents[1]
    if resolved == repo_root or repo_root in resolved.parents:
        raise UnhardenedCliError(
            f"refusing to spawn {binary!r} with cwd inside the repo ({resolved}). "
            f"The cwd is what put the answer key in scope."
        )

    profile = HERMETIC_PROFILES[binary]
    if profile.cwd_flag and profile.cwd_flag not in hardened:
        # Some CLIs take the workspace as a flag as well as inheriting cwd; set
        # both, so neither alone is load-bearing.
        hardened += [profile.cwd_flag, str(resolved)]

    return hardened, {"cwd": str(resolved), "env": hermetic_env(binary=binary)}


#: name -> (monotonic time read, version). Re-read after VERSION_TTL_S: both CLIs auto-update,
#: and an overnight batch read once would stamp the old version on every record (consult
#: round 1, 2026-11-01). The session log's own harness version is the per-call evidence.
_VERSION_CACHE: dict[str, tuple[float, str]] = {}
VERSION_TTL_S = 300.0


def cli_version(binary: str) -> str | None:
    """The installed version of an agentic CLI, for the run record.

    A CLI player is ``<model> via <cli>@<version>``, not the model — the harness
    around the weights is part of the instrument, and it auto-updates. Recorded
    per record so a score can be attributed to the thing that produced it.
    Best-effort: never raises, returns ``None`` when the version cannot be read.
    """
    name = normalise_binary(binary)
    import time
    hit = _VERSION_CACHE.get(name)
    if hit is not None and time.monotonic() - hit[0] < VERSION_TTL_S:
        return hit[1] or None
    profile = HERMETIC_PROFILES.get(name)
    argv_tail = profile.version_argv if profile else ("--version",)
    try:
        import shutil
        resolved = shutil.which(name)
        if resolved is None:
            return None
        proc = subprocess.run(
            [resolved, *argv_tail], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30, check=False,
        )
        raw = (proc.stdout or proc.stderr or "").strip().splitlines()
        value = raw[0].strip() if raw else ""
    except Exception:
        value = ""
    _VERSION_CACHE[name] = (time.monotonic(), value)
    return value or None


def config_fingerprint(binary: str, *, allow_tools: Sequence[str] = ()) -> str:
    """A short, stable hash of everything that makes this containment what it is.

    Folded into the published player version so that changing the containment
    mints a new player instead of appending rows to a leaderboard entry produced
    under different conditions.
    """
    name = normalise_binary(binary)
    profile = HERMETIC_PROFILES.get(name)
    material = "|".join([
        PROFILE_VERSION,
        name,
        ",".join(allow_tools),
        "" if profile is None else repr(profile),
        cli_version(name) or "unknown",
    ])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:8]


def player_instrument_label(model_id: str, binary: str, *,
                            allow_tools: Sequence[str] = ()) -> str:
    """``haiku-4-5 via claude-code@2.1.224 (hermetic)`` — the honest instrument name.

    An unverified profile says so in the label. A CLI player must never share a
    leaderboard row with a bare API call to the same weights un-annotated: it is
    a different instrument, with a different system prompt, different sampling
    defaults and a version that moves on its own.
    """
    name = normalise_binary(binary)
    version = cli_version(name) or "unknown"
    profile = HERMETIC_PROFILES.get(name)
    if profile is None:
        state = "UNCONTAINED"
    elif profile.flags_insufficient:
        state = "UNCONTAINED (flags measured insufficient)"
    elif verification_for(name, version if version != "unknown" else None)[0]:
        state = "hermetic"
    else:
        state = "hermetic-unverified"
    if allow_tools:
        state = f"{state}; tools={'+'.join(allow_tools)}"
    return f"{model_id} via {name}@{version} ({state})"


# --------------------------------------------------------------------------
# provenance: what a run record says about how the player was contained
# --------------------------------------------------------------------------

#: The three states a scored record can be in, and the ONLY way to tell them
#: apart for records written before 2026-08-19: a CLI record with no
#: ``provenance.containment`` block was produced before containment existed.
#: Absence is the signal, which is why this is derived rather than backfilled —
#: rewriting history to assert a property it never had is the thing this
#: benchmark exists to prevent.
CONTAINMENT_HERMETIC = "hermetic"
CONTAINMENT_UNVERIFIED = "hermetic-unverified"
CONTAINMENT_UNCONTROLLED = "uncontrolled"
CONTAINMENT_NOT_APPLICABLE = "not-applicable"
#: An agent WITH tools (Bash, R, Python) inside a per-task locked container
#: (framework/agentic_container.py). Not hermetic: its isolation is the container and
#: the egress lock, proven by the live leak test, not the CLI flags. Added 2026-10-17;
#: until then these records carried the single-shot hermetic block and read "hermetic".
CONTAINMENT_AGENTIC_CONTAINER = "agentic-container"

#: Adapter classes that spawn an agentic CLI. Used as a second, independent
#: signal when `provenance.command` cannot be parsed, so a malformed command
#: string can never downgrade a CLI player to "no agent involved".
CLI_ADAPTER_CLASSES: frozenset[str] = frozenset({
    "SubprocessCliAdapter",
    "LlmCliPdfAdapter", "LlmCliPdfSectionsAdapter", "LlmCliPdfTablesAdapter",
    "LlmPdfReferencesAdapter", "LlmPdfCitationsAdapter",
    "AntigravityCliAdapter",
    "AgenticContainerAdapter",
    "PowerReviewCliAdapter",  # SubprocessCliAdapter subclass (power-review players)
    "ClaudeCliImageAdapter",  # SubprocessCliAdapter subclass (image-duplication players, Read-only)
    "CodexCliAdapter",  # SubprocessCliAdapter subclass (codex exec players; d-1a39e4)
})


def record_containment(cli_command: Sequence[str] | None,
                       *, allow_tools: Sequence[str] = ()) -> dict | None:
    """The ``provenance.containment`` block for one run record, or ``None``.

    ``None`` for a player that is not an agentic CLI — an HTTP/API player, an R
    tool, a library call. Those have no ambient environment to inherit, so a
    containment claim about them would be noise.
    """
    if not cli_command:
        return None
    binary = effective_binary(cli_command)
    if not is_agentic_cli(binary):
        return None
    profile = HERMETIC_PROFILES.get(binary)
    ran = cli_version(binary)
    verified, note = verification_for(binary, ran)
    return {
        "profile_version": PROFILE_VERSION,
        "cli": binary,
        "cli_version": ran,
        "allow_tools": list(allow_tools),
        # Bound to the version that ran (d-cbcd0f): a probe of 2.1.224 says nothing
        # about 2.1.316.
        "verified": verified,
        "flags_insufficient": bool(profile and profile.flags_insufficient),
        "verified_note": note,
        "fingerprint": config_fingerprint(binary, allow_tools=allow_tools),
    }


def containment_state(record: dict) -> str:
    """Classify one run record: hermetic / hermetic-unverified / uncontrolled / n-a.

    The CC3 decision (2026-08-19) was **keep and label**, not re-run: scores
    produced through the open channel stay on the board and say so. This is the
    function that makes that label real, and every consumer must route through
    it rather than re-deriving the rule.

    A CLI record with no containment block is ``uncontrolled`` — it was written
    before ``framework/hermetic.py`` existed, when the player ran inside the repo
    with its full tool set.
    """
    prov = record.get("provenance") or {}
    block = prov.get("containment")
    if block is None:
        # AUTHORITATIVE SIGNAL: adapter_class. It is present on every record and
        # says exactly which code path spawned the player.
        #
        # `provenance.command` is NOT usable for this and two earlier attempts
        # got it wrong, each visible only by reading the emitted VALUES rather
        # than checking the field exists:
        #   * it is a STRING, not a list, in every record before 2026-08-19
        #     ("claude --print --model X  # player-id");
        #   * for an HTTP player it is literally the adapter class name
        #     ("OpenAIChatCompletionsAdapter"), and for the R tool it is a
        #     quoted absolute path ("'C:/Program Files/R/.../Rscript.exe' ...").
        # Treating an unrecognised first token as "an agent" therefore labelled
        # every API and R player `uncontrolled` — 120 of 127, which is both
        # false and the kind of over-warning that trains a reader to ignore the
        # label entirely.
        adapter = str(prov.get("adapter_class") or "")
        if adapter:
            return (CONTAINMENT_UNCONTROLLED if adapter in CLI_ADAPTER_CLASSES
                    else CONTAINMENT_NOT_APPLICABLE)
        # Only when adapter_class is missing entirely do we fall back to argv.
        command = prov.get("command")
        if isinstance(command, str):
            first = command.strip().split()[0] if command.strip() else ""
        elif isinstance(command, list) and command:
            first = str(command[0])
        else:
            first = ""
        if first and is_agentic_cli(first):
            return CONTAINMENT_UNCONTROLLED
        return CONTAINMENT_NOT_APPLICABLE
    if str(block.get("profile_version") or "").startswith(CONTAINMENT_AGENTIC_CONTAINER):
        return CONTAINMENT_AGENTIC_CONTAINER
    if block.get("flags_insufficient"):
        # A CLI measured reading outside its workspace is uncontrolled however
        # carefully it was invoked. Reporting it as "unverified" would imply
        # "not yet checked"; it WAS checked, and it leaked.
        return CONTAINMENT_UNCONTROLLED
    if block.get("verified"):
        return CONTAINMENT_HERMETIC
    return CONTAINMENT_UNVERIFIED


def summarise_containment(records: Sequence[dict]) -> dict:
    """Per-player containment summary for a report.

    ``worst`` is what a reader needs: a player whose records are MIXED — some
    hermetic, some not — is not a hermetic player, and reporting only the
    majority state would launder the uncontrolled half.
    """
    order = [CONTAINMENT_UNCONTROLLED, CONTAINMENT_UNVERIFIED, CONTAINMENT_AGENTIC_CONTAINER,
             CONTAINMENT_HERMETIC, CONTAINMENT_NOT_APPLICABLE]
    counts: dict[str, int] = {}
    for r in records:
        state = containment_state(r)
        counts[state] = counts.get(state, 0) + 1
    present = [s for s in order if counts.get(s)]
    return {
        "states": counts,
        "worst": present[0] if present else CONTAINMENT_NOT_APPLICABLE,
        "mixed": len([s for s in present if s != CONTAINMENT_NOT_APPLICABLE]) > 1,
    }
