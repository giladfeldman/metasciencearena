"""I4RPipelineAdapter -- an I4R audit PIPELINE (many model calls) as one player, one task at a time.

WHAT IT IS. The I4R AI-audit protocol (I4Replication/AI-audit-protocol @ 00501a78, i4r-audit 2.7.11,
CC BY 4.0) is a multi-step agentic pipeline: intake, five Phase-1 auditors, a coordinator that drafts
the comment, critique rounds, verification, delivery. It is not one model call, so it cannot be a
SubprocessCliAdapter. This adapter is the whole pipeline as a player: `play_task` writes the task's
package into a fresh tree, runs the pilot's existing launcher scripts (pilots/i4r/run_in_pilot.sh,
pilots/i4r/variant/r6_intake.sh, r7_orchestrate.sh) in the pilot container, and converts the
pipeline's final comment into the arena's output schema. It is run by CORE. It is NOT an I4R audit and
nothing it produces is delivered, filed or sent.

PRECEDENT. The closest MSA precedents are AgenticContainerAdapter (a model that runs tools inside its
own locked per-task container, a named host exemption) and HumanReplayAdapter (an answer produced
outside the runner, scored by the arena's own scorer and recorded by RunRecordWriter). Neither imports
a precomputed answer here: the pipeline runs inside `play_task`, so the runner writes the record, the
env and the call_config exactly as for every other player.

ROUTES (registry `i4r_route`):
  variant   CORE variant of i4r-audit 2.7.11 (Haiku 5.5 + Luna) -- not an I4R audit. Mounts the fork
            (registry `i4r_skill_dir`, made by pilots/i4r/variant/make_fork.py) over the image's skill.
  full      i4r-audit 2.7.11 full pipeline, run by CORE -- not an I4R audit. The image's skill,
            unmodified; auditors and coordinator on Sonnet 5.5 (the shipped coordinator route).
  baseline  i4r-audit baseline 1.2.0 (one Sonnet 5.5 call on a Phase-1 snapshot), run by CORE -- not an
            I4R audit. pilots/i4r/variant/r8_baseline.sh: the intake (whose critic-access check is one
            minimal Codex call on the ChatGPT plan), then run_phase1.py --probe-only with a Claude binary
            that answers only --version, which publishes this task's Phase-1 snapshot and stops at the
            probe with zero auditor inferences; then the R8 tree (run.json, the snapshot, a one-paper
            SUBSET.json), the baseline's provider-free preflight, and one run_baseline.py call.

OUTPUT CONVERSION. variant/full: the final comment is the newest of audit/report/REPORT_final.md,
REPORT_v<N>.md. Each numbered section becomes one finding through pilots/i4r/report_findings.py (the
coordinator's own words, nothing paraphrased). The comment carries no per-finding conclusion flag, so
`changes_conclusion` is null on every converted finding (schemas/output.schema.json allows null for
exactly this case) -- never guessed. baseline: findings.json is structured; each finding becomes
where = its section, claim = its claim, evidence = every other field as JSON (id, claim and section
dropped), and changes_conclusion = the baseline's own boolean (null when it states none). This is the
conversion the pilot's R8 answer used (tmp/r8_answer.json), plus the baseline's declared flag.

WHAT IS RECORDED (last_request_body -> call_config; last_response_meta -> response_meta):
route, declared models and efforts per role, the per-call and orchestrator USD caps, the image and
its id, the container settings run_in_pilot.sh applies (capabilities, seccomp/apparmor), the sha256 of
every launcher script, of the fork diff, and per-call cost from the shared spend ledger (entries whose
reserve carries this task's unique role label), plus the roles and models the audit's run.json says
were served.

Spend. Running this player SPENDS API credit (SCIENCEARENA_ANTHROPIC_KEY via run_in_pilot.sh's brake,
ledger period I4R_PILOT_PERIOD) and ChatGPT-plan quota. Nothing was run while writing this adapter;
it is tested only with a fake launcher (players/adapters/tests/test_i4r_board_adapters.py).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from framework.player_adapter import (VERSION_ABSENT_BY_DESIGN, PlayerAdapter, VersionAbsence,
                                      register_adapter_class)

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "pilots" / "i4r"
DEFAULT_LAUNCHER = ("bash", str(PILOT_DIR / "run_in_pilot.sh"))
HARNESS_FILES = ("run_in_pilot.sh", "variant/r6_intake.sh", "variant/r7_orchestrate.sh",
                 "variant/r8_baseline.sh", "variant/fork.diff", "report_findings.py")
ROUTES = ("variant", "full", "baseline")
#: The pilot image (pilots/i4r/docker/Dockerfile.v3 + Dockerfile.v4: fonts, openpyxl, jsonschema, the
#: Times-metric font alias in 99-i4r-times.conf). run_in_pilot.sh still defaults to 0.1 for the pilot record;
#: this adapter always passes I4R_IMAGE, so its runs never fall back to that.
DEFAULT_IMAGE = "msa-i4r-pilot:0.4"
#: The package location the pilot's intake script expects (r6_intake.sh: P=...).
#: Where each arena's paper sits in the I4R tree, and the DOI/title init_run.sh records. The launchers read
#: these as I4R_JOURNAL / I4R_FOLDER / I4R_DOI / I4R_TITLE (Board S values are their defaults).
#: A held-out arena's paper is NOT named here: this file is publicly mirrored, and naming a held-out paper
#: publishes its membership in the split. Such an arena keeps its identity in `arenas/<id>/i4r_paper.json`
#: (the arena directory is not mirrored); `paper_for` reads it from there.
PAPERS = {
    "i4r-repro-audit-synthetic-v1": {
        "journal": "SyntheticJournal", "folder": "NoiseWorkingMemory",
        "doi": "10.0000/core-synthetic.noise-wm-001",
        "title": "Background Noise Impairs Working Memory Span: A Within-Subject Experiment"},
}
PKG_REL = "data/SyntheticJournal/NoiseWorkingMemory"     # Board S paths (kept for the tests and old callers)
AUDIT_REL = "runs/SyntheticJournal/NoiseWorkingMemory/audit"


def paper_for(arena_id: str | None) -> dict:
    arena_id = arena_id or "i4r-repro-audit-synthetic-v1"
    paper = PAPERS.get(arena_id)
    if paper is None:
        local = REPO_ROOT / "arenas" / arena_id / "i4r_paper.json"
        if local.is_file():
            paper = json.loads(local.read_text(encoding="utf-8"))
    if paper is None:
        raise RuntimeError(f"no I4R paper identity for arena {arena_id!r} (add arenas/{arena_id}/i4r_paper.json, "
                           "or i4r_pipeline.PAPERS for a revealed arena)")
    return paper


def paper_env(paper: dict) -> str:
    """The inline env prefix the container command gets (run_in_pilot.sh forwards no extra env)."""
    return " ".join(f"I4R_{k.upper()}={shlex.quote(v)}" for k, v in paper.items()) + " "
#: What run_in_pilot.sh passes to `docker run` (owner approval 2026-11-06), recorded on every call.
CONTAINER_SETTINGS = {"caps": ["SYS_ADMIN", "NET_ADMIN"], "seccomp": "unconfined",
                      "apparmor": "unconfined", "privileged": False, "rm": True,
                      "mounts": ["/tree (task tree, rw)", "/harness (pilots/i4r/variant, ro)",
                                 "/ledger (spend ledger)", "/codex-host/auth.json (Codex login)"]}


def git_bash() -> str | None:
    """The first bash that has cygpath: $I4R_BASH, then Git for Windows' usual installs, then PATH."""
    cands = [os.environ.get("I4R_BASH")]
    for root in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
        if root:
            cands.append(os.path.join(root, "Git", "bin", "bash.exe"))
    cands.append(shutil.which("bash"))
    for c in cands:
        if not c or not os.path.isfile(c):
            continue
        cp = subprocess.run([c, "-c", "command -v cygpath"], capture_output=True, text=True, check=False)
        if cp.returncode == 0:
            return c
    return None


def _sha256_file(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _resolve(value: str) -> str:
    """${VAR} placeholders from the environment; an unset one RAISES and names itself."""
    def sub(m):
        v = os.environ.get(m.group(1))
        if not v:
            raise RuntimeError(f"{m.group(1)} is not set (needed by an i4r pipeline player)")
        return v
    return re.sub(r"\$\{([A-Z0-9_]+)\}", sub, value)


def _report_findings_module():
    spec = importlib.util.spec_from_file_location("_i4r_report_findings", PILOT_DIR / "report_findings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def final_comment(audit_dir: Path) -> Path | None:
    """REPORT_final.md if the pipeline delivered it, else the highest REPORT_v<N>.md (a draft)."""
    rep = audit_dir / "report"
    if (rep / "REPORT_final.md").is_file():
        return rep / "REPORT_final.md"
    drafts = sorted(rep.glob("REPORT_v*.md"),
                    key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    return drafts[-1] if drafts else None


def stop_evidence(audit_dir: Path, *, max_chars: int = 20000) -> dict:
    """The stop note and sandbox-denial records of a run that wrote no comment, bounded in size."""
    out: dict = {}
    stop = audit_dir / "ORCHESTRATOR_STOP.md"
    if stop.is_file():
        out["ORCHESTRATOR_STOP.md"] = stop.read_text(encoding="utf-8", errors="replace")[:max_chars]
    for p in sorted(audit_dir.rglob("sandbox_denials.json")):
        if len(out) > 40:
            break
        out[p.relative_to(audit_dir).as_posix()] = p.read_text(encoding="utf-8", errors="replace")[:max_chars]
    return out


def comment_to_output(md_path: Path) -> dict:
    mod = _report_findings_module()
    found = mod.comment_sections(md_path.read_text(encoding="utf-8"), md_path.name)
    return {"findings": [{"where": f["where"], "claim": f["claim"], "evidence": f.get("evidence", ""),
                          "changes_conclusion": None} for f in found]}


def baseline_findings_to_output(findings_json: dict) -> dict:
    """i4r-audit baseline findings.json -> the arena's output schema (see OUTPUT CONVERSION)."""
    out = []
    for f in findings_json.get("findings") or []:
        cc = f.get("changes_conclusion")
        out.append({"where": f.get("section") or "", "claim": f.get("claim") or "",
                    "evidence": json.dumps({k: v for k, v in f.items() if k not in ("id", "claim", "section")},
                                           ensure_ascii=False),
                    "changes_conclusion": cc if isinstance(cc, bool) else None})
    return {"findings": out}


def ledger_calls(ledger: Path, period: str, role: str) -> list[dict]:
    """Per-call spend for one role label: reserve -> settle pairs from the shared ledger."""
    if not ledger.is_file():
        return []
    res, settle = {}, {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("period") != period:
            continue
        if e.get("kind") == "reserve" and re.search(rf"(^|\s)role={re.escape(role)}(\s|$)", e.get("detail", "")):
            res[e["id"]] = e
        elif e.get("kind") == "settle":
            settle[e["id"]] = e
    calls = []
    for cid, r in res.items():
        s = settle.get(cid)
        m = re.search(r"model=(\S+)", r.get("detail", ""))
        calls.append({"id": cid, "model": m.group(1) if m else None,
                      "usd": s["usd"] if s else r["usd"], "settled": bool(s),
                      "basis": (s or {}).get("detail") or "reserved ceiling, never settled"})
    return calls


class I4RPipelineAdapter(PlayerAdapter):
    latency_measured = True

    def __init__(self, *args, i4r_route: str, i4r_models: dict, i4r_effort: dict, i4r_cap_usd: dict,
                 i4r_image: str = None, i4r_skill_dir: str | None = None, i4r_launcher: list | None = None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if i4r_route not in ROUTES:
            raise ValueError(f"i4r_route must be one of {ROUTES}, got {i4r_route!r}")
        if i4r_route == "variant" and not i4r_skill_dir:
            raise ValueError("the variant route needs i4r_skill_dir (the fork made by make_fork.py)")
        for key in ("call", "orchestrator", "turn_margin"):
            if not isinstance((i4r_cap_usd or {}).get(key), (int, float)):
                raise ValueError(f"i4r_cap_usd.{key} must be a number (USD)")
        self.route = i4r_route
        self.models = dict(i4r_models or {})
        self.effort = dict(i4r_effort or {})
        self.caps = dict(i4r_cap_usd)
        self.image = i4r_image or DEFAULT_IMAGE
        self.skill_dir_raw = i4r_skill_dir
        self.launcher = [str(x) for x in (i4r_launcher or DEFAULT_LAUNCHER)]
        self._image_id: str | None = None
        self._skill_dir: str | None = None
        self._body: dict | None = None
        self._meta: dict | None = None
        self._raw: dict | None = None

    def version_absence_reason(self) -> VersionAbsence:
        return VersionAbsence(VERSION_ABSENT_BY_DESIGN,
                              "the pinned I4R commit and skill version are the version (player_version); "
                              "the launcher and fork hashes are in call_config")

    # ---------------------------------------------------------------- setup
    def prepare(self) -> None:
        if self.route == "baseline" and not self.models.get("baseline"):
            raise RuntimeError(f"{self.player_id}: the baseline route needs i4r_models.baseline")
        if self.skill_dir_raw:
            self._skill_dir = _resolve(self.skill_dir_raw)
            if not Path(self._skill_dir, "SKILL.md").is_file():
                raise RuntimeError(f"{self.player_id}: no SKILL.md under i4r_skill_dir {self._skill_dir}")
        if self.launcher == list(DEFAULT_LAUNCHER):
            cp = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", self.image],
                                capture_output=True, text=True, check=False)
            if cp.returncode != 0:
                raise RuntimeError(f"{self.player_id}: image {self.image} is not available: {cp.stderr.strip()[:200]}")
            self._image_id = cp.stdout.strip()
            # run_in_pilot.sh converts paths with cygpath, so `bash` must be Git Bash, not WSL's. On Windows a
            # bare "bash" from Python resolves to System32ash.exe (WSL) before PATH, so find Git Bash itself.
            bash = git_bash()
            if bash is None:
                raise RuntimeError(f"{self.player_id}: no Git Bash with cygpath found (set I4R_BASH); "
                                   "run_in_pilot.sh needs Git Bash")
            self.launcher = [bash, *self.launcher[1:]]
            if not os.environ.get("SCIENCEARENA_ANTHROPIC_KEY"):
                raise RuntimeError(f"{self.player_id}: SCIENCEARENA_ANTHROPIC_KEY is not set (run_in_pilot.sh needs it)")

    # ---------------------------------------------------------------- one task
    def _launch(self, tree: Path, cap: float, role: str, command: str, timeout_s: int, log: list,
                child_cap: float | None = None) -> None:
        env = dict(os.environ)
        env["BRAKE_TURN_MARGIN_USD"] = str(self.caps["turn_margin"])
        # The launcher cap bounds EVERY claude call in the container. child_cap lowers it for the calls the
        # first one spawns (2026-11-07: the orchestrator step launched at 15 let each of five concurrent
        # auditors reserve 15+1 as well, and the brake refused three of them under the period budget).
        if child_cap is not None:
            env["BRAKE_CHILD_MAX_CALL_USD"] = str(child_cap)
        else:
            env.pop("BRAKE_CHILD_MAX_CALL_USD", None)
        env["I4R_IMAGE"] = self.image
        if self._skill_dir:
            env["I4R_SKILL_DIR"] = self._skill_dir
        else:
            env.pop("I4R_SKILL_DIR", None)
        argv = [*self.launcher, str(tree), str(cap), role, "--", "bash", "-c", command]
        cp = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            env=env, timeout=timeout_s, check=False)
        log.append({"command": command, "returncode": cp.returncode,
                    "stdout_tail": cp.stdout[-2000:], "stderr_tail": cp.stderr[-2000:]})
        if cp.returncode != 0:
            raise RuntimeError(f"i4r pipeline step failed (rc={cp.returncode}): {command[:80]}: "
                               f"{(cp.stderr or cp.stdout).strip()[-300:]}")

    def play_task(self, envelope: dict, *, timeout_s: int) -> dict:
        self._body = self._meta = self._raw = None
        files = (envelope.get("input") or {}).get("files")
        paper = paper_for(envelope.get("arena_id"))
        pkg_rel, audit_rel = f"data/{paper['journal']}/{paper['folder']}", f"runs/{paper['journal']}/{paper['folder']}/audit"
        self._audit_rel, envp = audit_rel, paper_env(paper)
        if not isinstance(files, dict) or "paper/paper.txt" not in files:
            raise RuntimeError(f"{self.player_id}: the task input carries no package files")
        role = f"msa-{self.player_id}-{envelope['task_id']}-{uuid.uuid4().hex[:8]}"
        period = os.environ.get("I4R_PILOT_PERIOD", "2026-11-i4r-pilot")
        self._body = {
            "api": "i4r-pipeline", "provider": "anthropic-api+chatgpt-plan", "route": self.route,
            "model": self.models.get("coordinator") or self.models.get("baseline") or self.models.get("auditor"),
            "reasoning_effort": (self.effort.get("coordinator") or self.effort.get("baseline")
                                 or self.effort.get("auditor")),
            "models": self.models, "efforts": self.effort, "cap_usd": self.caps,
            "image": self.image, "image_id": self._image_id or "n/a", "container": CONTAINER_SETTINGS,
            "launcher": [Path(x).name for x in self.launcher],
            "harness_sha256": {f: _sha256_file(PILOT_DIR / f) for f in HARNESS_FILES},
            "skill": ("i4r-audit baseline 1.2.0 @ 00501a78 (image skill)" if self.route == "baseline" else
                      "i4r-audit 2.7.11 @ 00501a78" + (" + CORE fork (variant/fork.diff)" if self._skill_dir else "")),
            "ledger_period": period, "role_label": role,
        }
        base = Path(tempfile.mkdtemp(prefix="msa-i4r-"))
        tree = base / "tree"
        log: list = []
        try:
            pkg = tree / pkg_rel
            for rel in sorted(r for r in files if r != "paper/paper.txt"):   # every package file the task carries
                p = pkg / "package" / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(files[rel], encoding="utf-8", newline="\n")
            staging = tree / "_paper"
            staging.mkdir(parents=True)
            (staging / "paper.txt").write_text(files["paper/paper.txt"], encoding="utf-8", newline="\n")
            # The paper as the PDF the intake expects, made in the container from paper.txt (as in R3-R9);
            # paper.txt is removed so no auditor sees a second copy.
            self._launch(tree, 0.01, role, "set -e; cd /tree && soffice --headless --convert-to pdf --outdir "
                         f"/tree/_paper /tree/_paper/paper.txt >/dev/null && mv /tree/_paper/paper.pdf "
                         f"/tree/{pkg_rel}/{paper['folder']}.pdf && rm -rf /tree/_paper", timeout_s, log)
            if self.route == "baseline":
                return self._play_baseline(tree, role, period, timeout_s, log, envp)
            auditor = self.models.get("auditor", "")
            self._launch(tree, self.caps["call"], role,
                         envp + (f"AUDITOR_MODEL={auditor} bash /harness/r6_intake.sh" if auditor
                                 else "bash /harness/r6_intake.sh"), timeout_s, log)
            orch = self.models.get("coordinator", "")
            # The brake LOWERS every claude call's --max-budget-usd to the launcher's cap, so the coordinator
            # step must be launched at the orchestrator cap (2026-11-07: launched at the per-call cap, the
            # variant's coordinator saw a USD 2 budget and stopped before Phase 1). The auditors it spawns
            # carry their own --max-budget-usd from the skill, which this cap only bounds from above.
            self._launch(tree, max(self.caps["orchestrator"], self.caps["call"]), role,
                         envp + f"ORCH_MODEL={orch} bash /harness/r7_orchestrate.sh {self.caps['orchestrator']}",
                         timeout_s, log, child_cap=self.caps["call"])
            marker = tree / "AUDIT_DIR.txt"   # written by r6_intake.sh, a container path under /tree
            audit = (tree / marker.read_text(encoding="utf-8").strip().removeprefix("/tree/")
                     if marker.is_file() else tree / audit_rel)
            comment = final_comment(audit)
            if comment is None:
                stop = audit / "ORCHESTRATOR_STOP.md"
                # The work tree is deleted below, so a stopped run keeps its evidence in the raw response
                # (2026-11-07: a variant Phase 1 stopped on denied auditor commands; the denials were lost).
                self._raw = {"steps": log, "stop_evidence": stop_evidence(audit)}
                raise RuntimeError("the pipeline wrote no comment"
                                   + (f"; ORCHESTRATOR_STOP: {stop.read_text(encoding='utf-8')[:300]}" if stop.is_file() else ""))
            output = comment_to_output(comment)
            served = []
            run_json = audit / "run.json"
            if run_json.is_file():
                for inv in json.loads(run_json.read_text(encoding="utf-8")).get("invocations") or []:
                    served.append({"role": inv.get("role"), "status": inv.get("status"),
                                   "model": inv.get("observed_model") or inv.get("served_model") or inv.get("requested_model")})
            # The ledger run_in_pilot.sh mounts ($HOME/.sciencearena); I4R_LEDGER overrides it (tests).
            ledger = Path(os.environ.get("I4R_LEDGER") or Path.home() / ".sciencearena" / "anthropic_spend.jsonl")
            calls = ledger_calls(ledger, period, role)
            self._meta = {"comment_file": comment.name, "comment_is_final": comment.name == "REPORT_final.md",
                          "served_invocations": served, "ledger_calls": calls,
                          "api_usd_total": round(sum(c["usd"] for c in calls), 6) if calls else None,
                          "orchestrator_stop": (audit / "ORCHESTRATOR_STOP.md").is_file()}
            self._raw = {"comment_markdown": comment.read_text(encoding="utf-8"), "steps": log}
            return output
        finally:
            if self._raw is None:
                self._raw = {"steps": log}
            shutil.rmtree(base, ignore_errors=True)

    def _play_baseline(self, tree: Path, role: str, period: str, timeout_s: int, log: list,
                       envp: str = "") -> dict:
        model, effort = self.models["baseline"], self.effort.get("baseline", "xhigh")
        auditor = self.models.get("auditor", "")
        self._launch(tree, self.caps["call"], role,
                     envp + (f"AUDITOR_MODEL={auditor} " if auditor else "")
                     + f"BASELINE_MODEL={model} BASELINE_EFFORT={effort} bash /harness/r8_baseline.sh {self.caps['call']}",
                     timeout_s, log)
        marker = tree / "BASELINE_DIR.txt"   # written by r8_baseline.sh, a container path under /tree
        if not marker.is_file():
            raise RuntimeError("the baseline wrote no BASELINE_DIR.txt")
        out_dir = tree / marker.read_text(encoding="utf-8").strip().removeprefix("/tree/")
        findings = json.loads((out_dir / "findings.json").read_text(encoding="utf-8"))
        output = baseline_findings_to_output(findings)
        bl_audit = tree / "bl" / getattr(self, "_audit_rel", AUDIT_REL)
        snaps = sorted(x.name for x in (bl_audit / "phase1" / "snapshots").glob("*")) if bl_audit.is_dir() else []
        audit_id = None
        if (bl_audit / "run.json").is_file():
            audit_id = json.loads((bl_audit / "run.json").read_text(encoding="utf-8")).get("audit_id")
        ledger = Path(os.environ.get("I4R_LEDGER") or Path.home() / ".sciencearena" / "anthropic_spend.jsonl")
        calls = ledger_calls(ledger, period, role)
        self._meta = {"comment_file": "findings.json", "comment_is_final": True,
                      "baseline_schema_version": findings.get("schema_version"),
                      "snapshot_sha256": snaps[0] if len(snaps) == 1 else snaps, "audit_id": audit_id,
                      "ledger_calls": calls,
                      "api_usd_total": round(sum(c["usd"] for c in calls), 6) if calls else None}
        self._raw = {"findings_json": findings, "steps": log}
        return output

    def last_request_body(self) -> dict | None:
        return dict(self._body) if self._body else None

    def last_response_meta(self) -> dict | None:
        """The schema-v12 projection of the pipeline's meta (response_meta is additionalProperties: false).
        The whole meta -- comment file, served invocations, every ledger call, snapshot sha, audit id --
        is kept verbatim in the raw response under `pipeline_meta` (2026-11-07: the full dict was
        rejected by RunRecordWriter and a finished baseline answer was lost)."""
        if not self._meta:
            return None
        out = {"served_by": f"i4r-audit {self.route} pipeline, run by CORE (not an I4R audit)",
               "sampling": {"models": dict(self.models), "effort": dict(self.effort)}}
        if self._meta.get("api_usd_total") is not None:
            out["provider_reported_cost_usd"] = self._meta["api_usd_total"]
        return out

    def last_raw_response(self) -> object | None:
        if self._raw is None:
            return None
        return {**self._raw, "pipeline_meta": self._meta} if self._meta else self._raw


register_adapter_class("I4RPipelineAdapter", I4RPipelineAdapter)
