"""RDockerCliAdapter -- an R adapter script run inside a PINNED R image instead of the host R.

WHY. RCliAdapter runs the host's Rscript, so the tool version is whatever the host has installed
(metacheck 0.4.0 here) and a missing undeclared dependency -- stringi, which metacheck's
code_read() needs -- turns reproducibility_check into a false green (debt d-2a80f2). This class
runs the same script with the same JSON-on-stdin contract inside a named image
(`r_docker_image`, e.g. msa-metacheck:2cc8f9b-stringi from pilots/i4r/docker/metacheck/Dockerfile):

  * `docker run --rm -i --network none`, the script mounted read-only, nothing else mounted;
  * prepare() REFUSES when the image is absent or when `library(<pkg>)` fails inside it for any
    package in `r_required_packages` (stringi for metacheck);
  * the tool version is read from the image (packageVersion), so the runner's version-drift check
    compares the registry label with what the image really holds;
  * last_request_body() names the image and its id, so call_config records which build ran.

It is a host exemption in framework/container.py (its own pinned image, not the runner image).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from framework.player_adapter import RCliAdapter, register_adapter_class

REPO_ROOT = Path(__file__).resolve().parents[2]
_MOUNT = "/msa-adapter"


class RDockerCliAdapter(RCliAdapter):
    def __init__(self, *args, r_docker_image: str, r_required_packages: list | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if not (r_docker_image or "").strip():
            raise ValueError("r_docker_image must name an image")
        self.image = r_docker_image.strip()
        self.required = [str(p) for p in (r_required_packages or [])]
        self._image_id: str | None = None
        self._body: dict | None = None
        self.docker: list[str] = ["docker"]   # a list so tests can substitute a fake

    def _script_host(self) -> Path:
        p = Path(self.r_script)
        return p if p.is_absolute() else REPO_ROOT / p

    def _argv(self, *r_args: str) -> list[str]:
        host = self._script_host()
        return [*self.docker, "run", "--rm", "-i", "--network", "none",
                "-v", f"{host.parent}:{_MOUNT}:ro", self.image, "Rscript", *r_args]

    def _in_image(self, expr: str, timeout: int = 120) -> subprocess.CompletedProcess:
        return subprocess.run(self._argv("--vanilla", "-e", expr), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout, check=False)

    def prepare(self) -> None:
        cp = subprocess.run([*self.docker, "image", "inspect", "--format", "{{.Id}}", self.image],
                            capture_output=True, text=True, check=False)
        if cp.returncode != 0:
            raise RuntimeError(f"{self.player_id}: docker image {self.image} is not present: {cp.stderr.strip()[-200:]}")
        self._image_id = cp.stdout.strip()
        for pkg in self.required:
            probe = self._in_image(f"suppressPackageStartupMessages(library({pkg})); cat('ok')")
            if probe.returncode != 0 or "ok" not in probe.stdout:
                raise RuntimeError(f"{self.player_id}: library({pkg}) fails in {self.image}; refusing to run. "
                                   f"{probe.stderr.strip()[-300:]}")

    def resolved_tool_version(self) -> str | None:
        from players.adapters._tool_version import r_adapter_package
        pkg = r_adapter_package(self._script_host())
        if not pkg:
            return None
        try:
            cp = self._in_image(f'cat(as.character(utils::packageVersion("{pkg}")))', timeout=120)
        except Exception:
            return None
        v = cp.stdout.strip()
        return f"{pkg}-{v}" if cp.returncode == 0 and v else None

    def play_task(self, envelope: dict, *, timeout_s: int) -> dict:
        if self._image_id is None:
            self.prepare()
        self._body = {"api": "r-docker", "image": self.image, "image_id": self._image_id,
                      "network": "none", "script": Path(self.r_script).name,
                      "required_packages": self.required}
        proc = subprocess.run(self._argv(f"{_MOUNT}/{self._script_host().name}"), input=json.dumps(envelope),
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout_s, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"{Path(self.r_script).name} in {self.image} exited {proc.returncode}: "
                               f"{proc.stderr.strip()[-500:]}")
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"{Path(self.r_script).name} produced invalid JSON: {e}; raw: {proc.stdout[:300]}")

    def last_request_body(self) -> dict | None:
        return dict(self._body) if self._body else None


register_adapter_class("RDockerCliAdapter", RDockerCliAdapter)
