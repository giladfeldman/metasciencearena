"""Worker-pool sizing that respects loadq's granted width (d-e99b8c).

Mechanism: a tool with a fixed default pool (6, 3) ignores how many CPU tokens loadq actually granted the job, so on a
busy machine it oversubscribes free RAM and CPU (loadq Phase 1 worker-pool sweep, 2026-11-16). loadq tells a command its
width in LOADQ_WIDTH; a pool is `min(its own default, LOADQ_WIDTH)` when that is set, and its own default when it is
not (a human running the tool by hand). An explicit --jobs/--workers on the command line still wins.
"""
from __future__ import annotations

import os


def default_workers(fallback: int, environ: dict | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = str(env.get("LOADQ_WIDTH", "")).strip()
    if raw.isdigit() and int(raw) >= 1:
        return max(1, min(fallback, int(raw)))
    return max(1, fallback)
