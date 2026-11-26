"""Root pytest configuration of the public repository.

Published as `conftest.py` from the private repository's
`publish_templates/public_conftest.py` (framework.publish.MIRROR_RENAMES); edit it there.

Schema v12 run records store their environment and call settings content-addressed under
`run_env/`, and the CLI call recorder appends a call ledger. A test must never write either
into the checkout, and no test may read what an earlier test stored there: every test gets
its own temporary store. (The private repository's root conftest does the same and also
turns a corpus-absent gold error into a skip; that half needs private modules and is not
published.)
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _run_env_store_in_tmp(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("SCIENCEARENA_RUN_ENV_DIR", str(tmp_path_factory.mktemp("run_env")))
    monkeypatch.setenv("SCIENCEARENA_CALL_CUSTODY_DIR", str(tmp_path_factory.mktemp("call_custody")))
