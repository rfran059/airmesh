"""Shared pytest fixtures.

History isolation has two layers, both load-bearing:
1. This module sets AIRMESH_HISTORY in os.environ BEFORE any test module
   imports airmesh.api (pytest imports conftest first; api.py calls
   runner.load_history() at import time, so the env override must already
   be in place then — an autouse fixture alone would be too late).
2. The autouse fixture redirects runner.HISTORY per-test into tmp_path and
   snapshots/restores runner.JOBS, so tests that clear or mutate the global
   registry cannot leak state (or production jobs) across tests.

Without (1), collection itself read the PRODUCTION runs/jobs.json into
runner.JOBS and could restore/quarantine real user jobs as a side effect.
"""

import os
import tempfile
from pathlib import Path

# Establish the isolated history location before airmesh modules load.
# UNCONDITIONAL assignment: an inherited AIRMESH_HISTORY (even pointing at
# the production file) must never let api's import-time load_history()
# read or mutate real state during collection.
_SENTINEL_DIR = Path(tempfile.mkdtemp(prefix="airmesh-test-history-"))
os.environ["AIRMESH_HISTORY"] = str(_SENTINEL_DIR / "jobs.json")

import pytest  # noqa: E402

from airmesh import runner  # noqa: E402


def pytest_configure(config):
    # Registered here (not only in tests/pytest.ini) so plain `pytest` from the
    # repo root works after the config moved next to the tests.
    config.addinivalue_line("markers", "slow: real gmsh meshing (>1s)")


@pytest.fixture(autouse=True)
def _isolated_history(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "HISTORY", tmp_path / "runs" / "jobs.json")
    snapshot = dict(runner.JOBS)
    yield
    # Completion barrier (r34): wait for actual worker completion events
    # signalled after final persistence/cleanup. Fail teardown on timeout.
    import time as _time
    _deadline = _time.time() + 60
    _incomplete = []
    while _time.time() < _deadline:
        _incomplete = [jid for jid, job in list(runner.JOBS.items())
                       if not runner.worker_is_complete(job)]
        if not _incomplete:
            break
        _time.sleep(0.05)
    else:
        raise AssertionError(
            f"worker completion barrier timed out; incomplete jobs: {_incomplete}")
    runner.JOBS.clear()
    runner.JOBS.update(snapshot)


@pytest.fixture(scope="session", autouse=True)
def _launcher_paths_sentinel(tmp_path_factory):
    """Session sentinel: record the production launcher paths' state before
    any test runs; a later test asserts nothing there was created/modified.
    (The per-test fnmatch on runpy-loaded globals happens inside the
    launcher tests themselves, which stub RECORDS_DIR/PID_PATH/LOG_PATH.)"""
    base = Path(__file__).resolve().parents[1]
    watched = [base / "runs" / "instances", base / "runs" / "airmesh.pid",
               base / "logs" / "airmesh.log"]
    before = {str(p): (p.stat().st_mtime_ns if p.exists() else None) for p in watched}
    yield
    after = {str(p): (p.stat().st_mtime_ns if p.exists() else None) for p in watched}
    assert before == after, "a launcher test touched production launcher paths"

