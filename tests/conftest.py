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

Teardown is a fail-fast completion barrier: every worker job must signal
completion within a short per-test budget (override with
AIRMESH_TEST_BARRIER_S).  The session teardown re-asserts the registry is
settled and removes the import-time sentinel history directory.
"""

from __future__ import annotations

import os
import runpy
import shutil
import tempfile
import time
from pathlib import Path

import pytest

# Establish the isolated history location before airmesh modules load.
# UNCONDITIONAL assignment: an inherited AIRMESH_HISTORY (even pointing at
# the production file) must never let api's import-time load_history()
# read or mutate real state during collection.
_SENTINEL_DIR = Path(tempfile.mkdtemp(prefix="airmesh-test-history-"))
os.environ["AIRMESH_HISTORY"] = str(_SENTINEL_DIR / "jobs.json")

from airmesh import runner  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "airmesh.py"

# Short per-test completion budget: a wedged worker fails the test quickly
# instead of hanging the whole session for a minute.
_HISTORY_BARRIER_S = float(os.environ.get("AIRMESH_TEST_BARRIER_S", "5"))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: real gmsh meshing (>1s)")


@pytest.fixture(scope="module")
def entry():
    """Fresh launcher entry namespace (runpy) for launcher tests."""
    return runpy.run_path(str(ENTRY), {"__name__": "airmesh_entry"})


def _incomplete_jobs():
    return [jid for jid, job in list(runner.JOBS.items())
            if not runner.worker_is_complete(job)]


@pytest.fixture(autouse=True)
def _isolated_history(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "HISTORY", tmp_path / "runs" / "jobs.json")
    snapshot = dict(runner.JOBS)
    yield
    # Fail-fast completion barrier: wait only a short bounded time for
    # worker completion events signalled after final persistence/cleanup.
    deadline = time.monotonic() + _HISTORY_BARRIER_S
    incomplete = _incomplete_jobs()
    while incomplete and time.monotonic() < deadline:
        time.sleep(0.02)
        incomplete = _incomplete_jobs()
    runner.JOBS.clear()
    runner.JOBS.update(snapshot)
    if incomplete:
        raise AssertionError(
            f"worker completion barrier timed out after {_HISTORY_BARRIER_S:.1f}s; "
            f"incomplete jobs: {incomplete}")


@pytest.fixture(scope="session", autouse=True)
def _launcher_paths_sentinel(tmp_path_factory):
    """Session sentinel: record production launcher paths before tests run;
    on teardown assert nothing there was created/modified and the import-time
    sentinel history directory was cleaned up."""
    watched = [ROOT / "runs" / "instances", ROOT / "runs" / "airmesh.pid",
               ROOT / "logs" / "airmesh.log"]
    before = {str(p): (p.stat().st_mtime_ns if p.exists() else None) for p in watched}
    yield
    after = {str(p): (p.stat().st_mtime_ns if p.exists() else None) for p in watched}
    assert before == after, "a launcher test touched production launcher paths"
    # Session teardown assertion: no worker may be left unsettled, and the
    # import-time sentinel temp directory must be removed.
    incomplete = _incomplete_jobs()
    assert not incomplete, f"settled session teardown left workers: {incomplete}"
    shutil.rmtree(_SENTINEL_DIR, ignore_errors=True)
    assert not _SENTINEL_DIR.exists(), f"sentinel history dir still exists: {_SENTINEL_DIR}"


def pytest_sessionfinish(session, exitstatus):
    # Defensive cleanup even when collection failed before fixture setup.
    shutil.rmtree(_SENTINEL_DIR, ignore_errors=True)
