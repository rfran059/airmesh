"""Security/robustness regressions: artifact paths and job-state snapshots."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from airmesh import api, runner


@pytest.fixture()
def client(tmp_path: Path):
    outdir = tmp_path / "out"
    outdir.mkdir()
    (outdir / "ok.txt").write_text("x")
    # sibling directory sharing the outdir's name prefix — the exact shape a
    # string-prefix containment check lets through
    sibling = tmp_path / "out2"
    sibling.mkdir()
    (sibling / "leak.txt").write_text("TOPSECRET")
    job = runner.Job(id="testjob", kind="mesh")
    job.outdir = outdir
    job.result = {}
    # The API serves only registered artifacts; publish the one the tests fetch.
    job.artifacts = {"ok.txt": str(outdir / "ok.txt")}
    runner.JOBS["testjob"] = job
    yield TestClient(api.app)
    runner.JOBS.pop("testjob", None)


def test_artifact_inside_outdir_is_served(client):
    r = client.get("/api/file/testjob/ok.txt")
    assert r.status_code == 200
    assert r.text == "x"


def test_unregistered_file_on_disk_is_not_served(client, tmp_path):
    """A file that exists under outdir but was never published is a 404.

    The registry, not the folder tree, is the authorization boundary.
    """
    (runner.JOBS["testjob"].outdir / "stray.txt").write_text("hidden")
    assert client.get("/api/file/testjob/stray.txt").status_code == 404


def test_get_file_rejects_prefix_sibling(client):
    """out2/leak.txt shares the 'out' prefix; the containment check must refuse it.

    Called directly: HTTP routing normalises "..", so a request-level test would
    never reach this code path and would pass even with the bug present.
    """
    with pytest.raises(HTTPException) as ei:
        api.get_file("testjob", "../out2/leak.txt")
    assert ei.value.status_code == 404


def test_two_uploads_with_the_same_basename_do_not_overwrite(tmp_path):
    """A duplicate basename in one request must not clobber the first file."""
    batch = tmp_path / "batch"
    batch.mkdir()
    one, display1 = api._store_upload(batch, "wing.dat", b"first")
    two, display2 = api._store_upload(batch, "wing.dat", b"second")
    assert display1 == display2 == "wing.dat"      # display name preserved
    assert one != two
    assert one.read_bytes() == b"first"
    assert two.read_bytes() == b"second"


def test_snapshot_is_a_plain_dict(client):
    j = runner.JOBS["testjob"]
    j.say("hello", 0.5)
    snap = j.snapshot()
    assert snap["message"] == "hello" and snap["progress"] == 0.5
    assert snap["log"][-1] == "hello"
    r = client.get("/api/jobs/testjob")
    assert r.status_code == 200 and r.json()["status"] == j.status
