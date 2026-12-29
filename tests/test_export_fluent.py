"""Legacy API on-demand Fluent export and low-level mesher behavior."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from airmesh import api, mesher, runner
from helpers import sharp_section

LOCAL = "http://127.0.0.1:8090"
STATIC = Path(__file__).resolve().parent.parent / "static"





def test_ui_offers_one_run_path_per_job_kind() -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    gmsh = html.index('id="openGmsh"')
    sweep = html.index('id="sweep"')
    assert gmsh < sweep
    assert 'id="exportFluent"' not in html
    assert 'id="sweepFluent"' not in html


@pytest.mark.slow
def test_a_normal_build_does_not_write_a_fluent_copy(tmp_path):
    out = tmp_path / "plain.msh"
    p = mesher.MeshParams(topology="quadrilateral", dy1_mm=0.01, layers=8, growth=1.2,
                          cgrid_wake_columns=6)
    result = mesher.build_and_write([sharp_section()], p, out)
    assert result.metrics["inverted"] == 0
    assert out.is_file()
    assert not out.with_name("plain_fluent.msh").exists()
    assert not result.metrics.get("fluent_msh")


@pytest.fixture()
def job(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    msh = out / "wing.msh"
    p = mesher.MeshParams(topology="quadrilateral", dy1_mm=0.01, layers=8, growth=1.2,
                          cgrid_wake_columns=6)
    mesher.build_and_write([sharp_section()], p, msh)
    done = runner.Job(id="fluentdone", kind="mesh", status="done")
    done.outdir, done.base = out, "wing"
    done.result = {"msh": str(msh)}
    done.artifacts = {"msh": str(msh)}          # registry is the export source
    running = runner.Job(id="fluentrun", kind="mesh", status="running")
    running.outdir = out
    running.result = {"msh": str(msh)}
    batch = runner.Job(id="fluentbatch", kind="batch", status="done")
    batch.outdir = out
    batch.result = {"cases": [{"msh": str(msh)}]}
    for j in (done, running, batch):
        runner.JOBS[j.id] = j
    c = TestClient(api.app, base_url=LOCAL)
    c.msh = msh
    yield c
    for j in (done, running, batch):
        runner.JOBS.pop(j.id, None)


@pytest.mark.slow
def test_export_writes_the_fluent_file_for_a_done_job(job):
    r = job.post("/api/export-fluent/fluentdone")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["artifact"].startswith("wing_fluent")
    # registered copy is job-owned under .jobs/<jid>/; shared operator name beside it
    target = job.msh.with_name("wing_fluent.msh")
    assert target.is_file()
    text = target.read_text(encoding="ascii")
    assert text.startswith('(0 "airmesh')
    assert "(45 (2 fluid fluid)())" in text
    assert body["cached"] is False
    owned = Path(runner.JOBS["fluentdone"].result["fluent_msh"])
    assert owned.is_relative_to(job.msh.parent / ".jobs" / "fluentdone")
    assert owned.is_file() and owned.read_bytes() == target.read_bytes()
    again = job.post("/api/export-fluent/fluentdone").json()
    assert again["cached"] is True


@pytest.mark.slow
def test_running_and_batch_jobs_are_refused(job):
    assert job.post("/api/export-fluent/fluentrun").status_code == 409
    assert job.post("/api/export-fluent/fluentbatch").status_code == 409
    assert job.post("/api/export-fluent/nosuchjob").status_code == 404


@pytest.mark.slow
def test_foreign_origin_is_refused(job):
    r = job.post("/api/export-fluent/fluentdone", headers={"origin": "https://evil.example"})
    assert r.status_code == 403


def test_payload_topology_alias_and_msh_version_defaults():
    payload = {"mesh": {"topology": "quad"}, "sizing": {"growth": 1.2, "layers": 16}}
    p = runner.mesh_params(payload, .0077)
    assert (p.topology, p.msh_version) == ("quadrilateral", "2.2")
    assert runner.mesh_params({"mesh": {}, "sizing": {}}, .01).topology == "quadrilateral"
    poly = {"mesh": {"topology": "polyhedral"}, "sizing": {"growth": 1.2, "layers": 16}}
    p = runner.mesh_params(poly, .0077)
    assert (p.topology, p.msh_version) == ("polyhedral", "4.2")
    p.validate()
    bad = runner.mesh_params({**poly, "mesh": {**poly["mesh"], "msh_version": "4.1"}}, .0077)
    with pytest.raises(ValueError, match="allowlisted"):
        bad.validate()
    wrong = runner.mesh_params({**poly, "mesh": {**poly["mesh"], "msh_version": "2.2"}}, .0077)
    with pytest.raises(ValueError, match="polyhedral writes MSH 4.2"):
        wrong.validate()
    with pytest.raises(ValueError, match="removed in 5.0"):
        runner.mesh_params({"mesh": {"topology": "cgrid_blocks"}}, .01)
