"""The artifact buttons must survive a restart, and a dead Gmsh launch must say so."""

import json
from pathlib import Path

import pytest

from airmesh import gmsh_open, runner


@pytest.fixture()
def history(tmp_path, monkeypatch):
    path = tmp_path / "runs" / "jobs.json"
    monkeypatch.setattr(runner, "HISTORY", path)
    monkeypatch.setattr(runner, "JOBS", {})
    outdir = tmp_path / "output"
    outdir.mkdir()
    msh = outdir / "case.msh"
    msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n", encoding="utf-8")
    return path, outdir, msh


def _job(outdir: Path, msh: Path) -> runner.Job:
    job = runner.Job(id="abc123def456", kind="mesh", status="done", outdir=outdir, base="case")
    job.result = {"msh": str(msh), "quads": 12}
    return job


def test_a_finished_job_is_restored_after_a_restart(history):
    _, outdir, msh = history
    runner._persist(_job(outdir, msh))

    runner.JOBS.clear()          # simulate the server process being restarted
    assert runner.load_history() == 1

    job = runner.JOBS["abc123def456"]
    assert job.status == "done"
    assert job.outdir == outdir
    assert Path(job.result["msh"]) == msh
    assert job.result["quads"] == 12


def test_history_skips_entries_whose_output_folder_is_gone(history):
    path, outdir, msh = history
    runner._persist(_job(outdir, msh))
    outdir.rename(outdir.with_name("moved"))

    runner.JOBS.clear()
    assert runner.load_history() == 0


def test_a_live_job_wins_over_its_history_row(history):
    _, outdir, msh = history
    runner._persist(_job(outdir, msh))
    live = runner.Job(id="abc123def456", kind="mesh", status="running", outdir=outdir)
    runner.JOBS["abc123def456"] = live

    assert runner.load_history() == 0
    assert runner.JOBS["abc123def456"].status == "running"


def test_history_survives_a_corrupt_file(history):
    path, _, _ = history
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    runner.JOBS.clear()
    assert runner.load_history() == 0


def test_launch_reports_a_gui_that_died_immediately(tmp_path, monkeypatch):
    msh = tmp_path / "case.msh"
    msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n", encoding="utf-8")
    log = tmp_path / "gmsh.log"

    class Dead:
        pid = 4321

        def poll(self):
            return 3

    def fake_spawn(cmd, cwd, log_path):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("ImportError: no module named gmsh.fltk", encoding="utf-8")
        return Dead()

    monkeypatch.setattr(gmsh_open, "_spawn", fake_spawn)
    monkeypatch.setattr(gmsh_open, "log_path", lambda: log)
    with pytest.raises(RuntimeError) as excinfo:
        gmsh_open.launch(msh, settle_s=0.0)
    assert "code 3" in str(excinfo.value)
    assert "gmsh.fltk" in str(excinfo.value)


def test_launch_accepts_a_gui_that_stays_up(tmp_path, monkeypatch):
    msh = tmp_path / "case.msh"
    msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n", encoding="utf-8")

    class Alive:
        pid = 99

        def poll(self):
            return None

    monkeypatch.setattr(gmsh_open, "_spawn", lambda cmd, cwd, log: Alive())
    monkeypatch.setattr(gmsh_open, "log_path", lambda: tmp_path / "gmsh.log")
    info = gmsh_open.launch(msh, settle_s=0.0)
    assert info["pid"] == 99 and info["alive"] is True
