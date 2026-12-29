"""Safety and wiring tests for the local "Open in Gmsh" action."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from airmesh import api, gmsh_open, runner

LOCAL = "http://127.0.0.1:8090"
STATIC = Path(__file__).resolve().parent.parent / "static"


def test_gmsh_button_sits_between_generate_mesh_and_run_sweep() -> None:
    """Layout contract: Generate mesh / Open in Gmsh / Run sweep, in that order."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    run = html.index('id="run"')
    open_gmsh = html.index('id="openGmsh"')
    sweep = html.index('id="sweep"')
    assert run < open_gmsh < sweep
    # the standalone wiring must not be folded back into app.js
    assert html.index("/static/open-gmsh.js") > html.index("/static/app.js")


@pytest.fixture()
def client(tmp_path: Path, monkeypatch):
    root = tmp_path / "out"
    root.mkdir()
    msh = root / "wing.msh"
    msh.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")

    done = runner.Job(id="meshdone", kind="mesh", status="done")
    done.outdir, done.base = root, "wing"
    done.result = {"msh": str(msh)}
    done.artifacts = {"msh": str(msh)}

    running = runner.Job(id="meshrun", kind="mesh", status="running")
    running.outdir = root
    running.result = {"msh": str(msh)}

    batch = runner.Job(id="batchdone", kind="batch", status="done")
    batch.outdir = root
    batch.result = {"manifest": str(root / "manifest.csv"), "cases": [{"msh": str(msh)}]}

    # a result path pointing outside this job's output folder
    sibling = tmp_path / "out2"
    sibling.mkdir()
    leak = sibling / "leak.msh"
    leak.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
    escape = runner.Job(id="meshescape", kind="mesh", status="done")
    escape.outdir = root
    escape.result = {"msh": str(leak)}
    escape.artifacts = {"msh": str(leak)}

    for job in (done, running, batch, escape):
        runner.JOBS[job.id] = job

    calls = []

    def fake_launch(path):
        calls.append(Path(path))
        return {"method": "python-api", "pid": 4242}

    monkeypatch.setattr(api.gmsh_open, "launch", fake_launch)
    monkeypatch.setattr(api, "_LAST_OPEN", {})
    c = TestClient(api.app, base_url=LOCAL)
    c.calls = calls
    yield c
    for job in (done, running, batch, escape):
        runner.JOBS.pop(job.id, None)


def test_done_job_opens_its_server_artifact(client):
    r = client.post("/api/open-gmsh/meshdone")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "job": "meshdone", "artifact": "wing.msh",
                        "launcher": "python-api"}
    assert len(client.calls) == 1
    assert client.calls[0] == (Path(runner.JOBS["meshdone"].outdir) / "wing.msh").resolve()


def test_running_job_is_refused(client):
    r = client.post("/api/open-gmsh/meshrun")
    assert r.status_code == 409
    assert client.calls == []


def test_batch_job_is_refused(client):
    """A sweep result contains per-case meshes, but only a finished mesh job opens."""
    r = client.post("/api/open-gmsh/batchdone")
    assert r.status_code == 409
    assert client.calls == []


def test_artifact_outside_outdir_is_refused(client):
    r = client.post("/api/open-gmsh/meshescape")
    assert r.status_code == 404
    assert client.calls == []


def test_client_cannot_choose_a_path(client):
    r = client.post("/api/open-gmsh/meshdone", json={"path": r"C:\Windows\notepad.exe"})
    assert r.status_code == 200
    assert client.calls[0].name == "wing.msh"


def test_unknown_job_is_404(client):
    assert client.post("/api/open-gmsh/nope").status_code == 404


def test_get_is_not_allowed(client):
    assert client.get("/api/open-gmsh/meshdone").status_code == 405


def test_foreign_host_is_refused(client):
    r = client.post("/api/open-gmsh/meshdone", headers={"host": "evil.example:8090"})
    assert r.status_code == 403
    assert client.calls == []


def test_foreign_origin_is_refused(client):
    r = client.post("/api/open-gmsh/meshdone", headers={"origin": "http://evil.example"})
    assert r.status_code == 403
    assert client.calls == []


def test_null_origin_is_refused(client):
    r = client.post("/api/open-gmsh/meshdone", headers={"origin": "null"})
    assert r.status_code == 403


def test_cross_site_fetch_is_refused(client):
    r = client.post("/api/open-gmsh/meshdone", headers={"sec-fetch-site": "cross-site"})
    assert r.status_code == 403


def test_local_origin_is_accepted(client):
    r = client.post("/api/open-gmsh/meshdone",
                    headers={"origin": "http://127.0.0.1:8090"})
    assert r.status_code == 200


def test_origin_port_must_match(client):
    r = client.post("/api/open-gmsh/meshdone",
                    headers={"origin": "http://127.0.0.1:9999"})
    assert r.status_code == 403


def test_malformed_origin_is_refused(client):
    r = client.post("/api/open-gmsh/meshdone",
                    headers={"origin": "http://127.0.0.1:bad"})
    assert r.status_code == 403


def test_second_click_is_rate_limited(client):
    assert client.post("/api/open-gmsh/meshdone").status_code == 200
    assert client.post("/api/open-gmsh/meshdone").status_code == 429
    assert len(client.calls) == 1


@pytest.mark.parametrize("host", ["127.0.0.9:8090", "localhost:8090", "[::1]:8090",
                                  "127.0.0.1"])
def test_loopback_hosts_accepted(host):
    assert api._loopback_host(host)


@pytest.mark.parametrize("host", ["evil.example:8090", "localhost.evil.example",
                                  "10.0.0.5:8090", "", None])
def test_non_loopback_hosts_rejected(host):
    assert not api._loopback_host(host)


def test_launch_falls_back_to_detached_python_api(tmp_path, monkeypatch):
    msh = tmp_path / "wing.msh"
    msh.write_text("x")
    seen = {}

    class Dummy:
        pid = 4321

        def poll(self):
            return None          # the GUI stays up

    def fake_popen(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return Dummy()

    monkeypatch.setattr(gmsh_open, "find_native_gmsh", lambda: None)
    monkeypatch.setattr(gmsh_open, "python_with_gmsh", lambda: r"C:\Python312\python.exe")
    monkeypatch.setattr(gmsh_open.subprocess, "Popen", fake_popen)

    info = gmsh_open.launch(msh, settle_s=0.0)
    assert info["method"] == "python-api" and info["pid"] == 4321
    assert info["alive"] is True and info["log"].endswith("gmsh-open.log")
    assert seen["cmd"][0] == r"C:\Python312\python.exe"
    assert seen["cmd"][-2:] == ["--gui", str(msh.resolve())]
    assert seen["kw"]["shell"] is False
    assert seen["kw"]["close_fds"] is True
    if os.name == "nt":
        assert seen["kw"]["creationflags"] & gmsh_open.subprocess.DETACHED_PROCESS


def test_launch_uses_native_exe_when_present(tmp_path, monkeypatch):
    msh = tmp_path / "wing.msh"
    msh.write_text("x")
    seen = {}

    class Dummy:
        pid = 7

        def poll(self):
            return None          # the GUI stays up

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        return Dummy()

    monkeypatch.setattr(gmsh_open, "find_native_gmsh", lambda: r"C:\Gmsh\gmsh.exe")
    monkeypatch.setattr(gmsh_open.subprocess, "Popen", fake_popen)

    assert gmsh_open.launch(msh)["method"] == "native"
    assert seen["cmd"] == [r"C:\Gmsh\gmsh.exe", str(msh.resolve())]


def test_launch_rejects_non_msh_and_missing(tmp_path):
    txt = tmp_path / "notes.txt"
    txt.write_text("x")
    with pytest.raises(ValueError):
        gmsh_open.launch(txt)
    with pytest.raises(FileNotFoundError):
        gmsh_open.launch(tmp_path / "missing.msh")
