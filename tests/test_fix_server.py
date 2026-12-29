"""Regressions for the entry/server hardening fixes.

Covers: wrapper sys.path, /api/fs local + read-only, streaming uploads with a
size cap and pruning, health stale set, launcher hand-off liveness + pid
write-back, shared Win32 prototypes, bounded cross-process locks, retired
sizemap, elements/outline validation, upload path hygiene, artifact
authorization for preview/open-gmsh, fluent_cli boundary parsing, SID/ACL
caching and gmsh_open non-blocking launch/rotation.
"""

from __future__ import annotations

import ctypes
import json
import os
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from airmesh import _winsec, api, fluent_cli, gmsh_open, runner

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "airmesh.py"
PYW = ROOT / "desktop" / "airmesh.pyw"
LOCAL = {"host": "127.0.0.1:8090"}


@pytest.fixture(scope="module")
def entry():
    return runpy.run_path(str(ENTRY), {"__name__": "airmesh_entry_fix"})


def _g(entry, fn_name):
    """Real module globals of a launcher function (runpy returns a copy)."""
    return entry[fn_name].__globals__


@pytest.fixture()
def client():
    c = TestClient(api.app, base_url="http://127.0.0.1:8090")
    return c


def _wing(path: Path, chord: float = 100.0, n: int = 60) -> Path:
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    upper = np.column_stack([x, yt])
    lower = np.column_stack([x[::-1], -yt[::-1]])
    pts = np.vstack([upper, lower[1:]]) * chord
    pts = np.vstack([pts[-1], pts[:-1]])
    path.write_text("\n".join(f"{p[0]:.6f} {p[1]:.6f}" for p in pts),
                    encoding="utf-8")
    return path


# ---------------------------------------------------------------- (1) wrapper
def test_wrapper_prepends_entry_dir_and_drops_desktop_dir(tmp_path):
    """The .pyw wrapper must run airmesh.py as if it were the script: entry
    dir first on sys.path, desktop/ gone, CLI flags preserved."""
    from importlib.machinery import SourceFileLoader
    from importlib.util import module_from_spec, spec_from_loader

    root = tmp_path / "repo"
    (root / "desktop").mkdir(parents=True)
    pyw = root / "desktop" / "airmesh.pyw"
    pyw.write_text(PYW.read_text(encoding="utf-8"), encoding="utf-8")
    probe = root / "airmesh.py"
    probe.write_text(
        "import json, sys\n"
        f"open({str(tmp_path / 'seen.json')!r}, 'w', encoding='utf-8').write("
        "json.dumps({'path': list(sys.path), 'argv': list(sys.argv)}))\n",
        encoding="utf-8")

    loader = SourceFileLoader("airmesh_pyw_fix", str(pyw))
    spec = spec_from_loader("airmesh_pyw_fix", loader)
    mod = module_from_spec(spec)
    loader.exec_module(mod)

    sentinel_before = list(sys.path)
    old_argv = list(sys.argv)
    desktop = str(pyw.parent)
    sys.path.insert(0, desktop)
    sys.argv[:] = [str(pyw), "--foreground", "--host", "127.0.0.1",
                   "--port", "8099", "--reload"]
    try:
        assert mod._run() == 0
        assert sys.argv[1:] == ["--foreground", "--host", "127.0.0.1",
                                "--port", "8099", "--reload"]
    finally:
        sys.argv[:] = old_argv
        sys.path[:] = sentinel_before

    seen = json.loads((tmp_path / "seen.json").read_text(encoding="utf-8"))
    assert os.path.normcase(seen["path"][0]) == os.path.normcase(str(root))
    assert all(os.path.normcase(p) != os.path.normcase(desktop)
               for p in seen["path"])
    assert seen["argv"][1:] == ["--foreground", "--host", "127.0.0.1",
                                "--port", "8099", "--reload"]
    # sys.path is restored after the wrapper returns (test process hygiene).
    assert sys.path == sentinel_before


# ---------------------------------------------------------------- (2) /api/fs
def test_fs_requires_loopback_host():
    plain = TestClient(api.app)                      # Host: testserver
    assert plain.get("/api/fs").status_code == 403


@pytest.mark.parametrize("bad", [r"\\server\share", r"\\?\C:\Windows",
                                 r"\\.\PhysicalDrive0", "//server/share",
                                 "C:/NUL", "C:/Windows/CON"])
def test_fs_rejects_unc_and_device_paths(client, bad):
    r = client.get("/api/fs", params={"path": bad})
    assert r.status_code == 400


def test_fs_get_is_read_only_no_creation_no_probe(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api._output, "ensure_root",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("GET must not ensure_root")))
    monkeypatch.setattr(api.tempfile, "mkstemp",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("GET must not probe with mkstemp")))
    r = client.get("/api/fs")
    assert r.status_code == 200
    body = r.json()
    assert body["default_output_available"] is True
    assert not (tmp_path / "output").exists()


# ------------------------------------------------------- (3) upload streaming
def test_upload_requires_loopback_host():
    plain = TestClient(api.app)
    r = plain.post("/api/upload", files={"files": ("a.txt", b"x", "text/plain")})
    assert r.status_code == 403
    r = plain.post("/api/upload-outline",
                   files={"file": ("a.txt", b"x", "text/plain")})
    assert r.status_code == 403


def _uploads_root(monkeypatch, tmp_path):
    runs = tmp_path / "runs"
    uploads = runs / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(api, "RUNS", runs)
    monkeypatch.setattr(api, "UPLOADS", uploads)
    return runs, uploads


def test_upload_size_cap_is_413_and_removes_batch(client, tmp_path, monkeypatch):
    runs, uploads = _uploads_root(monkeypatch, tmp_path)
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 32)
    big = b"0 " * 64
    r = client.post("/api/upload", files={"files": ("big.txt", big, "text/plain")})
    assert r.status_code == 413
    assert list(uploads.iterdir()) == []


def test_upload_parse_failure_removes_batch(client, tmp_path, monkeypatch):
    runs, uploads = _uploads_root(monkeypatch, tmp_path)
    r = client.post("/api/upload",
                    files={"files": ("bad.txt", b"not coordinates\n", "text/plain")})
    assert r.status_code == 400
    assert list(uploads.iterdir()) == []


def test_upload_returns_relative_path(client, tmp_path, monkeypatch):
    runs, uploads = _uploads_root(monkeypatch, tmp_path)
    wing = _wing(tmp_path / "wing.txt")
    r = client.post("/api/upload",
                    files={"files": ("wing.txt", wing.read_bytes(), "text/plain")})
    assert r.status_code == 200, r.text
    p = r.json()["files"][0]["path"]
    assert not os.path.isabs(p)
    assert p.startswith("uploads/") and p.endswith("wing.txt")
    assert (runs / p).is_file()


def test_post_placement_preview_resolves_relative_upload_path(client, tmp_path,
                                                              monkeypatch):
    runs, uploads = _uploads_root(monkeypatch, tmp_path)
    wing = _wing(tmp_path / "wing.txt")
    up = client.post("/api/upload",
                     files={"files": ("wing.txt", wing.read_bytes(), "text/plain")})
    assert up.status_code == 200, up.text
    rel = up.json()["files"][0]["path"]
    r = client.post("/api/placement-preview", json={
        "elements": [{"path": rel, "name": "wing", "chord_mm": 100.0,
                      "n_per_surface": 40}]})
    assert r.status_code == 200, r.text


def test_upload_outline_returns_relative_path(client, tmp_path, monkeypatch):
    runs, uploads = _uploads_root(monkeypatch, tmp_path)
    wing = _wing(tmp_path / "ref.txt")
    r = client.post("/api/upload-outline",
                    files={"file": ("ref.txt", wing.read_bytes(), "text/plain")})
    assert r.status_code == 200, r.text
    p = r.json()["path"]
    assert not os.path.isabs(p) and p.startswith("uploads/")


def test_prune_uploads_removes_stale_batches_only(monkeypatch, tmp_path):
    runs, uploads = _uploads_root(monkeypatch, tmp_path)
    old = uploads / "oldbatch"
    fresh = uploads / "freshbatch"
    old.mkdir()
    fresh.mkdir()
    (old / "a.txt").write_text("x")
    stale = time.time() - api.UPLOAD_MAX_AGE_S - 600
    os.utime(old, (stale, stale))
    removed = api._prune_uploads()
    assert removed == 1
    assert not old.exists() and fresh.exists()


# ---------------------------------------------------------------- (4) health
def test_health_stale_includes_static_and_root_entry(monkeypatch):
    monkeypatch.setattr(api, "STARTED", 0.0)
    req = SimpleNamespace(query_params={})
    body = api.health(req)
    stale = set(body["stale"])
    assert "airmesh.py" in stale
    assert any(s.startswith("static/") for s in stale)
    assert any(s.startswith("airmesh/") for s in stale)


def test_stale_sources_skips_vanishing_files(monkeypatch, tmp_path):
    pkg = tmp_path / "airmesh"
    pkg.mkdir()
    (pkg / "one.py").write_text("x")
    (tmp_path / "airmesh.py").write_text("x")
    (tmp_path / "static").mkdir()
    (tmp_path / "static" / "app.js").write_text("x")
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "STARTED", 0.0)
    names = api._stale_sources()
    assert "airmesh/one.py" in names and "airmesh.py" in names
    assert "static/app.js" in names
    # A directory rglob yields that disappears (stat OSError) is skipped.
    class _Gone:
        def is_file(self):
            raise OSError("vanished")
    monkeypatch.setattr(api.Path, "rglob",
                        lambda self, pat: iter([_Gone()]) if self.name == "static" else iter([]))
    names = api._stale_sources()
    assert names == ["airmesh/one.py", "airmesh.py"]
    monkeypatch.setattr(api.Path, "rglob", lambda self, pat: iter([]))
    assert api._stale_sources() == ["airmesh/one.py", "airmesh.py"]


# ------------------------------------------------- (8) retired /api/sizemap
def test_sizemap_rejects_immediately_without_placement_or_admission(
        client, monkeypatch):
    import airmesh.placement as placement
    monkeypatch.setattr(placement, "place",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("sizemap must not do placement work")))
    before = api._ADMITTED
    r = client.post("/api/sizemap", json={"elements": [{"path": "nope.txt"}]})
    assert r.status_code == 400
    assert "generate the mesh" in r.json()["detail"]
    assert api._ADMITTED == before
    assert not hasattr(api, "_OwnedDirResponse")


def test_sizemap_still_validates_payload_blocks(client):
    r = client.post("/api/sizemap", json={"mesh": "bad"})
    assert r.status_code == 400
    assert '"mesh"' in r.json()["detail"]


# ---------------------------------------- (10) elements/outline validation
@pytest.mark.parametrize("payload", [
    {"elements": [42]},
    {"elements": ["x"]},
    {"elements": "nope"},
    {"elements": [], "outline": "nope"},
])
def test_non_dict_elements_or_outline_are_400(client, payload):
    r = client.post("/api/placement-preview", json=payload)
    assert r.status_code == 400, r.text
    r = client.post("/api/sizemap", json=payload)
    assert r.status_code == 400, r.text


# ------------------------------------------------ (11) _safe_filename
@pytest.mark.parametrize("name", ["CON", "con.txt", "NUL", "COM1.dat",
                                  "LPT9.log", "aux.foo.bar"])
def test_safe_filename_rejects_windows_device_names(name):
    with pytest.raises(ValueError):
        api._safe_filename(name)


def test_safe_filename_strips_directories_and_allows_normal_names():
    assert api._safe_filename("../../evil.txt") == "evil.txt"
    assert api._safe_filename(r"..\..\evil.txt") == "evil.txt"
    assert api._safe_filename("console.txt") == "console.txt"
    assert api._safe_filename(None) == "airfoil.txt"


def test_upload_rejects_reserved_device_name(client, tmp_path, monkeypatch):
    runs, uploads = _uploads_root(monkeypatch, tmp_path)
    r = client.post("/api/upload",
                    files={"files": ("CON.txt", b"1 2\n", "text/plain")})
    assert r.status_code == 400
    assert list(uploads.iterdir()) == []


# --------------------------------- (12) preview / open-gmsh authorization
def test_preview_and_open_gmsh_ignore_unregistered_result_msh(client, tmp_path,
                                                              monkeypatch):
    outdir = tmp_path / "out"
    outdir.mkdir()
    msh = outdir / "case.msh"
    msh.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
    job = runner.Job(id="unregistered1", kind="mesh", status="done")
    job.outdir = outdir
    job.result = {"msh": str(msh),
                  "_meta": {"chord_mm": 100.0, "le": [0.0, 0.0],
                            "sizing": {"total_mm": 1.0}}}
    job.artifacts = {}
    runner._note_worker_finished(job)
    runner.JOBS[job.id] = job
    monkeypatch.setattr(api, "_LAST_OPEN", {})
    try:
        assert client.get("/api/preview/unregistered1").status_code == 404
        r = client.post("/api/open-gmsh/unregistered1")
        assert r.status_code == 409
    finally:
        runner.JOBS.pop(job.id, None)


# -------------------------------------------- (13) fluent_cli boundary parse
def test_fluent_cli_dedupes_physical_names_and_gathers_all_node_blocks(monkeypatch):
    tags = [10, 11, 12, 13]
    xyz = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]

    class _Mesh:
        def createTopology(self):
            pass

        def getNodes(self):
            return tags, xyz, None

        def getElements(self, dim, tag):
            if dim == 2:
                return ([3], [[10, 11, 12, 13]], [[10, 11, 12, 13]])
            if (dim, tag) == (1, 10):
                return ([1, 1], [[10, 11], [11, 12]], [[10, 11], [11, 12]])
            if (dim, tag) == (1, 11):
                return ([1], [[12, 13]], [[12, 13]])
            return ([], [], [])

        def getPolygons(self, tag):
            return ([], [], [])

    class _Model:
        mesh = _Mesh()

        def getEntities(self, dim):
            return [(2, 1)] if dim == 2 else [(1, 10), (1, 11)]

        def getPhysicalGroups(self, dim=-1):
            return [(1, 10), (1, 11), (2, 1)]

        def getPhysicalName(self, dim, tag):
            return "wall" if dim == 1 else "fluid"

        def getEntitiesForPhysicalName(self, name):
            if name == "wall":
                return [(1, 10), (1, 11)]
            return [(2, 1)]

    class _Option:
        def setNumber(self, *a):
            pass

    fake = SimpleNamespace(initialize=lambda: None, finalize=lambda: None,
                           option=_Option(), model=_Model(), merge=lambda p: None)
    monkeypatch.setitem(sys.modules, "gmsh", fake)
    xy, quads, tris, boundary, polys = fluent_cli.read_msh("whatever.msh")
    assert quads.shape == (1, 4)
    assert boundary["wall"] == [(0, 1), (1, 2), (2, 3)]


# ------------------------------------------------- (16) gmsh_open behaviour
def test_gmsh_open_launch_does_not_block_request_thread(tmp_path, monkeypatch):
    msh = tmp_path / "wing.msh"
    msh.write_text("x")
    log = tmp_path / "gmsh-open.log"

    class Dummy:
        pid = 99

        def poll(self):
            return None

    monkeypatch.setattr(gmsh_open, "find_native_gmsh", lambda: r"C:\Gmsh\gmsh.exe")
    monkeypatch.setattr(gmsh_open, "log_path", lambda: log)
    monkeypatch.setattr(gmsh_open.subprocess, "Popen", lambda cmd, **k: Dummy())
    t0 = time.monotonic()
    info = gmsh_open.launch(msh, settle_s=2.0)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.8, elapsed
    assert info["alive"] is True and info["pid"] == 99


def test_gmsh_open_log_rotation_bounds_file(tmp_path):
    log = tmp_path / "gmsh-open.log"
    log.write_bytes(b"x" * (gmsh_open.MAX_LOG_BYTES + 1))
    gmsh_open._rotate_log(log)
    backup = log.with_name(log.name + ".1")
    assert backup.is_file()
    assert backup.stat().st_size == gmsh_open.MAX_LOG_BYTES + 1
    assert not log.exists()


def test_gmsh_open_api_global_rate_limit(tmp_path, monkeypatch):
    outdir = tmp_path / "out"
    outdir.mkdir()
    jobs = []
    for jid in ("open1", "open2"):
        msh = outdir / f"{jid}.msh"
        msh.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        job = runner.Job(id=jid, kind="mesh", status="done")
        job.outdir = outdir
        job.result = {"msh": str(msh)}
        job.artifacts = {"msh": str(msh)}
        runner.JOBS[jid] = job
        jobs.append(job)
    monkeypatch.setattr(api, "_LAST_OPEN", {})
    calls = []
    monkeypatch.setattr(api.gmsh_open, "launch",
                        lambda p: calls.append(p) or {"method": "native"})
    c = TestClient(api.app, base_url="http://127.0.0.1:8090")
    try:
        assert c.post("/api/open-gmsh/open1").status_code == 200
        assert c.post("/api/open-gmsh/open2").status_code == 429
        assert len(calls) == 1
    finally:
        for job in jobs:
            runner.JOBS.pop(job.id, None)


# ----------------------------------- (5)/(6)/(7)/(9)/(14)/(15) launcher/core
def _seed_record(entry, tmp_path, monkeypatch):
    g = _g(entry, "_record_is_live")
    monkeypatch.setitem(g, "RECORDS_DIR", tmp_path / "instances")
    path = entry["_record_path"]("127.0.0.9", 8090)
    rec = {"pid": 4242, "token": "a" * 32, "host": "127.0.0.9", "port": 8090,
           "state": "running"}
    entry["_write_record"](path, rec)
    return g, path, rec


def test_record_is_live_grace_window_after_handoff(entry, tmp_path, monkeypatch):
    g, path, rec = _seed_record(entry, tmp_path, monkeypatch)
    monkeypatch.setitem(g, "_verified_identity", lambda *a, **k: False)
    monkeypatch.setitem(g, "_endpoint_absent_sustained", lambda *a, **k: True)
    fd = entry["_acquire_instance_marker"](path)
    assert fd is not None
    entry["_release_instance_marker"](fd)
    assert entry["_marker_state"](path) == "free"
    # Freshly touched record: still owned inside the hand-off grace window.
    assert entry["_record_is_live"](rec) is True
    old = time.time() - (entry["HANDOFF_GRACE_S"] + 60)
    os.utime(path, (old, old))
    assert entry["_record_is_live"](rec) is False


def test_note_handoff_touches_only_matching_record(entry, tmp_path, monkeypatch):
    g, path, rec = _seed_record(entry, tmp_path, monkeypatch)
    old = time.time() - 3600
    os.utime(path, (old, old))
    entry["_note_handoff"]("127.0.0.9", 8090, "b" * 32)
    assert abs(path.stat().st_mtime - old) < 5      # foreign token: untouched
    entry["_note_handoff"]("127.0.0.9", 8090, "a" * 32)
    assert time.time() - path.stat().st_mtime < 30


@pytest.mark.skipif(os.name != "nt", reason="Windows detached restart path")
def test_windows_detached_restart_writes_new_pid_back(entry, tmp_path, monkeypatch):
    import uvicorn

    g = _g(entry, "main")
    log = tmp_path / "logs" / "airmesh.log"
    monkeypatch.setitem(g, "RECORDS_DIR", tmp_path / "instances")
    monkeypatch.setitem(g, "LOG_PATH", log)
    path = entry["_record_path"]("127.0.0.9", 8090)
    rec = {"pid": 111, "token": "c" * 32, "host": "127.0.0.9", "port": 8090,
           "state": "running"}
    entry["_write_record"](path, rec)
    monkeypatch.setenv("AIRMESH_INSTANCE_TOKEN", "c" * 32)
    monkeypatch.setattr(sys, "argv", [str(ENTRY), "--foreground", "--no-browser"])
    monkeypatch.setitem(g, "_prepend_local_gmsh", lambda *_: None)
    monkeypatch.setitem(g, "_acquire_instance_marker", lambda *_: 150)
    monkeypatch.setitem(g, "_release_instance_marker", lambda fd: None)
    monkeypatch.setattr(uvicorn, "Server", lambda *_: SimpleNamespace(run=lambda: None))
    monkeypatch.setattr(api, "consume_restart_request", lambda: True)
    monkeypatch.setattr(api, "_UVICORN_SERVER", None)
    spawned = []

    real_popen = entry["subprocess"].Popen

    def fake_popen(argv, **kwargs):
        if "--foreground" not in [str(a) for a in argv]:
            return real_popen(argv, **kwargs)     # ACL helpers (whoami/powershell)
        spawned.append((list(argv), dict(kwargs)))
        return SimpleNamespace(pid=999)

    monkeypatch.setattr(entry["subprocess"], "Popen", fake_popen)
    assert entry["main"]() == 0, spawned
    assert len(spawned) == 1
    saved = entry["_read_record_verified"](path)
    assert saved["pid"] == 999
    assert saved["token"] == "c" * 32 and saved["state"] == "running"


def test_cross_process_lock_wait_is_bounded_and_names_path(entry, tmp_path,
                                                            monkeypatch):
    g = _g(entry, "_lock_fd_bounded")
    monkeypatch.setitem(g, "LOCK_WAIT_S", 0.2)
    lock_path = tmp_path / "instances" / "instance-127.0.0.9-8090.json"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with entry["_CrossProcessLock"](lock_path):
        t0 = time.monotonic()
        with pytest.raises(OSError) as ei:
            with entry["_CrossProcessLock"](lock_path):
                pass
        elapsed = time.monotonic() - t0
    assert isinstance(ei.value, TimeoutError)
    # The diagnostic names the contended lock leaf.
    assert lock_path.stem + ".lock" in str(ei.value)
    assert elapsed < 5.0


def test_lock_fd_bounded_acquires_when_free(entry, tmp_path):
    lock_path = tmp_path / "instance-127.0.0.9-8091.json"
    lock_path.write_bytes(b"\0")
    fd = os.open(lock_path, os.O_RDWR)
    try:
        entry["_lock_fd_bounded"](fd, lock_path, 0.2)
        entry["_unlock_fd"](fd)
    finally:
        os.close(fd)


@pytest.mark.skipif(os.name != "nt", reason="Win32 prototypes only on Windows")
def test_winsec_prototypes_declared_and_close_failure_never_raises(
        entry, tmp_path, monkeypatch):
    assert _winsec.HANDLE is ctypes.c_void_p
    k32 = _winsec.kernel32()
    for fn in ("CreateFileW", "ReadFile", "GetFileInformationByHandle",
               "CloseHandle", "LocalFree", "GetFileAttributesW",
               "SetFileInformationByHandle"):
        assert getattr(k32, fn).argtypes is not None, fn
    adv = _winsec.advapi32()
    for fn in ("GetSecurityInfo", "GetNamedSecurityInfoW",
               "ConvertSidToStringSidW"):
        assert getattr(adv, fn).argtypes is not None, fn
    g, path, rec = _seed_record(entry, tmp_path, monkeypatch)
    monkeypatch.setattr(_winsec, "close_handle", lambda handle: False)
    raw = entry["_read_record_bytes_windows"](path)
    assert json.loads(raw.decode("utf-8"))["token"] == "a" * 32


@pytest.mark.skipif(os.name != "nt", reason="whoami /user is Windows-only")
def test_current_user_sid_is_cached(entry, monkeypatch):
    g = _g(entry, "_current_user")
    monkeypatch.setitem(g, "_CURRENT_USER_CACHE", None)
    calls = []

    def fake_run(cmd, **kw):
        if "whoami" in str(cmd[0]).lower():
            calls.append(cmd)
            return SimpleNamespace(returncode=0,
                                   stdout='"HOST\\user","S-1-5-21-9"\n', stderr="")
        raise AssertionError("unexpected subprocess call")

    monkeypatch.setattr(g["subprocess"], "run", fake_run)
    assert entry["_current_user"]() == ("HOST\\user", "S-1-5-21-9")
    assert entry["_current_user"]() == ("HOST\\user", "S-1-5-21-9")
    assert len(calls) == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows ACL verification only")
def test_records_dir_acl_verification_is_memoized(entry, tmp_path, monkeypatch):
    g = _g(entry, "_ensure_records_dir")
    target = tmp_path / "instances"
    target.mkdir()
    monkeypatch.setitem(g, "_VERIFIED_RECORDS_DIRS", set())
    seen = []
    monkeypatch.setitem(g, "_verify_windows_acl",
                        lambda path, require_owner=True: seen.append(Path(path)))
    entry["_ensure_records_dir"](target)
    entry["_ensure_records_dir"](target)
    entry["_ensure_records_dir"](target)
    assert seen == [tmp_path / "instances"]


def test_single_hmac_implementation_and_no_review_tags(entry):
    assert entry["_hmac_hex"] is _winsec.hmac_hex
    assert api._hmac_hex is _winsec.hmac_hex
    for rel in ("airmesh.py", "airmesh/api.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "r99 (judge" not in text
        assert "r100 (judge" not in text
    launcher = (ROOT / "airmesh.py").read_text(encoding="utf-8")
    assert "class _BY_HANDLE" not in launcher
    assert "urllib.request" not in launcher
