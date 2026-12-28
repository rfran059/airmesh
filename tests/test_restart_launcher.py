"""Launcher auto-redeploy when the running detached host is stale."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "airmesh.py"


@pytest.fixture(scope="module")
def entry():
    return runpy.run_path(ENTRY, {"__name__": "airmesh_entry"})


def _g(entry):
    # runpy.run_path returns a shallow copy of the module namespace; the
    # functions resolve globals from their real module dict, so patches must
    # target entry["..."].__globals__ or they hit production paths.
    return entry["_launch_detached"].__globals__


def _seed(entry, tmp_path, monkeypatch):
    g = _g(entry)
    monkeypatch.setitem(g, "RECORDS_DIR", tmp_path / "instances")
    monkeypatch.setitem(g, "LOG_PATH", tmp_path / "logs" / "airmesh.log")
    path = entry["_record_path"]("127.0.0.9", 8090)
    rec = {"pid": 1234, "token": "a" * 32, "host": "127.0.0.9",
           "port": 8090, "state": "running"}
    entry["_write_record"](path, rec)
    return path, rec


def test_existing_instance_is_stale_parses_health_fail_closed(entry, monkeypatch):
    g = _g(entry)
    f = entry["_existing_instance_is_stale"]
    monkeypatch.setitem(g, "_bounded_exchange",
                        lambda *a, **k: b'{"ok": true, "stale": ["hexcore.py"]}')
    assert f("127.0.0.9", 8090) is True
    monkeypatch.setitem(g, "_bounded_exchange",
                        lambda *a, **k: b'{"ok": true, "stale": []}')
    assert f("127.0.0.9", 8090) is False
    monkeypatch.setitem(g, "_bounded_exchange",
                        lambda *a, **k: b'{"ok": true, "stale": "not-a-list"}')
    assert f("127.0.0.9", 8090) is False
    for raw in (None, b"not json", b"[1,2]", b"\xff\xfe"):
        monkeypatch.setitem(g, "_bounded_exchange", lambda *a, _raw=raw, **k: _raw)
        assert f("127.0.0.9", 8090) is False

    def boom(*a, **k):
        raise OSError("probe failed")
    monkeypatch.setitem(g, "_bounded_exchange", boom)
    assert f("127.0.0.9", 8090) is False


def test_stale_existing_instance_shutdown_failure_refuses_without_spawn(entry, tmp_path, monkeypatch, capsys):
    g = _g(entry)
    path, rec = _seed(entry, tmp_path, monkeypatch)
    before = path.read_bytes()
    monkeypatch.setitem(g, "_verified_identity", lambda *a, **k: True)
    monkeypatch.setitem(g, "_existing_instance_is_stale", lambda *a, **k: True)
    monkeypatch.setitem(g, "_request_in_place_restart", lambda *a, **k: False)
    calls = []
    monkeypatch.setitem(g, "_request_shutdown",
                        lambda host, port, tok: calls.append((host, port, tok)) or False)
    spawned = []
    real_popen = entry["subprocess"].Popen

    def fake_popen(args, env=None, **k):
        if not (env and "AIRMESH_INSTANCE_TOKEN" in env):
            return real_popen(args, env=env, **k)
        spawned.append(args)
        raise AssertionError("must not spawn when stale shutdown failed")

    monkeypatch.setattr(entry["subprocess"], "Popen", fake_popen)
    rc = entry["_launch_detached"]("127.0.0.9", 8090, False)
    assert rc == 1 and not spawned
    assert calls == [("127.0.0.9", 8090, "a" * 32)]
    assert path.read_bytes() == before
    out = capsys.readouterr().out
    assert "older than the checkout" in out and "could not be restarted" in out


def test_stale_existing_instance_is_retired_and_relaunched(entry, tmp_path, monkeypatch, capsys):
    g = _g(entry)
    path, rec = _seed(entry, tmp_path, monkeypatch)
    monkeypatch.setitem(g, "_verified_identity", lambda *a, **k: True)
    monkeypatch.setitem(g, "_existing_instance_is_stale", lambda *a, **k: True)
    monkeypatch.setitem(g, "_request_in_place_restart", lambda *a, **k: False)
    shutdowns = []
    monkeypatch.setitem(g, "_request_shutdown",
                        lambda host, port, tok: shutdowns.append((host, port, tok)) or True)
    # After the authenticated shutdown the old record is dead; let reservation
    # reclaim it and let the freshly spawned fake host verify as ready.
    monkeypatch.setitem(g, "_record_is_live", lambda *a, **k: False)
    monkeypatch.setitem(g, "_is_listening", lambda *a, **k: False)
    monkeypatch.setitem(g, "_harden_record_permissions", lambda *a, **k: None)
    g["LOG_PATH"].parent.mkdir(parents=True, exist_ok=True)
    spawned = []

    class FakeProc:
        pid = 4321

    real_popen = entry["subprocess"].Popen

    def fake_popen(args, env=None, **k):
        if not (env and "AIRMESH_INSTANCE_TOKEN" in env):
            return real_popen(args, env=env, **k)
        spawned.append((list(args), dict(env)))
        return FakeProc()

    monkeypatch.setattr(entry["subprocess"], "Popen", fake_popen)
    rc = entry["_launch_detached"]("127.0.0.9", 8090, False)
    assert rc == 0, capsys.readouterr().out
    assert shutdowns == [("127.0.0.9", 8090, "a" * 32)]
    assert len(spawned) == 1 and "--foreground" in spawned[0][0]
    new_token = spawned[0][1].get("AIRMESH_INSTANCE_TOKEN")
    assert new_token and new_token != "a" * 32
    saved = entry["_read_record_verified"](path)
    assert saved and saved["token"] == new_token and saved["state"] == "running"
    out = capsys.readouterr().out
    assert "older than the checkout" in out and "already running" not in out


def test_request_in_place_restart_posts_confirmation_and_checks_ack(entry, monkeypatch):
    g = _g(entry)
    seen = []

    def exchange(family, sockaddr, req, deadline, max_bytes):
        seen.append(req.decode())
        return b'{"ok": true, "restarting": true}', False

    monkeypatch.setitem(g, "_exchange_on", exchange)
    assert entry["_request_in_place_restart"]("127.0.0.9", 8090, timeout=1.0) is True
    assert len(seen) == 1
    assert seen[0].startswith("POST /api/restart HTTP/1.1\r\n")
    assert "Origin: http://127.0.0.9:8090\r\n" in seen[0]
    assert "X-Airmesh-Restart: 1\r\n" in seen[0]
    for raw in (b"", b"not json", b'{"ok": true}', b'{"ok": true, "restarting": false}'):
        monkeypatch.setitem(g, "_exchange_on", lambda *a, _raw=raw, **k: (_raw, False))
        assert entry["_request_in_place_restart"]("127.0.0.9", 8090) is False


def test_stale_instance_restarts_in_place_without_shutdown_or_spawn(
        entry, tmp_path, monkeypatch, capsys):
    g = _g(entry)
    path, rec = _seed(entry, tmp_path, monkeypatch)
    before = path.read_bytes()
    monkeypatch.setitem(g, "_verified_identity", lambda *a, **k: True)
    stale_calls = {"n": 0}

    def stale(*a, **k):
        stale_calls["n"] += 1
        return stale_calls["n"] == 1

    monkeypatch.setitem(g, "_existing_instance_is_stale", stale)
    monkeypatch.setitem(g, "_request_in_place_restart", lambda *a, **k: True)
    shutdowns = []
    monkeypatch.setitem(g, "_request_shutdown",
                        lambda *a, **k: shutdowns.append(1) or True)
    spawned = []
    real_popen = entry["subprocess"].Popen

    def fake_popen(args, env=None, **k):
        if not (env and "AIRMESH_INSTANCE_TOKEN" in env):
            return real_popen(args, env=env, **k)
        spawned.append(args)
        raise AssertionError("must not spawn when in-place restart succeeds")

    monkeypatch.setattr(entry["subprocess"], "Popen", fake_popen)
    rc = entry["_launch_detached"]("127.0.0.9", 8090, False)
    assert rc == 0, capsys.readouterr().out
    assert shutdowns == [] and spawned == []
    assert path.read_bytes() == before
    out = capsys.readouterr().out
    assert "restarted in place" in out and "older than the checkout" in out


@pytest.mark.parametrize("detached", [True, False])
def test_windows_restart_preserves_launch_mode(entry, tmp_path, monkeypatch, detached):
    import sys
    from types import SimpleNamespace

    import uvicorn
    from airmesh import api

    g = _g(entry)
    log = tmp_path / "logs" / "airmesh.log"
    calls = []
    token = "t" * 32
    env = {"AIRMESH_INSTANCE_TOKEN": token} if detached else {}

    def execv(*args):
        calls.append(("execv", args))

    def spawn(argv, **kwargs):
        calls.append(("spawn", argv, kwargs))
        assert kwargs["stdout"].name == str(log)
        assert not kwargs["stdout"].closed
        return SimpleNamespace(pid=200)

    monkeypatch.setattr(sys, "argv", [str(ENTRY), "--foreground", "--no-browser"])
    monkeypatch.setitem(g, "os", SimpleNamespace(name="nt", environ=env, execv=execv))
    monkeypatch.setitem(g, "LOG_PATH", log)
    monkeypatch.setitem(g, "_prepend_local_gmsh", lambda *_: None)
    monkeypatch.setitem(g, "_acquire_instance_marker", lambda *_: 150)
    monkeypatch.setitem(g, "_release_instance_marker", lambda fd: calls.append(("release", fd)) if fd is not None else None)
    monkeypatch.setattr(uvicorn, "Server", lambda *_: SimpleNamespace(run=lambda: None))
    monkeypatch.setattr(api, "consume_restart_request", lambda: True)
    monkeypatch.setattr(api, "_UVICORN_SERVER", None)
    monkeypatch.setattr(entry["subprocess"], "Popen", spawn)

    assert entry["main"]() == 0
    if not detached:
        assert calls == [("execv", (sys.executable, [entry["_quote_windows_exec_arg"](arg)
                                                     for arg in (sys.executable, str(ENTRY), "--foreground", "--no-browser")]))]
        assert not log.exists()
        return
    assert [(c[0]) for c in calls] == ["release", "spawn"]
    _, argv, kwargs = calls[1]
    assert argv == [sys.executable, str(ENTRY), "--foreground", "--no-browser"]
    assert kwargs["creationflags"] & 0x00000008  # DETACHED_PROCESS
    assert kwargs["creationflags"] & 0x00000200  # CREATE_NEW_PROCESS_GROUP
    assert kwargs["stdin"] == entry["subprocess"].DEVNULL
    assert kwargs["stderr"] is kwargs["stdout"]
    assert kwargs["close_fds"] is True
    # The replacement inherits identity; the credential is never an argv item.
    assert kwargs.get("env", env)["AIRMESH_INSTANCE_TOKEN"] == token
    assert token not in argv
