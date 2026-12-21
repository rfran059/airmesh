"""In-app server restart endpoint and UI wiring.

The browser posts /api/restart (loopback/same-origin + custom header). The
handler waits for idle, drains admission, asks uvicorn to stop after the reply,
and airmesh.py's main thread re-execs itself; /api/health carries a per-process
boot id so the UI only reloads when the NEW process answers.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from airmesh import api

BASE = Path(__file__).resolve().parents[1]
LOOPBACK = {"host": "127.0.0.9:8090"}
OK_HEADERS = {**LOOPBACK, "x-airmesh-restart": "1"}


class _Ctl:
    def __init__(self):
        self.should_exit = False


class _BoomCtl:
    def __init__(self):
        object.__setattr__(self, "should_exit", False)

    def __setattr__(self, name, value):
        if name == "should_exit":
            raise RuntimeError("injected controller failure")
        object.__setattr__(self, name, value)


@pytest.fixture()
def client():
    return TestClient(api.app)


@pytest.fixture()
def restart_state(monkeypatch):
    monkeypatch.setattr(api, "_DRAINING", threading.Event())
    monkeypatch.setattr(api, "_RESTART_REQUESTED", threading.Event())
    monkeypatch.setattr(api, "_RESTART_SCHEDULED", False)
    monkeypatch.setattr(api, "_RESTART_DELAY_S", 0.01)
    monkeypatch.setattr(api, "_busy_jobs", lambda: [])
    monkeypatch.delenv("AIRMESH_SHUTDOWN_UNCOORDINATED", raising=False)
    yield


def test_restart_requires_header_and_local_origin(client, monkeypatch, restart_state):
    fake = _Ctl()
    monkeypatch.setattr(api, "_UVICORN_SERVER", fake)
    assert client.post("/api/restart", headers=LOOPBACK).status_code == 403
    for headers in (
        {**OK_HEADERS, "host": "evil.example:8090"},
        {**OK_HEADERS, "origin": "http://evil.example"},
        {**OK_HEADERS, "origin": "null"},
        {**OK_HEADERS, "origin": "http://127.0.0.1:9999"},
        {**OK_HEADERS, "origin": "http://127.0.0.1:bad"},
        {**OK_HEADERS, "sec-fetch-site": "cross-site"},
    ):
        assert client.post("/api/restart", headers=headers).status_code == 403, headers
    assert client.get("/api/restart", headers=OK_HEADERS).status_code == 405
    assert not fake.should_exit
    assert not api._RESTART_REQUESTED.is_set()
    assert not api._DRAINING.is_set()


def test_restart_refuses_without_controller_or_in_reload_mode(client, monkeypatch, restart_state):
    monkeypatch.setattr(api, "_UVICORN_SERVER", None)
    r = client.post("/api/restart", headers=OK_HEADERS)
    assert r.status_code == 503
    assert "launcher" in r.json()["detail"]
    monkeypatch.setenv("AIRMESH_SHUTDOWN_UNCOORDINATED", "1")
    monkeypatch.setattr(api, "_UVICORN_SERVER", _Ctl())
    r = client.post("/api/restart", headers=OK_HEADERS)
    assert r.status_code == 503
    assert "--reload" in r.json()["detail"]
    assert not api._DRAINING.is_set()


def test_restart_refuses_while_busy_and_leaves_state_unchanged(client, monkeypatch, restart_state):
    fake = _Ctl()
    monkeypatch.setattr(api, "_UVICORN_SERVER", fake)
    monkeypatch.setattr(api, "_busy_jobs", lambda: ["mesh job running"])
    r = client.post("/api/restart", headers=OK_HEADERS)
    assert r.status_code == 409
    assert "work is in progress" in r.json()["detail"]
    assert not fake.should_exit and not api._DRAINING.is_set()
    monkeypatch.setattr(api, "_busy_jobs", lambda: [])
    api._DRAINING.set()
    r = client.post("/api/restart", headers=OK_HEADERS)
    assert r.status_code == 409
    assert not api._RESTART_REQUESTED.is_set()


def test_restart_success_drains_sets_flag_and_is_idempotent(client, monkeypatch, restart_state):
    fake = _Ctl()
    monkeypatch.setattr(api, "_UVICORN_SERVER", fake)
    r = client.post("/api/restart", headers={**OK_HEADERS, "origin": "http://127.0.0.9:8090"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["restarting"] is True
    assert body["boot"] == api.BOOT_ID
    assert api._DRAINING.is_set() and api._RESTART_REQUESTED.is_set()
    # A second click before the server leaves is harmless and does not spawn
    # another shutdown schedule or fail.
    r2 = client.post("/api/restart", headers=OK_HEADERS)
    assert r2.status_code == 200 and r2.json()["restarting"] is True
    deadline = time.time() + 1.0
    while time.time() < deadline and not fake.should_exit:
        time.sleep(0.005)
    assert fake.should_exit, "background restart worker did not ask uvicorn to exit"
    assert api.consume_restart_request() is True
    assert api.consume_restart_request() is False


def test_restart_background_failure_rolls_back_drain(client, monkeypatch, restart_state):
    fake = _BoomCtl()
    monkeypatch.setattr(api, "_UVICORN_SERVER", fake)
    r = client.post("/api/restart", headers=OK_HEADERS)
    assert r.status_code == 200
    deadline = time.time() + 1.0
    while time.time() < deadline and (api._RESTART_REQUESTED.is_set() or api._DRAINING.is_set()):
        time.sleep(0.005)
    assert not api._RESTART_REQUESTED.is_set()
    assert not api._DRAINING.is_set()
    assert api._RESTART_SCHEDULED is False
    # The server never exited, so consuming must not trigger a re-exec.
    assert api.consume_restart_request() is False


def test_health_reports_boot_id_and_ui_has_restart_button(client):
    body = client.get("/api/health", headers=LOOPBACK).json()
    assert body["boot"] == api.BOOT_ID and len(body["boot"]) == 16
    html = (BASE / "static" / "index.html").read_text(encoding="utf-8")
    js = (BASE / "static" / "app.js").read_text(encoding="utf-8")
    assert 'id="restartServer"' in html
    assert '/api/restart' in js and "X-Airmesh-Restart" in js and "serverBoot" in js
    assert 'class="chip restartbtn"' in html
