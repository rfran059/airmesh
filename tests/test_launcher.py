"""Tests for the detached airmesh host launcher."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "airmesh.py"


@pytest.fixture(scope="module")
def entry():
    return runpy.run_path(ENTRY, {"__name__": "airmesh_entry"})


@pytest.mark.skipif(os.name != "nt", reason="Windows creation flags only exist on Windows Python")
def test_detached_launcher_uses_no_console_process_flags(entry, monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    kwargs = entry["_detached_kwargs"](None)
    flags = kwargs["creationflags"]
    assert flags & subprocess.DETACHED_PROCESS
    assert flags & subprocess.CREATE_NEW_PROCESS_GROUP
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["startupinfo"] is None


def test_detached_kwargs_fallback_when_windows_constants_absent(entry, monkeypatch):
    """Regression: simulating os.name='nt' on a Python without the Windows
    subprocess constants (POSIX) must not crash — getattr fallbacks supply
    the documented Win32 values (DETACHED_PROCESS 0x8 |
    CREATE_NEW_PROCESS_GROUP 0x200 = 0x208). Platform-independent: runs on
    Windows and POSIX alike, with scoped monkeypatching (no leak)."""
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.delattr(subprocess, "DETACHED_PROCESS", raising=False)
    monkeypatch.delattr(subprocess, "CREATE_NEW_PROCESS_GROUP", raising=False)
    kwargs = entry["_detached_kwargs"](None)
    assert kwargs["creationflags"] == 0x00000208
    assert kwargs["startupinfo"] is None
    assert "start_new_session" not in kwargs


def test_detached_launcher_uses_new_session_on_posix(entry, monkeypatch):
    monkeypatch.setattr(os, "name", "posix")
    kwargs = entry["_detached_kwargs"](None)
    assert kwargs["start_new_session"] is True
    assert "creationflags" not in kwargs


def test_status_reports_when_no_host_is_listening(entry, monkeypatch, capsys):
    monkeypatch.setitem(
        entry["_status"].__globals__, "_is_listening",
        lambda *_args, **_kw: False)
    assert entry["_status"]("127.0.0.1", 8090) == 1
    assert "not running" in capsys.readouterr().out


def test_stop_ignores_a_missing_pid_file(entry, monkeypatch):
    monkeypatch.setitem(
        entry["_stop_detached"].__globals__, "PID_PATH",
        Path("/does/not/exist.pid"))
    assert entry["_stop_detached"]() == 0


def test_cli_defaults_to_a_detached_host(entry, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "airmesh.py", "--no-browser", "--port", "8123"])
    captured = []
    monkeypatch.setitem(
        entry["main"].__globals__, "_launch_detached",
        lambda host, port, browser, **kw: captured.append(
            (host, port, browser, kw.get("reload"))) or 0)
    assert entry["main"]() == 0
    assert captured == [(entry["DEFAULT_HOST"], 8123, False, False)]


def test_cli_accepts_lifecycle_flags(entry, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "airmesh.py", "--detach", "--no-browser", "--port", "8123"])
    captured = []
    monkeypatch.setitem(
        entry["main"].__globals__, "_launch_detached",
        lambda host, port, browser, **kw: captured.append(
            (host, port, browser, kw.get("reload"))) or 0)
    assert entry["main"]() == 0
    assert captured == [(entry["DEFAULT_HOST"], 8123, False, False)]


def test_cli_forwards_reload_to_the_detached_launch(entry, monkeypatch):
    """--reload used to be dropped when the launcher detached, silently starting a host
    that never reloaded; it must reach the child command line."""
    monkeypatch.setattr(sys, "argv", ["airmesh.py", "--reload", "--no-browser"])
    captured = []
    monkeypatch.setitem(
        entry["main"].__globals__, "_launch_detached",
        lambda host, port, browser, **kw: captured.append(kw.get("reload")) or 0)
    assert entry["main"]() == 0
    assert captured == [True]
