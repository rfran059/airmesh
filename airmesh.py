#!/usr/bin/env python
"""airmesh — multi-element 2D airfoil mesher for Gmsh -> Fluent.

    python airmesh.py                    # detached host, terminal closes
    python airmesh.py --stop             # stop the detached host
    python airmesh.py --foreground       # foreground server, Ctrl-C to stop
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

DEFAULT_HOST = "127.0.0.9"
DEFAULT_PORT = 8090          # port 1 is on Chromium's blocked list (ERR_UNSAFE_PORT)
ROOT = Path(__file__).resolve().parent
PID_PATH = ROOT / "runs" / "airmesh.pid"
LOG_PATH = ROOT / "logs" / "airmesh.log"


def _is_listening(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_for_host(host: str, port: int, seconds: float = 15.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _is_listening(host, port, timeout=0.25):
            return True
        time.sleep(0.10)
    return False


def _detached_kwargs(log_handle) -> dict:
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_handle,
        "stderr": log_handle,
        "cwd": str(ROOT),
        "close_fds": True,
    }
    if os.name == "nt":
        # Detached Process: no inherited console.  CREATE_NEW_PROCESS_GROUP
        # prevents a closing console from sending Ctrl-C to the host.
        # getattr fallbacks: the constants exist only on Windows Python;
        # values are the documented Win32 creation flags.
        kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))
        kwargs["startupinfo"] = None
    else:
        kwargs["start_new_session"] = True
    return kwargs


def _log_tail(chars: int = 1500) -> str:
    """Last part of the detached host's log; missing/unreadable log is not a crash."""
    try:
        return LOG_PATH.read_text(encoding="utf-8", errors="replace")[-chars:]
    except OSError:
        return "(no log written yet)"


def _launch_detached(host: str, port: int, open_browser: bool, reload: bool = False) -> int:
    if _is_listening(host, port):
        url = f"http://{host}:{port}/"
        if open_browser:
            webbrowser.open(url)
        print(f"airmesh is already running -> {url}")
        return 0

    exe = Path(sys.executable)
    # Keep the worker interpreter console-capable for redirected stdout/stderr.
    # A .pyw launch starts pythonw, but this child is already detached.
    if os.name == "nt" and exe.name.lower() == "pythonw.exe":
        exe = exe.with_name("python.exe")
    args = [str(exe), str(ROOT / "airmesh.py"), "--foreground",
             "--host", host, "--port", str(port), "--no-browser"]
    if reload:
        # forward the dev flag: dropping it silently started a non-reloading host
        args.append("--reload")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write("\n===== detached launch "
                  f"{time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        log.flush()
        process = subprocess.Popen(args, **_detached_kwargs(log))
    PID_PATH.parent.mkdir(parents=True, exist_ok=True)
    PID_PATH.write_text(str(process.pid), encoding="utf-8")

    url = f"http://{host}:{port}/"
    if not _wait_for_host(host, port):
        print(f"airmesh did not start; last log:\n{_log_tail()}")
        return 1
    if open_browser:
        webbrowser.open(url)
    print(f"airmesh started detached -> {url}  "
          f"(pid {process.pid}, log {LOG_PATH})")
    return 0


def _stop_detached() -> int:
    if not PID_PATH.is_file():
        return 0
    try:
        pid = int(PID_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        PID_PATH.unlink(missing_ok=True)
        return 0
    if pid <= 0:
        PID_PATH.unlink(missing_ok=True)
        return 0

    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        try:
            os.kill(pid, 15)
        except ProcessLookupError:
            pass
    PID_PATH.unlink(missing_ok=True)
    print(f"stopped airmesh pid {pid}")
    return 0


def _status(host: str, port: int) -> int:
    if not _is_listening(host, port):
        print("airmesh is not running")
        return 1
    try:
        with urllib.request.urlopen(
                f"http://{host}:{port}/api/health", timeout=2) as response:
            print(response.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"port is open, health check failed: {exc}")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="airmesh local UI")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--reload", action="store_true", help="dev only")
    ap.add_argument("--detach", action="store_true",
                    help="accepted for compatibility; detaching is the default")
    ap.add_argument("--foreground", action="store_true",
                    help="keep this terminal attached to the host")
    ap.add_argument("--stop", action="store_true",
                    help="stop the host started by --detach")
    ap.add_argument("--status", action="store_true",
                    help="report whether the host is reachable")
    args = ap.parse_args()

    if args.stop:
        return _stop_detached()
    if args.status:
        return _status(args.host, args.port)
    # The normal launch is detached so the invoking terminal can exit.
    # Only --foreground deliberately keeps the host tied to this console.
    if not args.foreground:
        return _launch_detached(args.host, args.port, not args.no_browser, reload=args.reload)

    url = f"http://{args.host}:{args.port}/"
    if args.reload:
        import uvicorn

        uvicorn.run("airmesh.api:app", host=args.host, port=args.port, reload=True)
        return 0

    import uvicorn
    from airmesh.api import app

    print(f"airmesh → {url}")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
