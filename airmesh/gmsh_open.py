"""Open a completed mesh artifact in the Gmsh GUI.

The HTTP layer decides *which* path is eligible (a server-created artifact from
a finished mesh job).  This module only launches it.  It never builds a shell
command line: every launch is an argument list with ``shell=False``, so a file
name can never turn into a command.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# One Gmsh window per click is enough; a double-click should not spawn two.
MIN_INTERVAL_S = 2.0
# Log is rotated (one backup) once it grows past this size.
MAX_LOG_BYTES = 512 * 1024
_LAST_FAILURE: list[str] = []


def _is_executable(path: Path) -> bool:
    """Executable test for the local native candidate (separable for tests:
    patching os.access globally would also break shutil.which)."""
    return os.access(path, os.X_OK)


def _local_native_gmsh() -> Path | None:
    """Project-local native executable (r91/r93): ``gmsh/gmsh.exe`` on
    Windows, ``gmsh/gmsh`` elsewhere, or a Gmsh 5 download unpacked straight
    into the project root (``gmsh-5.0.0-Windows64/gmsh.exe``). POSIX requires
    the execute bit (os.access X_OK) — a plain regular file must not shadow a
    working executable on PATH and make the GUI launch fail. On Windows
    os.access X_OK is satisfied by an existing file."""
    root = Path(__file__).resolve().parent.parent
    name = "gmsh.exe" if os.name == "nt" else "gmsh"
    candidates = [root / "gmsh" / name]
    try:
        downloads = sorted(root.glob(f"gmsh-*/{name}"), reverse=True)
    except OSError:
        downloads = []
    candidates.extend(p for p in downloads if p.is_file())
    for exe in candidates:
        try:
            if not exe.is_file():
                continue
            if not _is_executable(exe):
                continue
        except OSError:
            continue
        return exe
    return None


def find_native_gmsh() -> str | None:
    """Return a real gmsh executable, ignoring Python console-script shims."""
    local_exe = _local_native_gmsh()
    if local_exe is not None:
        return str(local_exe.resolve())
    names = ("gmsh.exe",) if os.name == "nt" else ("gmsh",)
    for name in names:
        found = shutil.which(name)
        if found:
            path = Path(found)
            if path.is_file() and _looks_native(path):
                return str(path.resolve())

    if os.name == "nt":
        roots = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Gmsh" / "gmsh.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Gmsh" / "gmsh.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Gmsh" / "gmsh.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Gmsh" / "gmsh.exe",
            Path(r"C:\Gmsh\gmsh.exe"),
        ]
        for path in roots:
            if path.is_file():
                return str(path.resolve())
    return None


def _looks_native(path: Path) -> bool:
    """A pip ``gmsh`` entry point is a Python script, not the native binary."""
    if path.suffix.lower() == ".exe":
        return True
    try:
        head = path.read_bytes()[:80].lower()
    except OSError:
        return False
    return not (head.startswith(b"#!") and b"python" in head)


def python_with_gmsh() -> str:
    """Interpreter used for the API-GUI fallback.

    The server normally runs under the 3.12 interpreter that has the gmsh
    package, but pick another known 3.12 install if this process lacks it.
    """
    if importlib.util.find_spec("gmsh") is not None:
        return sys.executable
    local = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local) / "Programs" / "Python" / "Python312" / "python.exe",
        Path(local) / "Programs" / "Python" / "Python312" / "pythonw.exe",
    ]
    for exe in candidates:
        if exe.is_file() and (exe.parent / "Lib" / "site-packages" / "gmsh.py").is_file():
            return str(exe)
    return sys.executable


def _popen_kwargs(cwd: Path) -> dict:
    """Detach the GUI from the server: closing the browser must not kill it."""
    kw = dict(cwd=str(cwd), stdin=subprocess.DEVNULL, shell=False, close_fds=True)
    if os.name == "nt":
        kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    return kw


def log_path() -> Path:
    """Where the GUI child's stdout/stderr goes, so a silent exit is diagnosable."""
    root = Path(os.environ.get("LOCALAPPDATA") or os.environ.get("TMPDIR") or ".")
    return root / "airmesh" / "gmsh-open.log"


def _rotate_log(log: Path, max_bytes: int = MAX_LOG_BYTES) -> None:
    """Bound gmsh-open.log: once it exceeds max_bytes keep one .1 backup."""
    try:
        if log.is_file() and log.stat().st_size > max_bytes:
            os.replace(log, log.with_name(log.name + ".1"))
    except OSError:
        pass


def _spawn(cmd: list[str], cwd: Path, log: Path) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    _rotate_log(log)
    with log.open("ab") as handle:
        handle.write(f"\n$ {' '.join(cmd)}\n".encode("utf-8", "replace"))
        handle.flush()
        return subprocess.Popen(cmd, stdout=handle, stderr=handle, **_popen_kwargs(cwd))


def _log_tail(log: Path) -> str:
    try:
        return " | ".join(log.read_text(encoding="utf-8", errors="replace")
                          .strip().splitlines()[-3:])
    except OSError:
        return ""


def _watch_child(proc: subprocess.Popen, log: Path, settle_s: float) -> None:
    """Background settle check: never blocks the request thread."""
    try:
        time.sleep(settle_s)
        code = proc.poll()
        if code in (None, 0):
            return
        message = f"Gmsh exited immediately (code {code}): {_log_tail(log) or 'no output'}"
        _LAST_FAILURE[:] = [message]
        try:
            with log.open("a", encoding="utf-8") as handle:
                handle.write(f"\n[airmesh] {message}\n")
        except OSError:
            pass
    except Exception:
        pass


def last_failure() -> str | None:
    """Most recent background-detected Gmsh launch failure, if any."""
    return _LAST_FAILURE[0] if _LAST_FAILURE else None


def launch(msh: str | Path, settle_s: float = 2.0, *, wait: bool = False) -> dict:
    """Start Gmsh on *msh*; an immediate non-zero exit raises.

    The child's output is kept in ``log_path()``. The settle poll (``settle_s``)
    runs in a background thread by default so the request thread is never
    blocked for seconds; pass ``wait=True`` for a blocking confirmation. A
    failure discovered later is written to the log and recorded in
    ``last_failure()``.
    """
    path = Path(msh).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"mesh not found: {path.name}")
    if path.suffix.lower() != ".msh":
        raise ValueError("only .msh artifacts can be opened")

    native = find_native_gmsh()
    if native:
        cmd = [native, str(path)]
        method = "native"
    else:
        cmd = [python_with_gmsh(), str(Path(__file__).resolve()), "--gui", str(path)]
        method = "python-api"

    log = log_path()
    proc = _spawn(cmd, path.parent, log)
    code = proc.poll()
    if code not in (None, 0):
        raise RuntimeError(f"Gmsh exited immediately (code {code}): {_log_tail(log) or 'no output'}")
    if settle_s > 0:
        if wait:
            time.sleep(settle_s)
            code = proc.poll()
            if code not in (None, 0):
                raise RuntimeError(
                    f"Gmsh exited immediately (code {code}): {_log_tail(log) or 'no output'}")
        else:
            threading.Thread(target=_watch_child, args=(proc, log, settle_s),
                             name="gmsh-open-monitor", daemon=True).start()
    return {"method": method, "pid": proc.pid, "alive": code is None, "log": str(log)}


def run_gui(msh: str | Path) -> None:
    """Blocking Gmsh GUI for the Python-API fallback (runs in its own process)."""
    import gmsh  # imported here so the API server never initialises Gmsh

    gmsh.initialize()
    try:
        gmsh.open(str(msh))
        gmsh.fltk.run()
    finally:
        gmsh.finalize()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="open one .msh file in the Gmsh GUI")
    ap.add_argument("--gui", metavar="MSH", required=True)
    args = ap.parse_args(argv)
    run_gui(args.gui)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
