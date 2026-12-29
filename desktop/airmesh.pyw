"""Windows Explorer entry point: start airmesh without opening a console.

Double-clicking (from the desktop/ folder) starts the detached host (or reuses
one that is already running and opens its page). Because pythonw.exe has no
console, a failed launch is reported in a native message box instead of
vanishing silently.
"""
import io
import os
import runpy
import sys
import traceback
from pathlib import Path


def _message_box(text: str) -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, "airmesh", 0x10)
            return
        except Exception:
            pass
    try:
        sys.stderr.write(text + "\n")
    except Exception:
        pass


def _is_int_payload(code) -> bool:
    # Actual type, not isinstance(): a payload can spoof __class__ as int.
    return issubclass(type(code), int)


def _exit_code(exc: SystemExit) -> int:
    code = exc.code
    if code is None:
        return 0
    if _is_int_payload(code):
        # Exact-int conversion: ignores subclass __int__/__ne__ overrides so a
        # nonzero int payload cannot be treated as success (CPython exits with
        # its underlying value too).
        return int.__int__(code)
    return 1


def _exit_message(exc: SystemExit) -> str:
    code = exc.code
    if code is None or _is_int_payload(code):
        return ""
    try:
        return str(code)
    except BaseException:
        return ""


def _prepare_sys_path(entry: Path) -> None:
    """Run the root entry as if it were the script itself.

    ``runpy.run_path`` leaves ``sys.path`` exactly as the wrapper saw it:
    ``desktop/`` first and the repository root absent. A bare
    ``import airmesh`` inside ``airmesh.py`` (``--foreground``, ``--reload``)
    would then fail. Put the entry's own directory first and drop the
    wrapper's directory, so the command line behaves like ``python airmesh.py``.
    """
    wrapper_dir = os.path.normcase(str(Path(__file__).resolve().parent))
    entry_dir = str(entry.parent)
    kept = []
    for part in sys.path:
        try:
            norm = os.path.normcase(os.path.abspath(part or os.curdir))
        except (OSError, ValueError):
            kept.append(part)
            continue
        if norm == wrapper_dir:
            continue
        kept.append(part)
    sys.path[:] = [entry_dir] + [part for part in kept if part != entry_dir]


def _run() -> int:
    # This wrapper lives in desktop/ beside the package; the headless entry
    # point stays at the repository root so it is the one file to find.
    entry = Path(__file__).resolve().parent.parent / "airmesh.py"
    saved_path = list(sys.path)
    try:
        _prepare_sys_path(entry)
        if sys.stdout is not None and sys.stderr is not None:
            # Console mode: let the original SystemExit (or any other exception)
            # propagate unchanged so CPython 3.12 handles exit status, stderr text
            # and newline exactly as it would for `python airmesh.py`.
            runpy.run_path(str(entry), run_name="__main__")
            return 0
        # No console (pythonw): capture diagnostics so a refusal can be shown.
        out, err = io.StringIO(), io.StringIO()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = out, err
        code = 0
        exit_msg = ""
        try:
            runpy.run_path(str(entry), run_name="__main__")
        except SystemExit as exc:
            code = _exit_code(exc)
            exit_msg = _exit_message(exc)
        except BaseException:
            traceback.print_exc()
            code = 1
        finally:
            sys.stdout, sys.stderr = old_out, old_err
        if code != 0 or exit_msg:
            text = "\n".join(part for part in (err.getvalue().strip(),
                                               exit_msg.strip(),
                                               out.getvalue().strip()) if part)
            _message_box(text or f"airmesh failed to start (exit code {code}).")
        return code
    finally:
        sys.path[:] = saved_path


if __name__ == "__main__":
    raise SystemExit(_run())
