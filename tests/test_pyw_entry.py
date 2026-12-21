"""desktop/airmesh.pyw double-click entry point.

pythonw.exe has no console, so a refused/failed launch must not vanish: the
entry redirects output while running airmesh.py at the repository root and
reports a non-zero exit in a native message box (captured here by
monkeypatching ``_message_box``).
"""
from __future__ import annotations

from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYW = ROOT / "desktop" / "airmesh.pyw"


def _load_pyw(path: Path):
    # Explicit SourceFileLoader: CPython only registers .pyw as a source
    # suffix on Windows, so spec_from_file_location returns None on POSIX.
    loader = SourceFileLoader("airmesh_pyw_entry", str(path))
    spec = spec_from_loader("airmesh_pyw_entry", loader)
    mod = module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _tmp_entry(tmp_path: Path, body: str) -> Path:
    (tmp_path / "airmesh.py").write_text(body, encoding="utf-8")
    (tmp_path / "desktop").mkdir(exist_ok=True)
    pyw = tmp_path / "desktop" / "airmesh.pyw"
    pyw.write_text(PYW.read_text(encoding="utf-8"), encoding="utf-8")
    return pyw


def test_console_mode_runs_airmesh_and_returns_zero(tmp_path):
    pyw = _tmp_entry(tmp_path, "import sys\nprint('hello')\nsys.exit(0)\n")
    mod = _load_pyw(pyw)
    try:
        rc = mod._run()
    except SystemExit as exc:            # console mode propagates SystemExit
        rc = exc.code
    assert rc == 0


def test_no_console_failure_shows_message_box_with_diagnostics(tmp_path, monkeypatch):
    pyw = _tmp_entry(
        tmp_path,
        "import sys\n"
        "print('airmesh started detached -> http://127.0.0.9:8090/')\n"
        "print('refusing to launch: port busy', file=sys.stderr)\n"
        "sys.exit(1)\n",
    )
    mod = _load_pyw(pyw)
    shown = []
    monkeypatch.setattr(mod, "_message_box", shown.append)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert mod._run() == 1
    assert len(shown) == 1
    assert "refusing to launch: port busy" in shown[0]
    # A nonzero int subclass can override __ne__/__int__; it must still exit
    # with its plain value and show exactly one failure dialog.
    for name, ne_body in (("false", "return False"), ("raises", "raise RuntimeError('ne')")):
        d = tmp_path / name
        d.mkdir()
        pyw2 = _tmp_entry(
            d,
            "import sys\n"
            "class Weird(int):\n"
            "    def __ne__(self, other):\n"
            f"        {ne_body}\n"
            "    def __int__(self):\n"
            "        raise RuntimeError('int')\n"
            "sys.exit(Weird(3))\n",
        )
        mod2 = _load_pyw(pyw2)
        shown2 = []
        monkeypatch.setattr(mod2, "_message_box", shown2.append)
        assert mod2._run() == 3, name
        assert len(shown2) == 1, name
        assert "exit code 3" in shown2[0], name


def test_no_console_success_shows_nothing(tmp_path, monkeypatch):
    pyw = _tmp_entry(tmp_path, "import sys\nprint('ok')\nsys.exit(0)\n")
    mod = _load_pyw(pyw)
    shown = []
    monkeypatch.setattr(mod, "_message_box", shown.append)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert mod._run() == 0
    assert shown == []


def test_no_console_exception_is_reported_as_failure(tmp_path, monkeypatch):
    pyw = _tmp_entry(tmp_path, "raise RuntimeError('boom')\n")
    mod = _load_pyw(pyw)
    shown = []
    monkeypatch.setattr(mod, "_message_box", shown.append)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert mod._run() == 1
    assert len(shown) == 1 and "RuntimeError: boom" in shown[0]


def test_console_mode_preserves_string_exit_message(tmp_path, capsys):
    # Console mode propagates the original SystemExit to CPython; compare the
    # real subprocess result of `desktop/airmesh.pyw` with `python airmesh.py`
    # byte-for-byte (status, stdout, stderr) for the SystemExit edge cases.
    import os
    import shutil
    import subprocess
    bodies = [
        "import sys\nsys.exit(0)\n",
        "import sys\nsys.exit()\n",
        "import sys\nsys.exit(3)\n",
        "import sys\nprint('ctx')\nsys.exit('bad launch: port busy')\n",
        "import sys\nsys.exit('')\n",
        "import sys\n"
        "class Bad:\n"
        "    def __str__(self):\n"
        "        raise RuntimeError('boom in str')\n"
        "sys.exit(Bad())\n",
        "import sys\n"
        "class Evil:\n"
        "    def __str__(self):\n"
        "        raise SystemExit(0)\n"
        "sys.exit(Evil())\n",
        "import sys\n"
        "class Liar:\n"
        "    @property\n"
        "    def __class__(self):\n"
        "        return int\n"
        "    def __str__(self):\n"
        "        return 'liar payload'\n"
        "sys.exit(Liar())\n",
    ]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for i, body in enumerate(bodies):
        direct = tmp_path / f"direct_{i}"
        wrapped = tmp_path / f"wrapped_{i}"
        direct.mkdir()
        wrapped.mkdir()
        (direct / "airmesh.py").write_text(body, encoding="utf-8")
        (wrapped / "airmesh.py").write_text(body, encoding="utf-8")
        (wrapped / "desktop").mkdir()
        shutil.copy2(PYW, wrapped / "desktop" / "airmesh.pyw")
        a = subprocess.run([sys.executable, "airmesh.py"], cwd=direct, env=env,
                           capture_output=True, text=True, timeout=30)
        b = subprocess.run([sys.executable, "desktop/airmesh.pyw"], cwd=wrapped, env=env,
                           capture_output=True, text=True, timeout=30)
        norm = lambda s, d: s.replace(str(d), "<dir>")  # traceback shows the temp dir
        assert (b.returncode, norm(b.stdout, wrapped), norm(b.stderr, wrapped)) == (
            a.returncode, norm(a.stdout, direct), norm(a.stderr, direct)), (i, body,
            (a.returncode, a.stdout, a.stderr), (b.returncode, b.stdout, b.stderr))
    pyw = _tmp_entry(tmp_path, "import sys\nprint('ctx')\nsys.exit('bad launch: port busy')\n")
    mod = _load_pyw(pyw)
    try:
        mod._run()
        raise AssertionError("console mode should propagate SystemExit")
    except SystemExit as exc:
        assert exc.code == "bad launch: port busy"


def test_no_console_unprintable_exit_payload_shows_fallback(tmp_path, monkeypatch):
    for raising in ("RuntimeError('boom in str')", "SystemExit(0)"):
        d = tmp_path / raising.split("(")[0]
        d.mkdir()
        pyw = _tmp_entry(
            d,
            "import sys\n"
            "class Bad:\n"
            "    def __str__(self):\n"
            f"        raise {raising}\n"
            "sys.exit(Bad())\n",
        )
        mod = _load_pyw(pyw)
        shown = []
        monkeypatch.setattr(mod, "_message_box", shown.append)
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)
        assert mod._run() == 1, raising
        assert len(shown) == 1, raising
        assert "exit code 1" in shown[0], raising


def test_no_console_string_exit_payload_keeps_message(tmp_path, monkeypatch):
    pyw = _tmp_entry(tmp_path, "import sys\nsys.exit('bad launch: port busy')\n")
    mod = _load_pyw(pyw)
    shown = []
    monkeypatch.setattr(mod, "_message_box", shown.append)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert mod._run() == 1
    assert len(shown) == 1 and "bad launch: port busy" in shown[0]
    # Non-integer payload spoofing __class__ as int must still be treated as a
    # non-integer exit value: status 1, one dialog carrying its message.
    d = tmp_path / "liar"
    d.mkdir()
    pyw2 = _tmp_entry(
        d,
        "import sys\n"
        "class Liar:\n"
        "    @property\n"
        "    def __class__(self):\n"
        "        return int\n"
        "    def __str__(self):\n"
        "        return 'liar payload'\n"
        "sys.exit(Liar())\n",
    )
    mod2 = _load_pyw(pyw2)
    shown2 = []
    monkeypatch.setattr(mod2, "_message_box", shown2.append)
    assert mod2._run() == 1
    assert len(shown2) == 1 and "liar payload" in shown2[0]


def test_empty_string_exit_payload_is_failure_not_success(tmp_path, monkeypatch):
    pyw = _tmp_entry(tmp_path, "import sys\nsys.exit('')\n")
    mod = _load_pyw(pyw)
    shown = []
    monkeypatch.setattr(mod, "_message_box", shown.append)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert mod._run() == 1
    assert len(shown) == 1
    assert "exit code 1" in shown[0]


def test_exit_code_mapping():
    mod = _load_pyw(PYW)
    assert mod._exit_code(SystemExit(0)) == 0
    assert mod._exit_code(SystemExit(3)) == 3
    assert mod._exit_code(SystemExit("error message")) == 1
    assert mod._exit_code(SystemExit("")) == 1
    assert mod._exit_code(SystemExit(None)) == 0

    class Weird(int):
        def __ne__(self, other):
            return False

        def __int__(self):
            raise RuntimeError("int")

    v = mod._exit_code(SystemExit(Weird(3)))
    assert v == 3 and type(v) is int
