"""Up to seven airfoil elements are accepted (backend, placement, UI, docs).

The limit is a single constant, ``airmesh.topology.MAX_ELEMENTS``; the upload
endpoint, placement and the C-grid builder all read it, and static/app.js
mirrors it for the browser. These regressions pin 7 as accepted and 8 as
rejected with the right message so a future edit cannot silently drift.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from airmesh import mesher, placement, topology

ROOT = Path(__file__).resolve().parents[1]


def _wing(path: Path, chord: float = 100.0, n: int = 60) -> Path:
    """Write a closed NACA-00xx contour (Selig order) as 'x y' rows."""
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


def test_limit_constant_is_seven():
    assert topology.MAX_ELEMENTS == 7


def test_upload_accepts_seven_files_and_rejects_eight(tmp_path):
    from fastapi.testclient import TestClient

    from airmesh import api

    client = TestClient(api.app)
    files = [_wing(tmp_path / f"foil{i}.txt") for i in range(8)]

    ok = [("files", (f.name, f.read_bytes(), "text/plain")) for f in files[:7]]
    r = client.post("/api/upload", files=ok, headers={"host": "127.0.0.1:8090"})
    assert r.status_code == 200, r.text
    assert len(r.json()["files"]) == 7

    too_many = [("files", (f.name, f.read_bytes(), "text/plain")) for f in files]
    r = client.post("/api/upload", files=too_many, headers={"host": "127.0.0.1:8090"})
    assert r.status_code == 400
    assert r.json()["detail"] == "upload 1 to 7 coordinate files"


def test_placement_accepts_seven_and_rejects_eight(tmp_path):
    files = [_wing(tmp_path / f"foil{i}.txt") for i in range(8)]
    specs7 = [placement.ElementSpec(path=str(f), chord_mm=100.0,
                                    aoa_deg=0.0, dx_c=2.0 * i)
              for i, f in enumerate(files[:7])]
    pts = placement.place(specs7)
    assert len(pts) == 7
    assert all(p.ndim == 2 and p.shape[1] == 2 for p in pts)

    specs8 = [placement.ElementSpec(path=str(f), chord_mm=100.0, aoa_deg=0.0)
              for f in files]
    with pytest.raises(ValueError, match=r"airmesh supports 1-7 elements"):
        placement.place(specs8)


def test_cgrid_builder_rejects_eight_elements_before_gmsh(tmp_path):
    elems = [np.zeros((4, 2)) for _ in range(8)]
    with pytest.raises(ValueError, match=r"C-grid requires 1 to 7 elements"):
        mesher.build(elems, mesher.MeshParams(topology="triangular"))


def test_ui_and_readme_are_aligned_with_seven():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "const MAX_ELEMENTS = 7;" in js
    assert "> MAX_ELEMENTS" in js
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "1–7 files" in html
    readme = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    assert "Upload 1–7 coordinate files" in readme
    assert "1–7 elements are supported" in readme
    assert "Element limit is seven" in readme


def test_docs_cover_every_topology_alias_and_layout_module():
    docs = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    root = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/README.md" in root
    for mode in topology.TOPOLOGIES:
        assert f"`{mode}`" in docs, mode
    for alias in topology._ALIASES:
        assert f"`{alias}`" in docs, alias
    layout = docs.split("## Layout", 1)[1]
    for module in ("hexcore.py", "hexpenta.py", "hexjunction.py",
                   "settings_doc.py", "topology.py"):
        assert f"airmesh/{module}" in layout, module
    assert "rbf70" not in docs and "C:\\Users\\" not in docs
