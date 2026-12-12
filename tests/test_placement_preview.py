"""Placement preview: coordinate-only render + independent outline overlay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from airmesh import api, placement_preview


def _wing(path: Path, chord: float = 100.0, n: int = 60, camber: float = 0.0) -> Path:
    """Write a closed NACA-00xx contour (Selig order); ``camber`` bows the mean line up."""
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    mean = camber * 4.0 * x * (1.0 - x)          # positive = camber above the chord
    upper = np.column_stack([x, yt + mean])
    lower = np.column_stack([x[::-1], mean[::-1] - yt[::-1]])
    pts = np.vstack([upper, lower[1:]]) * chord
    # Selig: TE -> upper -> LE -> lower -> TE
    pts = np.vstack([pts[-1], pts[:-1]])
    path.write_text("\n".join(f"{p[0]:.6f} {p[1]:.6f}" for p in pts), encoding="utf-8")
    return path


def test_svg_panels_are_independent_and_well_formed():
    import xml.etree.ElementTree as ET

    from airmesh import placement_preview

    contour = np.array([[10., 0.], [0., 0.], [5., 2.], [10., 0.]])
    svg, _ = placement_preview.svg([contour])
    # svg is generated in-process from this fixed numeric fixture, not read from a file.
    root = ET.fromstring(svg)
    panels = root.findall('{http://www.w3.org/2000/svg}g')
    assert len(panels) == 2
    assert panels[0].get('transform') != panels[1].get('transform')


def test_outline_defaults_to_origin_and_unit_chord(tmp_path):
    f = _wing(tmp_path / "wing.txt")
    pts = placement_preview.outline_points(f)
    assert pts[:, 0].min() == pytest.approx(0.0, abs=1e-9)
    assert pts[:, 0].max() == pytest.approx(1.0, abs=1e-9)
    assert np.hypot(*pts[np.argmin(pts[:, 0])]) == pytest.approx(0.0, abs=1e-9)


def test_outline_scales_and_offsets_about_origin(tmp_path):
    f = _wing(tmp_path / "wing.txt")
    pts = placement_preview.outline_points(f, chord_mm=240.0, dx_mm=10.0,
                                           dy_mm=-5.0, aoa_deg=0.0)
    le = pts[np.argmin(pts[:, 0])]
    assert le == pytest.approx([10.0, -5.0], abs=1e-6)
    assert np.ptp(pts[:, 0]) == pytest.approx(240.0, rel=1e-3)
    turned = placement_preview.outline_points(f, chord_mm=240.0, aoa_deg=90.0)
    te = 0.5 * (turned[0] + turned[-1])
    assert te[0] == pytest.approx(0.0, abs=1e-6)
    assert te[1] == pytest.approx(240.0, rel=1e-3)


def test_outline_follows_the_same_orientation_rule_as_the_elements(tmp_path):
    """A camber-up file is mounted camber-down, like the meshed wing beside it."""
    from airmesh import placement

    f = _wing(tmp_path / "cambered.txt", camber=0.06)
    asdrawn = placement_preview.outline_points(f, chord_mm=100.0, mirror=None)
    auto = placement_preview.outline_points(f, chord_mm=100.0, mirror="auto")
    forced = placement_preview.outline_points(f, chord_mm=100.0, mirror=True)

    assert asdrawn[:, 1].mean() > 0
    assert auto[:, 1].mean() < 0
    np.testing.assert_allclose(auto, forced)
    np.testing.assert_allclose(asdrawn[:, 0], auto[:, 0])      # chord unchanged

    spec = placement.ElementSpec(str(f), chord_mm=100.0, aoa_deg=0.0,
                                 pivot_frac=0.0, mirror="auto")
    wall = placement.prepare(spec).coords
    assert np.sign(auto[:, 1].mean()) == np.sign(wall[:, 1].mean())


def test_domain_box_matches_mesher_rule():
    e = np.array([[0.0, 0.0], [240.0, 20.0], [240.0, -20.0], [0.0, 0.0]])
    box = placement_preview.domain_box([e], {"inlet_c": 2, "outlet_c": 4,
                                             "top_c": 2, "bottom_c": 2})
    assert box == pytest.approx((-480.0, -500.0, 1200.0, 500.0))


@pytest.fixture()
def client():
    return TestClient(api.app)


def test_placement_preview_endpoint_returns_svg(client, tmp_path):
    f = _wing(tmp_path / "wing.txt")
    body = {"elements": [{"path": str(f), "chord_mm": 240.5, "aoa_deg": 4.0,
                          "n_per_surface": 40, "mode": "absolute"}],
            "mesh": {"inlet_c": 2, "outlet_c": 4, "top_c": 2, "bottom_c": 2}}
    r = client.post("/api/placement-preview", json=body)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/json")
    data = r.json()
    assert data["svg"].startswith("<svg")
    assert "full domain" in data["svg"] and "stack region" in data["svg"]
    assert "E1" in data["svg"]
    assert data["outline"] is False
    d = data["domain_mm"]
    assert d[0] < d[2] and d[1] < d[3]          # (x0,y0,x1,y1), never swapped
    assert (d[2] - d[0]) > (d[3] - d[1])        # wider than tall for this domain


def test_placement_preview_with_outline_is_visual_only(client, tmp_path):
    f = _wing(tmp_path / "wing.txt")
    up = client.post("/api/upload-outline",
                     files={"file": ("outline.txt", f.read_bytes(), "text/plain")})
    assert up.status_code == 200, up.text
    o = up.json()
    assert o["path"].endswith("outline.txt")

    body = {"elements": [{"path": str(f), "chord_mm": 240.5, "n_per_surface": 40}],
            "mesh": {},
            "outline": {"path": o["path"], "chord_mm": 200.0,
                        "dx_mm": 5.0, "dy_mm": 2.0, "aoa_deg": 3.0}}
    r = client.post("/api/placement-preview", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["outline"] is True
    assert "outline (visual only)" in data["svg"]


def test_outline_upload_strips_directory_from_name(client, tmp_path):
    f = _wing(tmp_path / "wing.txt")
    up = client.post("/api/upload-outline",
                     files={"file": ("../../evil.txt", f.read_bytes(), "text/plain")})
    assert up.status_code == 200, up.text
    p = Path(up.json()["path"])
    assert p.name == "evil.txt"
    assert p.parent.parent.name == "uploads"     # stayed inside runs/uploads/<tmp>


def test_placement_preview_rejects_missing_elements_and_bad_outline(client):
    assert client.post("/api/placement-preview", json={"elements": []}).status_code == 400
    body = {"elements": [{"path": "does/not/exist.txt", "chord_mm": 100}],
            "outline": {"path": "also/missing.txt"}}
    assert client.post("/api/placement-preview", json=body).status_code == 400
