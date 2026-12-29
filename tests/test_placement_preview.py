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


def test_rotated_blunt_outline_uses_physical_chord_frame(tmp_path):
    pts = np.array([[1., .04], [.6, .08], [.12, .06], [0., 0.],
                    [.12, -.06], [.6, -.08], [.82, -.06], [1., -.02]])
    angle = np.deg2rad(17)
    c, s = np.cos(angle), np.sin(angle)
    path = tmp_path / "rotated.dat"
    np.savetxt(path, pts @ np.array([[c, s], [-s, c]]))
    outline, camber = placement_preview.reference_geometry(path, chord_mm=100, mirror=False)
    assert (outline[0] + outline[-2]) / 2 == pytest.approx([100, 0], abs=1e-9)
    assert camber[-1] == pytest.approx([100, 0], abs=1e-9)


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


def test_svg_stacked_panels_stack_vertically_with_larger_type():
    import xml.etree.ElementTree as ET

    from airmesh import placement_preview

    contour = np.array([[10., 0.], [0., 0.], [5., 2.], [10., 0.]])
    svg, _ = placement_preview.svg([contour], stacked=True)
    root = ET.fromstring(svg)
    # stacked canvas: single column, ~1.16:1 tall, panels share x origin
    assert root.get('viewBox') == '0 0 760 888'
    panels = root.findall('{http://www.w3.org/2000/svg}g')
    assert len(panels) == 2
    t0, t1 = panels[0].get('transform'), panels[1].get('transform')
    assert t0 != t1
    # both panels start at the left margin (x=8); the zoom panel sits below
    assert t0.startswith('translate(8.0,') and t1.startswith('translate(8.0,')
    assert float(t1.split(',')[1].rstrip(')')) > float(t0.split(',')[1].rstrip(')'))
    # tick labels use the larger stacked size (11 units, not 8)
    assert 'font-size="11.0"' in svg
    assert 'font-size="12.5"' in svg


def test_self_intersects_matches_pairwise_reference():
    """The vectorized spline simplicity check must agree with the original
    pairwise _segments_cross algorithm on randomized + adversarial inputs
    (collinear runs, touching/backtracking segments, multiple scales)."""
    from airmesh import spline as sp

    def reference(pts, closed):
        n = len(pts)
        if n < 4:
            return False
        eps = 1e-12 * max(sp._chord(pts) ** 2, 1e-30)
        segs = [(pts[i], pts[i + 1]) for i in range(n - 1)]
        if closed:
            segs.append((pts[-1], pts[0]))
        m = len(segs)
        for i in range(m):
            a, b = segs[i]
            for j in range(i + 2, m):
                if closed and i == 0 and j == m - 1:
                    continue
                c, d = segs[j]
                if sp._segments_cross(a, b, c, d, eps):
                    return True
        return False

    rng = np.random.default_rng(7)
    for trial in range(200):
        n = int(rng.integers(4, 40))
        pts = rng.normal(size=(n, 2)) * rng.choice([1.0, 100.0, 0.01])
        r = trial % 4
        if r == 1:
            ang = np.sort(rng.uniform(0, 2 * np.pi, n))
            rad = 1 + rng.random(n) * 0.3
            pts = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
        elif r == 2:
            pts = np.array([[0., 0.], [1., 0.], [2., 0.], [2., 1.],
                            [1., 1.], [1., 0.], [0., 1.]])
            n = len(pts)
        elif r == 3:
            pts[:3] = [[0., 0.], [2., 0.], [1., 0.]]
        for closed in (True, False):
            assert sp._self_intersects(pts, closed) == reference(pts, closed), \
                f"trial {trial} closed={closed}"


def test_self_intersects_multichunk_matches_reference():
    """Multi-chunk paths: with a tiny chunk budget the loop iterates many
    chunks — chunk indexing, cross-chunk exclusions and detection of an
    intersection that only appears in a later chunk must all agree with
    the pairwise reference."""
    from airmesh import spline as sp

    def reference(pts, closed):
        n = len(pts)
        if n < 4:
            return False
        eps = 1e-12 * max(sp._chord(pts) ** 2, 1e-30)
        segs = [(pts[i], pts[i + 1]) for i in range(n - 1)]
        if closed:
            segs.append((pts[-1], pts[0]))
        m = len(segs)
        for i in range(m):
            a, b = segs[i]
            for j in range(i + 2, m):
                if closed and i == 0 and j == m - 1:
                    continue
                c, d = segs[j]
                if sp._segments_cross(a, b, c, d, eps):
                    return True
        return False

    rng = np.random.default_rng(11)
    for trial in range(120):
        n = int(rng.integers(12, 30))
        pts = rng.normal(size=(n, 2))
        if trial % 3 == 1:
            ang = np.sort(rng.uniform(0, 2 * np.pi, n))
            rad = 1 + rng.random(n) * 0.3
            pts = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
        elif trial % 3 == 2:
            # crossing pair buried late in the polyline
            pts[-3:] = [[0., 0.], [2., 2.], [0., 2.]]
            pts[-1] = [2., 0.]
        for closed in (True, False):
            # budget 8 pairs/chunk -> chunk size 1 for these m: worst case
            assert sp._self_intersects(pts, closed, chunk_budget=8) == \
                reference(pts, closed), f"trial {trial} closed={closed}"


def test_self_intersects_late_chunk_and_closed_adjacency():
    """Deterministic multi-chunk cases: (a) a crossing whose lower segment
    index falls in a later chunk than the budget allows in one block;
    (b) a clean closed loop whose first/last segments share only the
    closing vertex (must NOT be flagged); (c) a closed loop where the
    closing segment crosses an early segment (must be flagged)."""
    from airmesh import spline as sp

    # (a) long clean chain, then a bowtie at the very end: (40,0)->(42,2)
    # crosses (40,2)->(42,0) two segments later (non-adjacent pair)
    pts = [[float(i), 3.0] for i in range(40)]
    pts += [[40., 0.], [42., 2.], [40., 2.], [42., 0.]]
    poly = np.array(pts)
    assert sp._self_intersects(poly, False, chunk_budget=16)
    assert sp._self_intersects(poly, True, chunk_budget=16)

    # (b) clean closed square-ish loop: first/last adjacency is innocent
    loop = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    assert not sp._self_intersects(loop, True, chunk_budget=4)
    assert not sp._self_intersects(loop, False, chunk_budget=4)

    # (c) closing segment runs back across the first segment
    bad = np.array([[0., 0.], [2., 0.], [2., 1.], [1., -1.]])
    assert sp._self_intersects(bad, True, chunk_budget=4)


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
                     headers={"host": "127.0.0.1:8090"},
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
                     headers={"host": "127.0.0.1:8090"},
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
