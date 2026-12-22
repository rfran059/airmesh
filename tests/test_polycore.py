"""Tests for airmesh.polycore.polygonize."""

from __future__ import annotations

import numpy as np
import pytest

from airmesh.polycore import polygonize


def _delaunay(points: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    from scipy.spatial import Delaunay

    d = Delaunay(points)
    tris: list[tuple[int, int, int]] = []
    for tri in d.simplices:
        a, b, c = (int(x) for x in tri)
        pa, pb, pc = points[a], points[b], points[c]
        det = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if det < 0:
            b, c = c, b
        tris.append((a, b, c))
    return d, tris


def _rectangle_mesh(nx: int = 7, ny: int = 5) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    xs = np.linspace(0.0, 4.0, nx)
    ys = np.linspace(0.0, 3.0, ny)
    pts = np.array([(x, y) for y in ys for x in xs], dtype=float)
    tris: list[tuple[int, int, int]] = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            n0 = j * nx + i
            n1 = n0 + 1
            n2 = n0 + nx
            n3 = n2 + 1
            tris.append((n0, n1, n3))
            tris.append((n0, n3, n2))
    return pts, tris


def _edge_counts(tris, polys, leftover):
    counts: dict[tuple[int, int], int] = {}

    def key(a, b):
        return (a, b) if a < b else (b, a)

    for p in polys:
        n = len(p)
        for i in range(n):
            e = key(p[i], p[(i + 1) % n])
            counts[e] = counts.get(e, 0) + 1
    for t in leftover:
        a, b, c = t
        for e in (key(a, b), key(b, c), key(c, a)):
            counts[e] = counts.get(e, 0) + 1
    return counts


def _tri_edges(tris):
    out = []
    for a, b, c in tris:
        out.append({_key(a, b), _key(b, c), _key(c, a)})
    return out


def _key(a, b):
    return (a, b) if a < b else (b, a)


def _area2(pts, verts):
    p = pts[list(verts)]
    q = np.roll(p, -1, axis=0)
    return float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]))


def _check_mesh(xy, tris, polys, leftover, min_sides=4, max_sides=8):
    assert isinstance(polys, list)
    assert isinstance(leftover, list)
    n = len(xy)
    # Triangle coverage: every input triangle exactly once across polys and leftover.
    tri_set = {tuple(sorted(t)) for t in tris}
    covered = 0
    # Build polygon triangles by fan/ear decomposition using the original
    # triangulation: instead verify total area and edge counting.
    asserted_edges = set()
    for p in polys:
        assert min_sides <= len(p) <= max_sides, f"bad side count {len(p)}"
        assert len(set(p)) == len(p), "repeated vertex in polygon"
        assert all(0 <= v < n for v in p)
        assert _area2(xy, p) > 0, "polygon not CCW"
        m = len(p)
        pts = xy[list(p)]
        for i in range(m):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % m]
            e1 = b - a
            e2 = c - b
            assert e1[0] * e2[1] - e1[1] * e2[0] > 1e-11, f"polygon not strictly convex: {p}"

    for t in leftover:
        assert len(t) == 3
        assert _area2(xy, t) > 0, "leftover triangle not CCW"
        assert tuple(sorted(t)) in tri_set

    # Every original triangle accounted for: sum of areas of polygons and
    # leftover triangles equals total triangulation area, and each boundary
    # edge is used exactly once, each interior edge 0 or 2 times.
    total_area2 = sum(_area2(xy, t) for t in tris)
    poly_area2 = sum(_area2(xy, p) for p in polys) + sum(_area2(xy, t) for t in leftover)
    assert pytest.approx(poly_area2, rel=1e-9) == total_area2

    counts = _edge_counts(tris, polys, leftover)
    for e, ts in _edge_tris_map(tris).items():
        expected = 1 if len(ts) == 1 else 2
        got = counts.get(e, 0)
        if expected == 2:
            assert got in (0, 2), f"interior edge {e} appears {got} times"
        else:
            assert got == 1, f"boundary edge {e} appears {got} times"
    # No spurious edges.
    valid_edges = set(_edge_tris_map(tris))
    for e in counts:
        assert e in valid_edges, f"polygon has edge {e} not in triangulation"

    # Exact triangle partition: every triangle's centroid lies in exactly one
    # polygon, or the triangle is listed as leftover.
    leftover_set = {tuple(sorted(t)) for t in leftover}
    for t in tris:
        ct = tuple(sorted(t))
        if ct in leftover_set:
            continue
        cen = np.mean(xy[list(t)], axis=0)
        owners = 0
        for p in polys:
            if _point_in_convex(cen, xy[list(p)]):
                owners += 1
        assert owners == 1, f"triangle {t} covered by {owners} polygons"


def _point_in_convex(pt: np.ndarray, verts: np.ndarray) -> bool:
    n = len(verts)
    for i in range(n):
        a = verts[i]
        b = verts[(i + 1) % n]
        if (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]) < -1e-9:
            return False
    return True


def _edge_tris_map(tris):
    m: dict[tuple[int, int], list[int]] = {}
    for ti, (a, b, c) in enumerate(tris):
        for e in (_key(a, b), _key(b, c), _key(c, a)):
            m.setdefault(e, []).append(ti)
    return m


def test_rectangle_structured_mesh():
    xy, tris = _rectangle_mesh(8, 6)
    polys, leftover = polygonize(xy, tris)
    _check_mesh(xy, tris, polys, leftover)
    assert len(polys) > 0
    # Combined coverage is exact: reconstruct triangle partition from polygons
    # and leftover and compare areas/counts already done; also ensure polygons
    # are 4-8 sided and there are many quads/hexes.
    assert all(4 <= len(p) <= 8 for p in polys)
    # Most triangles are covered by polygons; sliver boundary triangles that
    # would create collinear (< strictly convex) corners may remain.
    assert len(leftover) < len(tris) // 3


def test_delaunay_rectangle_with_free_interior():
    rng = np.random.default_rng(7)
    # Convex hull points plus jittered interior points.
    hull = [(0.0, 0.0), (6.0, 0.0), (6.0, 4.0), (0.0, 4.0)]
    interior = []
    for i in range(1, 6):
        for j in range(1, 4):
            interior.append((i + rng.uniform(-0.25, 0.25), j * 4.0 / 4.0 + rng.uniform(-0.2, 0.2)))
    xy = np.array(hull + interior, dtype=float)
    _, tris = _delaunay(xy)
    polys, leftover = polygonize(xy, tris)
    _check_mesh(xy, tris, polys, leftover)
    assert len(polys) > 0
    assert len(polys) + len(leftover) <= len(tris)


def test_annulus_hole_ring_preserved():
    # Square with a central circular hole: remove triangles whose centroid is
    # inside the hole; the hole rim edges become boundary edges.
    rng = np.random.default_rng(3)
    pts = [(0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0)]
    for i in range(1, 9):
        for j in range(1, 9):
            pts.append((i + rng.uniform(-0.2, 0.2), j + rng.uniform(-0.2, 0.2)))
    xy = np.array(pts, dtype=float)
    _, all_tris = _delaunay(xy)
    hole_c = np.array([4.0, 4.0])
    tris = []
    for a, b, c in all_tris:
        cen = (xy[a] + xy[b] + xy[c]) / 3.0
        if np.linalg.norm(cen - hole_c) > 1.6:
            tris.append((a, b, c))
    # Hole boundary should exist and be a closed ring.
    emap = _edge_tris_map(tris)
    boundary = [e for e, ts in emap.items() if len(ts) == 1]
    assert len(boundary) > 4
    polys, leftover = polygonize(xy, tris)
    _check_mesh(xy, tris, polys, leftover)
    # Every boundary edge (outer box and hole) must appear exactly once.
    counts = _edge_counts(tris, polys, leftover)
    for e in boundary:
        assert counts.get(e, 0) == 1


def test_deterministic_and_input_not_mutated():
    xy, tris = _rectangle_mesh(6, 5)
    xy0 = xy.copy()
    tris0 = list(tris)
    p1, l1 = polygonize(xy, tris)
    p2, l2 = polygonize(xy, tris)
    assert p1 == p2 and l1 == l2
    assert np.array_equal(xy, xy0)
    assert tris == tris0


def test_single_triangle_leftover():
    xy = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    tris = [(0, 1, 2)]
    polys, leftover = polygonize(xy, tris)
    assert polys == []
    assert leftover == [(0, 1, 2)]


def test_seed_star_hexagon():
    # A single interior node of valence 6 surrounded by a ring forms one hexagon.
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    xy = np.vstack([[0.0, 0.0], ring])
    tris = [(0, 1 + i, 1 + (i + 1) % 6) for i in range(6)]
    # Ensure CCW orientation of each triangle.
    tris = [(a, b, c) if _area2(xy, (a, b, c)) > 0 else (a, c, b) for a, b, c in tris]
    polys, leftover = polygonize(xy, tris)
    assert leftover == []
    assert len(polys) == 1
    assert len(polys[0]) == 6
    _check_mesh(xy, tris, polys, leftover)


def test_min_sides_validation():
    xy = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    with pytest.raises(ValueError):
        polygonize(xy, [(0, 1, 2)], min_sides=2, max_sides=8)
    with pytest.raises(ValueError):
        polygonize(xy, [(0, 1, 2)], min_sides=6, max_sides=4)


def test_max_sides_cap_respected():
    rng = np.random.default_rng(11)
    pts = [(0.0, 0.0), (7.0, 0.0), (7.0, 5.0), (0.0, 5.0)]
    for i in range(1, 7):
        for j in range(1, 5):
            pts.append((i + rng.uniform(-0.25, 0.25), j + rng.uniform(-0.25, 0.25)))
    xy = np.array(pts, dtype=float)
    _, tris = _delaunay(xy)
    for hi in (4, 5, 6, 8):
        polys, leftover = polygonize(xy, tris, min_sides=4, max_sides=hi)
        _check_mesh(xy, tris, polys, leftover, max_sides=hi)
        assert all(len(p) <= hi for p in polys)


def test_quality_reports_polygon_side_histogram():
    from airmesh import quality
    xy = np.array([
        [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
        [3.0, 0.0], [3.5, 0.8660254], [3.0, 1.7320508],
        [2.0, 1.7320508], [1.5, 0.8660254], [2.0, 0.0],
    ])
    polys = [(0, 1, 2, 3), (4, 5, 6, 7, 8, 9)]
    m = quality.metrics(xy, np.zeros((0, 4), int), np.zeros((0, 3), int), polys)
    assert m["poly_sides_min"] == 4
    assert m["poly_sides_max"] == 6
    assert m["poly_sides_hist"] == {"4": 1, "6": 1}
    assert m["cell_types"] == {"tri": 0, "quad": 1, "penta": 0, "hex": 1, "septa": 0, "octa": 0}
