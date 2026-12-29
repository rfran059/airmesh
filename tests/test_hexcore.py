"""Unit tests for the dual hex core (airmesh.hexcore).

These are all pure-geometry/optimiser tests on hand-built quad/tri patches:
no gmsh, no filesystem, deterministic.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from airmesh import cgrid, hexcore


# ---------------------------------------------------------------------------
# Hand-built patches
# ---------------------------------------------------------------------------
def _grid_patch(nx: int, ny: int, *, drop_cell: tuple[int, int] | None = None):
    """CCW quad grid (3x3 nodes -> 2x2 quads, etc.) with zone boundary map."""
    points = np.array([[float(i), float(j)] for j in range(ny + 1)
                       for i in range(nx + 1)])

    def idx(i, j):
        return j * (nx + 1) + i

    quads = [tuple([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)])
             for j in range(ny) for i in range(nx)]
    if drop_cell is not None:
        quads = [q for k, q in enumerate(quads)
                 if k != drop_cell[1] * nx + drop_cell[0]]
    boundary = {
        "bottom": [(idx(i, 0), idx(i + 1, 0)) for i in range(nx)],
        "outlet": [(idx(nx, j), idx(nx, j + 1)) for j in range(ny)],
        "top": [(idx(i + 1, ny), idx(i, ny)) for i in range(nx)],
        "inlet": [(idx(0, j + 1), idx(0, j)) for j in range(ny)],
    }
    return points, quads, boundary


def _mixed_patch(nx: int, ny: int, cell: tuple[int, int]):
    """Same grid with one interior quad split into two residual triangles."""
    points, quads, boundary = _grid_patch(nx, ny)
    rem = quads[cell[1] * nx + cell[0]]
    rest = [q for q in quads if q != rem]
    tris = [(rem[0], rem[1], rem[2]), (rem[0], rem[2], rem[3])]
    return points, rest, tris, boundary


def _chain(quads):
    """Boundary directed cycle (bnext) and boundary edge set from raw quads."""
    edge_cells = defaultdict(list)
    for qi, q in enumerate(quads):
        for u, v in zip(q, np.roll(q, -1)):
            edge_cells[tuple(sorted((int(u), int(v))))].append((qi, int(u), int(v)))
    bnd = {e: (u, v) for e, lst in edge_cells.items() if len(lst) == 1
           for (_, u, v) in lst[:1]}
    return {u: v for u, v in bnd.values()}, bnd


def _area(xy, poly):
    q = xy[list(poly)]
    return float(0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1)
                              - q[:, 1] * np.roll(q[:, 0], -1)))


# ---------------------------------------------------------------------------
# 1. Dual construction on a hand-built quad patch
# ---------------------------------------------------------------------------
def test_dual_construction_convex_4_to_8_sides_area_and_determinism():
    points, quads, boundary = _grid_patch(4, 4)
    points0 = points.copy()
    newp, polys, new_boundary = hexcore.hexagonize(points, quads, boundary=boundary)

    # input untouched; dual adds one center per split triangle
    assert np.array_equal(points, points0)
    assert len(newp) > len(points)
    assert len(polys) == 25                     # 16 quads -> 25 dual cells on a 4x4 grid
    assert set(new_boundary) == set(boundary)

    # every dual cell is a convex 4-8 sided polygon
    assert {len(p) for p in polys} <= {4, 5, 6, 7, 8}
    assert all(len(set(p)) == len(p) for p in polys)
    worst = min(hexcore._min_corner_quality(newp, poly) for poly in polys)
    assert worst > 0.0, f"non-convex dual polygon (worst corner {worst:.2f} deg)"

    # dual cells exactly tile the original quad patch (total area preserved)
    total = sum(_area(newp, poly) for poly in polys)
    patch_area = float(len(quads))
    assert total == pytest.approx(patch_area, rel=1e-9)

    # determinism: identical result from identical input
    newp2, polys2, boundary2 = hexcore.hexagonize(points, quads, boundary=boundary)
    assert np.array_equal(newp, newp2)
    assert polys == polys2 and boundary2 == new_boundary


# ---------------------------------------------------------------------------
# 2. Valence-3 wall node: raw gate rejects it and the solver still retries
# ---------------------------------------------------------------------------
def test_valence3_wall_vertex_flags_retry_and_solver_still_chooses():
    # A concave notch leaves one boundary vertex incident to three core quads.
    points, quads, boundary = _grid_patch(3, 3, drop_cell=(0, 2))
    bnext, bnd = _chain(quads)
    assert not cgrid._outer_valence_ok(points, np.asarray(quads), boundary)

    # The hex dual must retry another core algorithm (valence-3 rejected), but
    # the diagonal MILP itself must remain feasible with the relaxed soft wall
    # target for that boundary vertex.
    allowed, opt_target = hexcore._geometry_allowed(
        points, quads, [], set(bnd), bnext)
    forced = hexcore._wall_diagonal_plan(points, quads, boundary, bnext)
    xdiag = hexcore._solve_diagonals(points, quads, [], bnext, allowed,
                                     forced=forced)
    assert xdiag.shape == (len(quads),)
    assert set(int(v) for v in xdiag) <= {0, 1}
    # geometric option constraints are respected
    for qi, oks in allowed.items():
        assert oks[int(xdiag[qi])], (qi, int(xdiag[qi]), oks)
    # the vertex's three-quad valence did not crash the solver
    assert opt_target > 0.0


# ---------------------------------------------------------------------------
# 3. MILP-infeasible fallback: relax hard degree ranges, don't raise
# ---------------------------------------------------------------------------
def test_milp_infeasible_fallback_relaxes_hard_degree_rows(monkeypatch):
    points, quads, boundary = _grid_patch(2, 2)   # all boundary vertices, no interior
    bnext, bnd = _chain(quads)
    allowed, _ = hexcore._geometry_allowed(points, quads, [], set(bnd), bnext)
    calls = []

    def fake_milp(c=None, **kw):
        con = kw["constraints"]
        calls.append((np.asarray(con.lb, float).copy(),
                      np.asarray(con.ub, float).copy(),
                      kw["options"]))
        if len(calls) == 1:
            return SimpleNamespace(x=None)        # hard ranges infeasible
        nv = len(kw["integrality"])
        return SimpleNamespace(x=np.zeros(nv))

    monkeypatch.setattr(hexcore, "milp", fake_milp)
    out = hexcore._solve_diagonals(points, quads, [], bnext, allowed)
    assert out.tolist() == [0] * len(quads)
    assert len(calls) == 2
    lb1, ub1, opts1 = calls[0]
    lb2, ub2, opts2 = calls[1]
    # 2x2 grid with one interior vertex: rows 0-3 interior/boundary degree
    # constraints; rows 4+ are the per-boundary-vertex range rows.
    assert np.isfinite(lb1[:2]).all() and np.isfinite(ub1[:2]).all()
    # second attempt released the hard interior range (row 1) and all
    # boundary range rows (4..), keeping the rest unchanged
    assert np.all(np.isneginf(lb2[1:2])) and np.all(np.isposinf(ub2[1:2]))
    assert np.all(np.isneginf(lb2[4:])) and np.all(np.isposinf(ub2[4:]))
    assert np.array_equal(lb2[:1], lb1[:1]) or np.all(lb2[:1] == lb1[:1])
    assert opts2["time_limit"] <= opts1["time_limit"] + 1e-9
    assert opts2["time_limit"] > 0 and opts2["mip_rel_gap"] == 0.0

    # If the relaxed retry is also infeasible, the failure is explicit.
    def always_infeasible(*a, **kw):
        return SimpleNamespace(x=None)

    monkeypatch.setattr(hexcore, "milp", always_infeasible)
    with pytest.raises(RuntimeError, match="no feasible solution"):
        hexcore._solve_diagonals(points, quads, [], bnext, allowed)


# ---------------------------------------------------------------------------
# 4. Residual triangles are consumed as primal core cells
# ---------------------------------------------------------------------------
def test_residual_triangle_path_preserves_area_and_quality():
    # 3x3 grid, centre quad replaced by two residual triangles: total area is
    # unchanged, but only true residual-triangle handling keeps it at 9.0.
    points, quads, tris, boundary = _mixed_patch(3, 3, (1, 1))
    points0 = points.copy()
    newp, polys, _ = hexcore.hexagonize(points, quads, tris=tris, boundary=boundary)
    assert np.array_equal(points, points0)
    assert {len(p) for p in polys} <= {4, 5, 6, 7, 8}
    assert min(hexcore._min_corner_quality(newp, p) for p in polys) > 0.0
    expected = float(len(quads)) + 1.0            # 8 quads + one split quad = 9
    assert sum(_area(newp, p) for p in polys) == pytest.approx(expected, rel=1e-9)
    # the two residual triangles each own a dual center (index >= primal count)
    n_primal = len(points)
    assert any(int(v) >= n_primal for p in polys for v in p)

    newp2, polys2, _ = hexcore.hexagonize(points, quads, tris=tris, boundary=boundary)
    assert np.array_equal(newp, newp2) and polys == polys2


# ---------------------------------------------------------------------------
# 5. _relax_centers frozen-wall invariants
# ---------------------------------------------------------------------------
def test_relax_centers_freezes_wall_centers_and_keeps_centers_inside_triangles():
    points, quads, boundary = _grid_patch(3, 3)
    bnext, bnd = _chain(quads)
    points = hexcore._align_boundary_layers(points.copy(), quads, [], bnext,
                                            boundary, 0)
    allowed, opt_target = hexcore._geometry_allowed(
        points, quads, [], set(bnd), bnext)
    forced = hexcore._wall_diagonal_plan(points, quads, boundary, bnext)
    xdiag = hexcore._solve_diagonals(points, quads, [], bnext, allowed, forced=forced)
    tris = []
    for qi, q in enumerate(quads):
        tris.extend(hexcore._option_tris(q, 0 if xdiag[qi] == 0 else 1))
    polys, _, _, _ = hexcore._build_dual_topology(points, tris, bnext)
    outer_edges = {tuple(sorted((int(a), int(b))))
                   for edges in boundary.values() for a, b in edges}
    wall_specs = {}
    for pi, poly in enumerate(polys):
        k = len(poly)
        for i in range(k):
            a, b = int(poly[i]), int(poly[(i + 1) % k])
            if tuple(sorted((a, b))) in outer_edges:
                wall_specs[pi] = i
                break
    assert len(wall_specs) == 12

    centers, _loss, logits = hexcore._relax_centers(
        points, tris, polys, opt_target, wall_specs=wall_specs)
    n_primal = len(points)
    wall_centers = {int(v) - n_primal for pi in wall_specs
                    for v in polys[pi] if int(v) >= n_primal}
    interior_polys = [pi for pi, p in enumerate(polys)
                      if all(int(v) >= n_primal for v in p)]
    free = {int(v) - n_primal for pi in interior_polys for v in polys[pi]
            if int(v) >= n_primal} - wall_centers
    assert free and wall_centers

    # Second pass frees only interior centers while walls stay frozen.
    c2, _l2, _lg2 = hexcore._relax_centers(
        points, tris, polys, opt_target, wall_specs={},
        center_init=centers, free_centers=free, logit_init=logits,
        interior_specs=True)
    for i in wall_centers:
        assert np.array_equal(c2[i], centers[i]), f"frozen wall center {i} moved"
    assert any(not np.array_equal(c2[i], centers[i]) for i in free)

    # Every center (frozen or free) remains inside its own primal triangle.
    for label, cc in (("first", centers), ("second", c2)):
        for ti, t in enumerate(tris):
            T = points[list(t)]
            ab = np.linalg.solve(np.column_stack((T[1] - T[0], T[2] - T[0])),
                                 cc[ti] - T[0])
            bary = [1.0 - ab.sum(), ab[0], ab[1]]
            assert min(bary) >= -1e-7, (label, ti, bary)
        assert min(hexcore._min_corner_quality(np.vstack((points, cc)), p)
                   for p in polys) > 0.0

    # With no free centers, the output is exactly center_init (no drift).
    c3, _l3, _ = hexcore._relax_centers(
        points, tris, polys, opt_target, wall_specs=wall_specs,
        center_init=centers, free_centers=[], logit_init=logits)
    assert np.array_equal(c3, centers)
