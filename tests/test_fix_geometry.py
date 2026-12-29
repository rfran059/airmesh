"""Regression tests for the geometry / IO fixes.

Covers io_airfoil (tables, TE joint, comments, blunt faces, self-intersection,
zero-length surfaces), placement (validation, mirror, no memoisation, main-chord
scaling, dedupe tolerance), placement_preview (zoom bounds, clip ids), spline
(TE join orientation), quality (gates, NaN guards, from_gmsh blocks) and sizing
(integral layers, ValueError on bad numerics).
"""

from __future__ import annotations

import numpy as np
import pytest

from airmesh import io_airfoil as io, placement, placement_preview as preview
from airmesh import quality, settings_doc, sizing, spline
from helpers import fixture

NACA = fixture("naca2405.txt")


def _write(path, rows):
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _selig_rows(n=60, blunt=0.0):
    """(x, upper, lower) table rows for a symmetric section, optional blunt TE."""
    x = np.linspace(0.0, 1.0, n)
    half = 0.1 * np.sin(np.pi * x) ** 0.9
    up = half.copy()
    lo = -half.copy()
    if blunt > 0:
        up[-1] = blunt / 2.0
        lo[-1] = -blunt / 2.0
    return [f"{a:.6f}, {b:.6f}, {c:.6f}" for a, b, c in zip(x, up, lo)]


# --------------------------------------------------------------------- io_airfoil
def test_three_column_x_upper_lower_table_builds_one_selig_loop(tmp_path):
    p = _write(tmp_path / "table.txt", _selig_rows())
    f = io.load(p)
    # 60 stations per surface sharing the LE row: 2*60-1 points
    assert len(f.coords) == 2 * 60 - 1
    assert f.closed_te and f.te_gap == 0.0
    assert f.chord == pytest.approx(1.0, rel=1e-6)
    assert f.le == pytest.approx([0.0, 0.0], abs=1e-9)
    assert f.te_mid == pytest.approx([1.0, 0.0], abs=1e-9)
    assert f.coords[:, 1].max() > 0.05 and f.coords[:, 1].min() < -0.05
    assert any("upper, lower" in n or "Selig" in n for n in f.notes)


def test_three_column_table_with_blunt_te_reports_its_gap(tmp_path):
    p = _write(tmp_path / "blunt_table.txt", _selig_rows(blunt=0.02))
    f = io.load(p)
    assert not f.closed_te
    assert f.te_gap == pytest.approx(0.02, rel=1e-6)
    assert f.te_mid == pytest.approx([1.0, 0.0], abs=1e-9)


def test_plain_xyz_three_column_still_drops_the_constant_axis(tmp_path):
    # x, y, z=0: not a table (one column is constant)
    base = io.load(NACA)
    rows = [f"{x:.6f}, {y:.6f}, 0" for x, y in base.coords]
    f = io.load(_write(tmp_path / "xyz.txt", rows))
    assert f.closed_te and f.chord == pytest.approx(100.0, rel=1e-6)
    assert any("dropped column 3" in n for n in f.notes)


def test_join_not_at_chordwise_extreme_is_rotated_not_accepted(tmp_path):
    base = io.load(NACA)
    unique = base.coords[:-1]
    rolled = np.roll(unique, 40, axis=0)           # starts mid-upper surface
    loop = np.vstack([rolled, rolled[:1]])         # closed, join is interior
    f = io.load(_write(tmp_path / "rolled.txt",
                       [f"{x:.6f}, {y:.6f}" for x, y in loop]))
    assert f.closed_te
    assert f.te_mid == pytest.approx(base.te_mid, abs=1e-5)
    assert f.chord == pytest.approx(base.chord, rel=1e-5)
    assert any("chordwise extreme" in n for n in f.notes)


def test_open_contour_with_interior_endpoints_is_rejected(tmp_path):
    base = io.load(NACA)
    # rotated order with the closure duplicate missing: the trailing edge is
    # interior, so neither endpoint is the chordwise extreme
    rolled = np.roll(base.coords[:-1], -40, axis=0)
    p = _write(tmp_path / "open_interior.txt", [f"{x:.6f} {y:.6f}" for x, y in rolled])
    with pytest.raises(ValueError, match="trailing edge"):
        io.load(p)


def test_trailing_comments_d_exponents_and_skipped_rows(tmp_path):
    rows = ["NACA 2405  x  upper  lower", "second header line"]
    for i, line in enumerate(_selig_rows(n=40)):
        x, up, lo = (float(v) for v in line.split(","))
        rows.append(f"{x:.6f}, {up:.6E} {lo:.6E}".replace("E", "D")
                    + f"  # station {i}")
    p = _write(tmp_path / "comments.txt", rows)
    f = io.load(p)
    assert f.chord == pytest.approx(1.0, rel=1e-5)
    assert len(f.coords) == 2 * 40 - 1
    assert any("skipped 2 non-numeric row" in n for n in f.notes)


def test_comment_markers_and_delimiters():
    assert io._numbers("1,2;3 \t4  # note") == [1.0, 2.0, 3.0]
    assert io._numbers("1.5D-3 2.0d+2, 3") == pytest.approx([0.0015, 200.0, 3.0])
    assert io._numbers("0.5 0.25 // comment") == [0.5, 0.25]
    assert io._numbers("0.5 0.25 % comment") == [0.5, 0.25]
    assert io._numbers("1t2 3") is None            # 't' is not a delimiter
    assert io._numbers("1\\2 3") is None


def test_closed_loop_with_blunt_te_face_measures_the_face(tmp_path):
    base = io.load(NACA)
    c = base.coords[:-1].copy()
    c[-1] = c[-1] + np.array([0.0, -0.2])          # open the TE into a face
    loop = np.vstack([c, c[:1]])                   # closed back at the upper TE
    f = io.load(_write(tmp_path / "closed_blunt.txt",
                       [f"{x:.6f}, {y:.6f}" for x, y in loop]))
    face = float(np.hypot(*(c[0] - c[-1])))
    assert not f.closed_te
    assert f.te_gap == pytest.approx(face, rel=1e-4)
    assert f.te_mid == pytest.approx(0.5 * (c[0] + c[-1]), abs=1e-4)
    up, lo = f.split()
    assert lo[-1] == pytest.approx(c[-1], abs=1e-5)  # physical lower TE kept


def test_self_intersecting_contour_is_rejected_without_spline(tmp_path):
    base = io.load(NACA)
    c = base.coords.copy()
    i = int(np.argmin(np.abs(c[: base.le_index, 0] - 40.0)))
    c[i, 1] = -c[i, 1] - 2.0                       # upper crosses the lower side
    p = _write(tmp_path / "crossed.txt", [f"{x:.6f} {y:.6f}" for x, y in c])
    with pytest.raises(ValueError, match="self-intersect"):
        io.load(p)


def test_airfoil_fit_and_scaling_guards():
    base = io.load(NACA)
    with pytest.raises(ValueError):
        base.scaled_to(0.0)
    with pytest.raises(ValueError):
        base.scaled_to(float("nan"))
    bad = io.Airfoil(name="bad", coords=base.coords, chord=0.0, closed_te=True, te_gap=0.0)
    with pytest.raises(ValueError, match="chord"):
        bad.scaled_to(100.0)


def test_zero_length_surface_is_rejected():
    z = io.Airfoil(name="z", coords=np.zeros((5, 2)), chord=1.0,
                   closed_te=True, te_gap=0.0)
    with pytest.raises(ValueError, match="zero length"):
        io.resample(z)


def test_split_strips_closure_duplicate_and_full_split_restores_it():
    base = io.load(NACA)
    up, lo = base.split()
    assert not np.array_equal(lo[-1], up[0])        # no duplicate TE station
    assert np.array_equal(lo[-1], base.coords[-2])
    up, lo = base.full_split()
    assert np.array_equal(lo[-1], base.coords[-1])  # TE station restored
    # an explicitly zero-gap blunt contour flagged closed_te=False still strips
    open_blunt = io.Airfoil(name="b", coords=np.array(base.coords), chord=base.chord,
                            closed_te=False, te_gap=0.0)
    _, lo2 = open_blunt.split()
    assert not np.array_equal(lo2[-1], lo2[0])
    assert len(lo2) == len(lo) - 1


def test_resample_derives_closure_from_the_actual_endpoints(tmp_path):
    blunt = io.load(fixture("open_blunt_te.txt"))
    r = io.resample(blunt, close_te=False)
    assert not r.closed_te
    assert r.te_gap == pytest.approx(float(np.hypot(*(r.coords[0] - r.coords[-1]))), rel=1e-9)
    assert r.te_gap > 0
    closed = io.resample(blunt, close_te=True)
    assert closed.closed_te and closed.te_gap == 0.0
    sharp = io.resample(io.load(NACA), close_te=False)
    assert sharp.closed_te and sharp.te_gap == 0.0   # coincides -> still closed


# --------------------------------------------------------------------- placement
def _spec(path=NACA, **kw):
    base = dict(chord_mm=100.0, aoa_deg=0.0, n_per_surface=40)
    base.update(kw)
    return placement.ElementSpec(path=str(path), **base)


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf"), True])
def test_prepare_rejects_bad_chord_mm(bad):
    with pytest.raises(ValueError, match="chord_mm"):
        placement.prepare(_spec(chord_mm=bad))


@pytest.mark.parametrize("key", ["dx_c", "dy_c", "pivot_frac"])
def test_prepare_rejects_non_finite_offsets(key):
    with pytest.raises(ValueError, match=key):
        placement.prepare(_spec(**{key: float("nan")}))
    with pytest.raises(ValueError, match=key):
        placement.prepare(_spec(**{key: "abc"}))


@pytest.mark.parametrize("gap", [-0.01, 0.0501, 0.2, float("nan")])
def test_prepare_rejects_te_gap_out_of_range(gap):
    with pytest.raises(ValueError, match="te_gap_c"):
        placement.prepare(_spec(te_gap_c=gap))


def test_prepare_accepts_te_gap_bounds():
    for gap in (0.0, 0.05):
        foil = placement.prepare(_spec(te_gap_c=gap))
        assert foil.chord == pytest.approx(100.0, rel=1e-6)


def test_mirror_values_are_validated():
    sign = placement.camber_sign(io.load(NACA))
    as_drawn = placement.prepare(_spec(mirror=False)).coords
    for value, flipped in (("true", True), ("True", True), (True, True),
                           ("false", False), ("False", False), (False, False),
                           (None, False), ("auto", sign > 0), ("AUTO", sign > 0)):
        foil = placement.prepare(_spec(mirror=value))
        assert foil.chord == pytest.approx(100.0, rel=1e-6)
        if flipped:
            assert np.allclose(foil.coords[:, 0], as_drawn[:, 0])
            assert np.allclose(foil.coords[:, 1], -as_drawn[:, 1])
        else:
            assert np.allclose(foil.coords, as_drawn)
    for bad in ("left", "maybe", 2, 0.5, []):
        with pytest.raises(ValueError, match="mirror"):
            placement.prepare(_spec(mirror=bad))


def test_prepare_does_not_memoise_geometry_on_the_spec():
    spec = _spec()
    first = placement.prepare(spec)
    assert spec.foil is None                       # caller stores the result
    spec.chord_mm = 250.0
    second = placement.prepare(spec)
    assert second.chord == pytest.approx(250.0, rel=1e-6)
    assert first.chord == pytest.approx(100.0, rel=1e-6)
    assert second is not first


def test_relative_gaps_scale_by_the_main_chord():
    main = _spec(chord_mm=200.0, n_per_surface=30)
    rel = _spec(chord_mm=80.0, mode="relative", anchor="tail", dx_c=0.5, dy_c=0.0,
                aoa_deg=0.0, n_per_surface=30)
    # element 2 sits behind element 1 only if 0.5 is taken ×200 (main), not ×80
    placed = placement.place([main, rel])
    main_pts, rel_pts = placed
    trail = main_pts[main_pts[:, 0].max() == main_pts[:, 0]]
    lead2 = rel_pts[int(np.argmin(rel_pts[:, 0]))]
    assert lead2[0] > trail[:, 0].max() + 79.0     # ~ +100 mm, not +40 mm
    assert lead2[0] == pytest.approx(trail[:, 0].max() + 100.0, abs=1.0)
    text = settings_doc._position(1, rel)
    assert "× main chord" in text and "previous chord" not in text


def test_camber_sign_is_zero_inside_tolerance():
    x = np.linspace(0, 1, 81)
    half = 0.1 * np.sin(np.pi * x)
    sym = np.vstack([np.column_stack([x[::-1], half[::-1]]),
                     np.column_stack([x[1:], -half[1:]])])   # TE -> upper -> LE -> lower
    fa = io.Airfoil(name="sym", coords=sym, chord=1.0, closed_te=True, te_gap=0.0)
    assert placement.camber_sign(fa) == 0.0
    cam = sym.copy()
    cam[:, 1] += 0.05 * np.sin(np.pi * cam[:, 0])   # integral camber, same ends
    fc = io.Airfoil(name="cam", coords=cam, chord=1.0, closed_te=True, te_gap=0.0)
    assert placement.camber_sign(fc) == 1.0
    fi = io.Airfoil(name="inv", coords=cam * [1, -1], chord=1.0, closed_te=True, te_gap=0.0)
    assert placement.camber_sign(fi) == -1.0


def test_dedupe_tolerance_uses_the_bbox_diagonal_not_x_extent():
    # chord along y: x extent is ~0, so an x-extent tolerance collapses and the
    # near-duplicate survives; the diagonal-scaled tolerance removes it.
    y = np.linspace(0, 100.0, 21)
    loop = np.column_stack([0.05 * np.sin(np.pi * y / 100.0), y])
    loop[-1] = loop[0]                              # closed loop
    with_dup = np.insert(loop, 5, loop[4] + np.array([1e-6, 1e-6]), axis=0)
    out = placement._dedupe(with_dup)
    assert len(out) == len(loop)
    steps = np.hypot(*np.diff(out, axis=0).T)
    assert steps.min() > 1e-4


# --------------------------------------------------------------------- preview
def test_preview_zoom_includes_the_outline_when_both_are_drawn():
    ang = np.linspace(0, 2 * np.pi, 40)
    ring = np.column_stack([50 + 20 * np.cos(ang), 20 * np.sin(ang)])
    outline = ring + np.array([3000.0, 0.0])       # far away from the element

    def zoom_polyline(markup):
        tail = markup.split('<g clip-path="url(#p_zoom_', 1)[1]
        return tail.split('<polyline points="', 1)[1].split('"', 1)[0]

    alone, meta_alone = preview.svg([ring])
    both, meta_both = preview.svg([ring], outline=outline)
    assert meta_both["outline"] is True and meta_alone["outline"] is False
    assert zoom_polyline(alone) != zoom_polyline(both)


def test_preview_clip_path_ids_are_unique_per_render():
    ring = np.column_stack([np.cos(np.linspace(0, 6.2, 20)) * 50,
                            np.sin(np.linspace(0, 6.2, 20)) * 8])
    a, _ = preview.svg([ring])
    b, _ = preview.svg([ring])
    assert 'id="p_full_' in a and a != b
    ids_a = {tok.split('"')[1] for tok in a.split("<clipPath id=")[1:]}
    ids_b = {tok.split('"')[1] for tok in b.split("<clipPath id=")[1:]}
    assert len(ids_a) == 2 and len(ids_b) == 2 and not (ids_a & ids_b)


# --------------------------------------------------------------------- spline
def test_spline_orient_closed_rotates_an_interior_join_to_the_te():
    base = io.load(NACA)
    body = np.roll(base.coords[:-1], -60, axis=0)
    b2, le, te = spline._orient_closed(body)
    assert te == pytest.approx(base.te_mid, abs=1e-6)
    assert b2[le] == pytest.approx(base.le, abs=1e-6)
    # the same contour through the public resample path still smooths cleanly
    closed = np.vstack([body, body[:1]])
    out = spline.resample(closed, n=600)
    assert out.shape[1] == 2 and np.all(np.isfinite(out))


def test_spline_rejects_a_join_that_is_neither_nose_nor_te():
    base = io.load(NACA)
    body = np.roll(base.coords[:-1], -60, axis=0)
    b2, le, te = spline._orient_closed(body)
    far = np.linalg.norm(b2 - te, axis=1).max()
    assert np.linalg.norm(te - b2[le]) == pytest.approx(far, rel=1e-9)


# --------------------------------------------------------------------- quality
def test_gate_as_dict_replaces_non_finite_values():
    g = quality.Gate("x", float("nan"), float("inf"), False)
    d = g.as_dict()
    assert d["value"] is None and d["limit"] is None and d["ok"] is False
    g2 = quality.Gate("y", 0.5, 0.2, True)
    assert g2.as_dict()["value"] == 0.5 and g2.as_dict()["limit"] == 0.2


def test_polygon_summary_is_nan_safe():
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [np.nan, 0.5]])
    polys = [np.array([0, 1, 4, 3]), np.array([0, 1, 2, 3])]
    s = quality.polygon_summary(xy, polys)
    # the NaN corner scores as a failure (-1 sj, 0 deg) and nothing non-finite
    # reaches the JSON summary
    assert s["cgrid_core_poly_sj"] == pytest.approx(-1.0)
    assert s["cgrid_core_poly_min_angle"] == pytest.approx(0.0)
    assert s["cgrid_core_poly_nonfinite"] == 0
    for v in s.values():
        assert np.isfinite(v)


def test_quad_min_angle_gives_zero_for_a_zero_length_edge():
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    ang = quality.quad_min_angle(xy, np.array([[0, 1, 2, 1]]))
    assert ang.shape == (1,)
    assert ang[0] == pytest.approx(0.0)


class _Mesh:
    def __init__(self, types, tags, nodes, coords):
        self.types, self.tags, self.nodes, self.coords = types, tags, nodes, coords

    def getElements(self, dim):
        return self.types, self.tags, self.nodes

    def getNodes(self):
        n = len(self.coords) // 3
        return np.arange(1, n + 1), self.coords, None


class _Model:
    def __init__(self, mesh):
        self.mesh = mesh


class _Gmsh:
    def __init__(self, mesh):
        self.model = _Model(mesh)


def _fake_gmsh(types, tags, nodes, coords):
    return _Gmsh(_Mesh(types, tags, nodes, coords))


_COORDS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [2, 0, 0], [2, 1, 0]], dtype=float).ravel()


def test_from_gmsh_accumulates_every_block():
    g = _fake_gmsh([3, 3], [np.array([10]), np.array([20])],
                   [np.array([1, 2, 3, 4]), np.array([2, 5, 6, 3])], _COORDS)
    m = quality.from_gmsh(g, 2)
    assert m["quads"] == 2 and m["cells"] == 2 and m["nodes"] == 6
    assert m["min_sj"] == pytest.approx(1.0)


def test_from_gmsh_rejects_mismatched_element_tags():
    g = _fake_gmsh([3], [np.array([10, 11])], [np.array([1, 2, 3, 4])], _COORDS)
    with pytest.raises(ValueError, match="element tag"):
        quality.from_gmsh(g, 2)


def test_from_gmsh_rejects_incomplete_cell_blocks():
    g = _fake_gmsh([3], [np.array([10])], [np.array([1, 2, 3])], _COORDS)
    with pytest.raises(ValueError, match="multiple of 4"):
        quality.from_gmsh(g, 2)


def test_evaluate_fails_when_cgrid_metrics_are_missing():
    rep = quality.evaluate({"quads": 100, "tris": 0}, "hex_penta")
    assert not rep.passed
    failed = {g.name: g for g in rep.gates if not g.ok}
    assert "layer and fan-ring min sj" in failed
    assert "fan-tip min sj" in failed
    assert "missing" in failed["layer and fan-ring min sj"].detail
    assert "missing" in failed["fan-tip min sj"].detail
    for gate in rep.as_dict()["gates"]:
        assert gate["value"] is None or np.isfinite(gate["value"])


def test_evaluate_rejects_unknown_topology():
    with pytest.raises(ValueError, match="topology must be one of"):
        quality.evaluate({"quads": 1}, "bogus")


# --------------------------------------------------------------------- sizing
def test_sizing_layers_must_be_an_integral_number():
    for bad in (2.5, True, False, 0, -3, "8"):
        with pytest.raises(ValueError):
            sizing.solve(sizing.Flow(), y_plus=1.0, layers=bad)


def test_sizing_rejects_bad_numerics_with_valueerror():
    with pytest.raises(ValueError, match="growth"):
        sizing.solve(sizing.Flow(), y_plus=1.0, growth=float("nan"))
    with pytest.raises(ValueError, match="growth"):
        sizing.solve(sizing.Flow(), y_plus=1.0, growth="fast")
    with pytest.raises(ValueError, match="surface_spacing_mm"):
        sizing.solve(sizing.Flow(), y_plus=1.0, surface_spacing_mm=0.0)
    with pytest.raises(ValueError, match="surface_spacing_mm"):
        sizing.solve(sizing.Flow(), y_plus=1.0, surface_spacing_mm=float("inf"))
    for flow in (sizing.Flow(rho=None), sizing.Flow(U="x"), sizing.Flow(chord_mm=True),
                 sizing.Flow(T_c="cold")):
        with pytest.raises(ValueError):
            sizing.solve(flow)
