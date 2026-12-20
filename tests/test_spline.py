"""Tests for the interpolating spline outline (airmesh.spline).

The contract: the returned outline passes through every input point, keeps the
trailing-edge cusp, never folds, and closes an open contour with exactly one
straight bridge.  The BE122 fixture is the real-world coarse-file case.
"""

from pathlib import Path

import numpy as np
import pytest

from airmesh import io_airfoil as io, mesher, placement, sizing, spline

FIXTURE = (Path.home() / "Documents/Highlander Racing/26E-Aerodynamics"
           / "Wing Coords/xflr5/BE122 125.dat")
BE183_FIXTURE = (Path.home() / "hermes workspace" / "Benzing_Airfoils"
                 / "txt" / "Be_183-056.txt")
BE183_055_FIXTURE = (Path.home() / "hermes workspace" / "Benzing_Airfoils"
                     / "txt" / "Be_183-055.txt")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _section(n: int = 60, te_half_slope: float = 0.10) -> np.ndarray:
    """A closed TE-first section with a finite TE cusp (default ~11.4 deg)."""
    def half(x):
        # zero at both ends; finite slope at the TE gives the cusp, while the
        # sqrt term rounds the nose
        return 0.12 * np.sqrt(np.clip(x, 0.0, 1.0)) * (1.0 - x) \
            + te_half_slope * x * (1.0 - x)

    x = np.linspace(1.0, 0.0, n)
    upper = np.column_stack([x, half(x)])
    xl = np.linspace(0.0, 1.0, n)[1:]
    lower = np.column_stack([xl, -half(xl)])
    return np.vstack([upper, lower])


def _cusp_deg(contour: np.ndarray) -> float:
    """Included angle between the two surfaces at a TE-first closed contour."""
    p = np.asarray(contour, dtype=float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    v1 = p[1] - p[0]
    v2 = p[-1] - p[0]
    c = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on(a, b, c, eps):
    return (min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps)


def _crosses(p1, p2, p3, p4, eps):
    d1, d2 = _cross(p3, p4, p1), _cross(p3, p4, p2)
    d3, d4 = _cross(p1, p2, p3), _cross(p1, p2, p4)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and \
       ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)):
        return True
    return ((abs(d1) <= eps and _on(p3, p4, p1, eps))
            or (abs(d2) <= eps and _on(p3, p4, p2, eps))
            or (abs(d3) <= eps and _on(p1, p2, p3, eps))
            or (abs(d4) <= eps and _on(p1, p2, p4, eps)))


def _self_intersects(pts: np.ndarray) -> bool:
    """Independent segment test (no bounding boxes): closed polygon."""
    p = np.asarray(pts, dtype=float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    n = len(p)
    eps = 1e-12 * max(float(np.ptp(p[:, 0])) ** 2, 1e-30)
    segs = [(p[i], p[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _crosses(*segs[i], *segs[j], eps):
                return True
    return False


def _curvature(p: np.ndarray) -> np.ndarray:
    v1 = p[1:-1] - p[:-2]
    v2 = p[2:] - p[1:-1]
    cr = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    denom = np.hypot(*v1.T) * np.hypot(*v2.T) * np.hypot(*(p[2:] - p[:-2]).T)
    return 2.0 * cr / np.maximum(denom, 1e-30)


def _leading_turn_deg(points: np.ndarray, index: int | None = None) -> float:
    """Included angle at the leading edge of a closed wall contour."""
    p = np.asarray(points, dtype=float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    i = (int(index) if index is not None
         else int(np.argmin(np.linalg.norm(p, axis=1))))
    a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
    u, v = a - b, c - b
    cosp = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(cosp, -1.0, 1.0))))


# --------------------------------------------------------------------------
# (a) interpolation: every input point is on the output
# --------------------------------------------------------------------------
def test_every_input_point_lies_on_the_output():
    raw = _section(41)
    out = spline.resample(raw, samples_per_edge=3)
    chord = float(np.ptp(raw[:, 0]))
    d = np.hypot(out[:, None, 0] - raw[None, :, 0],
                 out[:, None, 1] - raw[None, :, 1]).min(axis=0)
    assert np.all(d <= 1e-9 * chord), f"worst point is {d.max():.3e} chord off"


def test_output_order_and_sense_follow_the_input():
    raw = _section(37)
    out = spline.resample(raw, samples_per_edge=2)
    # TE first, upper surface, LE, lower surface, TE: the input's sense survives
    # (x falls from the TE to the LE, then rises).
    assert np.allclose(out[0], raw[0])
    assert np.allclose(out[-1], raw[0])
    le_out = int(np.argmin(out[:, 0]))
    le_in = int(np.argmin(raw[:, 0]))
    assert np.allclose(out[le_out], raw[le_in])
    # reversed input keeps its (reversed) sense instead of being silently flipped
    rev = spline.resample(raw[::-1], samples_per_edge=2)
    assert np.allclose(rev[0], raw[0])
    assert np.allclose(rev[-1], raw[0])
    # the reversed sense really is kept: it leaves the TE on the lower surface
    assert out[1, 1] > 0 > rev[1, 1]


# --------------------------------------------------------------------------
# (b) sharp trailing edge
# --------------------------------------------------------------------------
def test_te_cusp_is_preserved_and_is_first_and_last_point():
    raw = _section(51, te_half_slope=0.12)
    expect = _cusp_deg(raw)
    out = spline.resample(raw, samples_per_edge=4)
    got = spline.describe(raw, samples_per_edge=4)["te_cusp_deg"]
    assert got == pytest.approx(expect, abs=2.0), (expect, got)
    assert np.allclose(out[0], raw[0], atol=0, rtol=0)
    assert np.allclose(out[-1], raw[0], atol=0, rtol=0)
    assert _cusp_deg(out) == pytest.approx(expect, abs=2.0)


# --------------------------------------------------------------------------
# (c) no folding
# --------------------------------------------------------------------------
def test_outline_does_not_self_intersect():
    for n in (25, 41, 80):
        out = spline.resample(_section(n), samples_per_edge=4)
        assert not _self_intersects(out), f"n={n} folded"


def test_folded_input_is_refused():
    # a square with a back-track along one edge is a T-junction / overlap
    bad = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [1.0, 2.0],
                    [0.0, 2.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="self-intersect"):
        spline.resample(bad, samples_per_edge=2)


def test_consecutive_duplicates_are_dropped():
    raw = _section(30)
    dup = np.repeat(raw, 2, axis=0)          # every point twice
    out = spline.resample(dup, samples_per_edge=2)
    assert np.all(np.diff(out, axis=0) != 0)
    assert not _self_intersects(out)


def test_n_smaller_than_knots_is_refused():
    raw = _section(30)
    with pytest.raises(ValueError, match="smaller than"):
        spline.resample(raw, n=10)


def test_n_returns_the_requested_number_of_output_points():
    raw = _section(30)
    # Closed adaptive nose refinement has its own floor (765 here); above it n
    # is exact.  An open contour has no adaptive floor, so n is exact directly.
    closed = spline.resample(raw, n=800)
    assert len(closed) == 800
    assert np.allclose(closed[0], closed[-1])
    open_out = spline.resample(raw[:-1], n=151)
    assert len(open_out) == 151
    assert np.allclose(open_out[0], open_out[-1])
    assert np.allclose(open_out[-2], raw[-2])   # straight TE bridge kept
    tiny = spline.resample(raw, n=80)
    assert len(tiny) >= 80


def test_output_over_the_validation_budget_is_refused():
    """An outline larger than the checks can certify must not be returned.

    The old code silently skipped the fold/deviation checks above 4001/5000
    points and handed back an unvalidated outline; now it fails closed.
    """
    raw = _section(30)
    with pytest.raises(ValueError, match="4001") as ei:
        spline.resample(raw, n=4002)
    assert "5000" in str(ei.value)                 # both thresholds documented
    with pytest.raises(ValueError, match="validation budget"):
        spline.resample(raw, samples_per_edge=200)  # ~29 * 200 >> budget


def test_a_budget_sized_outline_still_validates():
    raw = _section(30)
    out = spline.resample(raw, n=3900)             # under the 4001-point budget
    assert len(out) <= spline.MAX_SELF_INTERSECT_POINTS
    assert not _self_intersects(out[:-1])


# --------------------------------------------------------------------------
# (d) open contour -> exactly one straight bridge
# --------------------------------------------------------------------------
def test_open_contour_gets_one_straight_bridge():
    raw = _section(35)
    open_raw = raw[:-1]                       # first != last
    assert not np.allclose(open_raw[0], open_raw[-1])
    out = spline.resample(open_raw, samples_per_edge=3)
    info = spline.describe(open_raw, samples_per_edge=3)
    assert info["bridged"] is True and info["closed"] is False
    assert np.allclose(out[0], open_raw[0])
    assert np.allclose(out[-1], open_raw[0])
    # the two original endpoints survive and the bridge is the segment between them
    assert np.allclose(out[-2], open_raw[-1])
    occurrences = int(np.isclose(out[:, 0], open_raw[0, 0], atol=0, rtol=0).sum())
    assert occurrences == 2, "the start point must appear exactly twice"
    # no interior sample was inserted on the bridge: it is one straight segment
    bridge = out[-1] - out[-2]
    body = out[:-1]
    def cross2(a, b):
        return a[0] * b[1] - a[1] * b[0]
    on_bridge = [i for i, p in enumerate(body[:-1])
                 if abs(cross2(bridge, p - out[-2])) < 1e-12
                 and 0 < np.dot(p - out[-2], bridge) < np.dot(bridge, bridge)]
    assert not on_bridge


# --------------------------------------------------------------------------
# (e) BE122 fixture: monotone arclength, nose curvature maximum
# --------------------------------------------------------------------------
@pytest.mark.skipif(not FIXTURE.is_file(), reason="BE122 fixture not available")
def test_be122_resample_is_smooth_with_nose_curvature_maximum():
    raw = io.load(FIXTURE).coords
    out = spline.resample(raw, samples_per_edge=4)
    seg = np.hypot(*np.diff(out, axis=0).T)
    assert np.all(seg > 0), "repeated/zero-length segment"
    assert np.all(np.diff(np.r_[0.0, np.cumsum(seg)]) > 0)
    k = _curvature(out)
    assert np.all(np.isfinite(k))
    nose = int(np.argmax(np.linalg.norm(out - out[0], axis=1)))
    peak = int(np.argmax(k))
    chord = float(np.ptp(raw[:, 0]))
    assert np.isfinite(k[peak]) and k[peak] > 0
    assert np.linalg.norm(out[peak] - out[nose]) < 0.03 * chord, (
        f"curvature peak {np.linalg.norm(out[peak] - out[nose]) / chord:.3f} "
        "chord from the nose")
    # the smooth outline stays within 1 % chord of the input polyline
    def seg_dist(p, a, b):
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-30), 0, 1)
        return np.hypot(*(a + t * ab - p))
    dev = max(min(seg_dist(p, raw[i], raw[i + 1]) for i in range(len(raw) - 1))
              for p in out)
    assert dev < 0.01 * chord, f"max deviation {dev / chord:.3%} chord"


# --------------------------------------------------------------------------
# (f) open/blunt trailing-edge files: fit surfaces, not the closure segment
# --------------------------------------------------------------------------
def _write_blunt_te_file(path: Path) -> np.ndarray:
    # _section() is a sharp closed loop with identical TE endpoints; split the
    # endpoints vertically to make a small blunt/open TE like Benzing .dat.
    raw = _section(24).copy()
    raw[0, 1] = 0.002
    raw[-1, 1] = -0.001
    path.write_text(
        "Be-like blunt TE\n" + "\n".join(f"{x:.10f} {y:.10f}" for x, y in raw),
        encoding="utf-8")
    return raw


def test_open_blunt_te_spline_keeps_te_face_out_of_cubic_fit(tmp_path):
    path = tmp_path / "blunt_te.dat"
    raw = _write_blunt_te_file(path)
    foil = io.load(path)
    assert foil.closed_te is False and foil.te_gap > 0.0
    # io.load closes the open contour by appending the upper TE point.
    assert np.allclose(foil.coords[-1], foil.coords[0])

    placement._smooth_file.cache_clear()
    version = (path.stat().st_mtime_ns, path.stat().st_size)
    out = placement._smooth_file(path, version, 1)

    assert out.ndim == 2 and len(out) > len(raw)
    assert np.all(np.isfinite(out))
    # The two physical TE endpoints survive, followed by the straight bridge.
    assert np.allclose(out[0], raw[0], atol=1e-10)
    assert np.allclose(out[-2], raw[-1], atol=1e-10)
    assert np.allclose(out[-1], raw[0], atol=1e-10)
    assert not _self_intersects(out[:-1])

    spec = placement.ElementSpec(path=str(path), spline=True, spline_density=1)
    prepared = placement.prepare(spec)
    assert prepared.coords.shape[0] > len(raw)
    assert np.all(np.isfinite(prepared.coords))


def test_open_sparse_outline_refines_as_surface_points_increase(tmp_path):
    """A sparse open blunt-TE section used to plateau at its knot count with
    Smooth outline ON: raising Surface pts from 18 to 30 returned the same
    34-point polygon.  The spline is now sampled at 4x Surface pts per side,
    so stations and curve detail grow with the control."""
    path = tmp_path / "blunt_te.dat"
    raw = _write_blunt_te_file(path)
    counts = []
    for n in (18, 30, 60):
        spec = placement.ElementSpec(path=str(path), spline=True,
                                     spline_density=1, n_per_surface=n)
        prepared = placement.prepare(spec)
        counts.append(len(prepared.coords))
        assert len(prepared.coords) == 8 * n - 1          # 2 * (4n) - 1
        assert len(prepared.coords) > len(raw)
        assert not _self_intersects(prepared.coords[:-1])
    assert counts[0] < counts[1] < counts[2], counts


@pytest.mark.skipif(not BE183_055_FIXTURE.is_file(),
                    reason="Be 183-055 Benzing fixture not available")
def test_be183_055_surface_points_refine_mesh_outline():
    """The operator's sparse 33-point open-TE file: 18 -> 30 -> 40 Surface pts
    must increase the wall stations instead of staying at 33 spline knots."""
    counts = []
    for n in (18, 30, 40):
        spec = placement.ElementSpec(
            path=str(BE183_055_FIXTURE), chord_mm=100.0, spline=True,
            spline_density=1, n_per_surface=n, nose_cluster=0.3)
        prepared = placement.prepare(spec)
        counts.append(len(prepared.coords))
        assert len(prepared.coords) == 8 * n - 1, counts
    assert counts == [143, 239, 319], counts


def test_open_blunt_te_close_keeps_a_sharp_cusp_at_dense_spacing(tmp_path):
    """Closing an open TE must move the surface endpoints to their midpoint
    *before* cosine resampling. Moving them after sampling leaves the nearest
    stations on the old endpoints and makes a kink: at 18 Surface pts with
    Smooth outline on (143 stations, nose_cluster 1.0) Be 183-055 hit
    'C-grid contour must start and end at a sharp trailing edge'."""
    path = tmp_path / "blunt_te.dat"
    _write_blunt_te_file(path)
    for smooth in (True, False):
        spec = placement.ElementSpec(path=str(path), chord_mm=100.0,
                                     spline=smooth,
                                     spline_density=1 if smooth else 0,
                                     n_per_surface=18, nose_cluster=1.0,
                                     close_te=True)
        prepared = placement.prepare(spec)
        p = prepared.coords
        t = np.diff(p, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        assert float(np.dot(t[-1], t[0])) < -0.5, smooth
        # The real cusp check in cgrid (oriented CCW) must accept it.
        from airmesh import cgrid
        wall, _, _, _ = cgrid._wall_frame(p)
        assert len(wall) == len(p)


@pytest.mark.skipif(not BE183_055_FIXTURE.is_file(),
                    reason="Be 183-055 Benzing fixture not available")
def test_be183_055_stock_18_builds_every_cgrid_topology():
    """Stock 18 Surface pts, Smooth outline on: the default quad + Geometry
    layers (promoted to cgrid_quad), plain cgrid, cgrid_quad and cgrid_blocks
    must all build instead of failing the sharp trailing-edge check."""
    spec = placement.ElementSpec(
        path=str(BE183_055_FIXTURE), chord_mm=100.0, spline=True,
        spline_density=1, n_per_surface=18, nose_cluster=1.0)
    pts = placement.place([spec])
    s = sizing.solve(sizing.Flow(U=15.0, chord_mm=100.0), y_plus=2.0,
                     layers=4, growth=1.2)
    for topology, layered in (("quad", True), ("cgrid", False),
                              ("cgrid_quad", False), ("cgrid_blocks", False)):
        params = mesher.MeshParams(
            topology=topology, layered_core=layered, dy1_mm=s.dy1_mm,
            layers=4, growth=1.2, max_size_mm=25.0, min_size_mm=0.05)
        result = mesher.build(pts, params)
        assert result.metrics["inverted"] == 0, topology
        assert result.passed, (topology, result.gates)


@pytest.mark.skipif(not BE183_FIXTURE.is_file(),
                    reason="Be 183-056 Benzing fixture not available")
def test_be183_056_sparse_blunt_te_prepares_with_spline():
    placement._smooth_file.cache_clear()
    spec = placement.ElementSpec(path=str(BE183_FIXTURE), spline=True,
                                 spline_density=1)
    prepared = placement.prepare(spec)
    assert prepared.coords.shape[0] > 30
    assert np.all(np.isfinite(prepared.coords))
    assert not _self_intersects(prepared.coords[:-1])


# --------------------------------------------------------------------------
# option wiring: default off, and off is exactly the old contour
# --------------------------------------------------------------------------
def test_element_spec_defaults_off_and_off_matches_legacy(tmp_path):
    from airmesh import runner

    pts = _section(41) * 100.0
    path = tmp_path / "section.dat"
    path.write_text("\n".join(f"{x:.10f} {y:.10f}" for x, y in pts),
                    encoding="utf-8")

    # build_elements: no density and no flag means off (0 = the imported points)
    specs = runner.build_elements({"elements": [{"path": str(path)}], "mesh": {}})
    assert specs[0].spline is False and specs[0].spline_density == 0
    # One airfoil: Surface pts set the wall density, so the number is derived
    # (1 = the spline, no edge subdivision) whatever the payload asked for.
    derived = runner.build_elements({"elements": [
        {"path": str(path), "spline": True, "spline_density": 9}], "mesh": {}})
    assert derived[0].spline is True and derived[0].spline_density == 1
    # A stack keeps the requested density: there it is how the wall gets more points
    # than the files carry.
    second = tmp_path / "section2.dat"
    second.write_text((tmp_path / "section.dat").read_text(encoding="utf-8"),
                      encoding="utf-8")
    stack = runner.build_elements({"elements": [
        {"path": str(path), "spline_density": 4},
        {"path": str(second), "spline_density": 4}], "mesh": {}})
    assert [s.spline_density for s in stack] == [4, 4]
    assert [s.spline for s in stack] == [True, True]
    # density 0 on a stack switches the spline off
    off = runner.build_elements({"elements": [
        {"path": str(path), "spline_density": 0},
        {"path": str(second), "spline_density": 0}], "mesh": {}})
    assert [s.spline for s in off] == [False, False]

    # and with the option off, prepare() is byte-identical to the default path
    legacy = placement.prepare(placement.ElementSpec(path=str(path)))
    explicit = placement.prepare(placement.ElementSpec(path=str(path), spline=False))
    assert np.array_equal(legacy.coords, explicit.coords)


# --------------------------------------------------------------------------
# (f) end-to-end BE122 100/85 structured build with the spline on
# --------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.skipif(not FIXTURE.is_file(), reason="BE122 fixture not available")
def test_be122_single_element_structured_builds_with_spline(tmp_path):
    from airmesh import mesher

    specs = [
        placement.ElementSpec(str(FIXTURE), chord_mm=100.0, aoa_deg=0.0,
                              n_per_surface=80, spline=True, spline_density=3),
    ]
    elements = placement.place(specs)
    # the spline really is in the contour handed to the mesher: more stations
    # than the plain 2*80, and no fold
    assert len(elements[0]) >= 150
    assert not _self_intersects(elements[0])

    params = mesher.MeshParams(topology="cgrid_blocks", dy1_mm=0.009617,
                               layers=16, cgrid_wake_columns=16,
                               cgrid_block_rows=56, inlet_c=2, outlet_c=4,
                               top_c=2, bottom_c=2)
    path = tmp_path / "be122_spline.msh"
    result = mesher.build_and_write(elements, params, path)
    assert path.exists() and path.stat().st_size > 1000
    assert result.passed, result.gates
    assert result.metrics["inverted"] == 0


# --------------------------------------------------------------------------
# (g) preserve the imported leading-edge knot and avoid folding inflation
# --------------------------------------------------------------------------
@pytest.mark.skipif(not FIXTURE.is_file(), reason="BE122 fixture not available")
@pytest.mark.parametrize("surface,density", [(90, 10), (32, 16)])
def test_be122_dense_spline_does_not_fold_20_inflation_layers(surface, density):
    from airmesh import cgrid, mesher, quality

    contour = placement.place([placement.ElementSpec(
        str(FIXTURE), chord_mm=100.0, n_per_surface=surface,
        spline=True, spline_density=density)])[0]
    p = mesher.MeshParams(topology="cgrid_quad", dy1_mm=0.014357271075025874,
                          layers=20, growth=1.1, cgrid_wake_columns=20)
    wall, outward, downstream, _ = cgrid._wall_frame(contour)
    xy, quads, *_ = cgrid._structured(wall, outward, downstream, p)
    assert len(quads) == (len(wall) - 1) * 20 + 390
    assert quality.quad_sj(xy, quads).min() > 0


# The LE knot used for upper/lower splitting is the imported LE, not min-x
# --------------------------------------------------------------------------
@pytest.mark.skipif(not FIXTURE.is_file(), reason="BE122 fixture not available")
def test_be122_spline_keeps_the_imported_leading_edge_for_splitting():
    for n, density in ((32, 16), (48, 12)):
        element = placement.place([placement.ElementSpec(
            str(FIXTURE), chord_mm=100.0, n_per_surface=n, spline=True,
            spline_density=density, mirror="auto")])[0]
        le_index = int(np.argmin(np.linalg.norm(element, axis=1)))
        assert np.allclose(element[le_index], 0.0, atol=1e-9)
        turn = _leading_turn_deg(element, le_index)
        assert turn > 160.0, (
            f"n={n} density={density}: leading edge turn is only {turn:.1f} deg")