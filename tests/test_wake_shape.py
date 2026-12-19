import numpy as np
import pytest

from airmesh import mesher, runner, sizefield, wake


def _element():
    # Closed outline, TE midpoint at (100, 0), LE at (0, 0).
    return np.array([[100.0, 0.0], [50.0, 10.0], [0.0, 0.0],
                     [50.0, -10.0], [100.0, 0.0]])


def _mask(points, **kw):
    pts = np.asarray(points, float)
    return sizefield.wake_band_mask(
        pts[:, 0], pts[:, 1], [_element()], chord=100.0, **kw)


def test_wake_widths_legacy_flare_and_explicit_pair():
    # Legacy Gmsh field: width grows 0.10 chord per chord downstream, so
    # 0.25 at the TE reaches 0.45 after two chords.
    legacy = mesher.MeshParams(wake=True, wake_length_c=2.0, wake_width_c=0.25)
    legacy.validate()
    assert legacy.wake_widths_c() == pytest.approx((0.25, 0.45))
    explicit = mesher.MeshParams(wake=True, wake_start_c=-0.25,
                                 wake_width_start_c=0.0, wake_width_end_c=0.2,
                                 wake_length_c=1.0)
    explicit.validate()
    assert explicit.wake_widths_c() == pytest.approx((0.0, 0.2))


@pytest.mark.parametrize("kw, match", [
    (dict(wake_length_c=0.0, wake_width_start_c=0.25, wake_width_end_c=0.25), "Wake length"),
    (dict(wake_length_c=1e-12, wake_width_start_c=0.25, wake_width_end_c=0.25), "Wake length"),
    (dict(wake_start_c=6.0), "Wake start offset"),
    (dict(wake_start_c=-6.0), "Wake start offset"),
    (dict(wake_width_start_c=-0.1), "non-negative"),
    (dict(wake_width_end_c=float("nan")), "non-negative"),
    (dict(wake_width_end_c=1e-9), "at least"),
    (dict(wake_width_start_c=0.0, wake_width_end_c=0.0), "both be zero"),
])
def test_wake_validation_rejects_bad_shapes(kw, match):
    with pytest.raises(ValueError, match=match):
        mesher.MeshParams(wake=True, **kw).validate()


@pytest.mark.parametrize("kw", [
    dict(wake_length_c=25.0, wake_width_c=0.25),
    dict(wake_length_c=0.0, wake_width_c=0.25),
    dict(wake_length_c=2.0, wake_width_c=0.00005),
    dict(wake_length_c=0.0005, wake_width_c=0.0),
])
def test_legacy_only_wake_keeps_previously_usable_finite_values(kw):
    p = mesher.MeshParams(wake=True, **kw)
    p.validate()
    assert p.wake_widths_c() == pytest.approx(
        (kw.get("wake_width_c", 0.25),
         kw.get("wake_width_c", 0.25) + 0.10 * kw["wake_length_c"]))
    # The new explicit-shape bounds still apply once a new control is used.
    explicit = mesher.MeshParams(wake=True, wake_width_start_c=kw["wake_width_c"],
                                 wake_width_end_c=kw["wake_width_c"], **{
                                     k: v for k, v in kw.items() if k != "wake_width_c"})
    with pytest.raises(ValueError):
        explicit.validate()


def test_explicit_short_wide_band_has_independent_axial_bounds():
    p = mesher.MeshParams(wake=True, wake_length_c=0.5,
                          wake_width_start_c=0.25, wake_width_end_c=0.25,
                          wake_thickness_c=0.1)
    expr = mesher.wake_math_expression((100.0, 0.0), (0.0, 0.0), p, 100.0)
    ns = {"__builtins__": {}, "max": max, "abs": abs}
    # Locally generated arithmetic formula, not external input.
    val = lambda x, y: eval(expr, ns, {"x": float(x), "y": float(y)})
    # Immediately inside and outside both axial boundaries: full refinement
    # (negative) ends exactly at the boundary; just outside is only in the
    # configured transition (0 < value < wake_thickness_c), never full.
    assert val(100.001, 0) < 0.0
    assert 0.0 < val(99.999, 0) < p.wake_thickness_c
    assert val(149.999, 0) < 0.0
    assert 0.0 < val(150.001, 0) < p.wake_thickness_c
    assert val(161.0, 0) > p.wake_thickness_c
    assert val(89.0, 0) > p.wake_thickness_c
    assert val(120.0, 0) < 0.0
    assert val(120.0, 30.0) > 0.0
    # The old additive cutoff at x=151 mm (1 mm past the configured end)
    # evaluates to -0.15 (full refinement); the new field is positive there.
    old_additive_at_151 = (0.0 - 0.25 * 100.0 + 10.0 * 1.0) / 100.0
    assert old_additive_at_151 < 0.0 < val(151.0, 0.0)


def test_legacy_wake_field_matches_historical_formula():
    p = mesher.MeshParams(wake=True, wake_length_c=0.837, wake_width_c=0.2137,
                          wake_shift_deg=7.3)
    te, le, chord = (103.217, -2.414), (-1.37, 9.52), 97.83
    expr = mesher.wake_math_expression(te, le, p, chord)
    ns = {"__builtins__": {}, "max": max, "abs": abs}
    d = np.subtract(te, le)
    nrm = float(np.hypot(d[0], d[1]))
    ca, sa = float(d[0] / nrm), float(d[1] / nrm)
    sh = np.radians(p.wake_shift_deg)
    ca, sa = (ca * np.cos(sh) - sa * np.sin(sh), ca * np.sin(sh) + sa * np.cos(sh))
    w0 = p.wake_width_c * chord
    length = p.wake_length_c * chord
    for x, y in [(103.217, -2.414), (120.0, -4.0), (110.0, -30.0),
                 (150.0, 20.0), (250.0, 20.0), (60.0, 5.0), (140.0, 35.0)]:
        u = (x - te[0]) * ca + (y - te[1]) * sa
        v = -(x - te[0]) * sa + (y - te[1]) * ca
        old = (abs(v) - w0 - 0.10 * max(u, 0)
               + 10 * max(-u, 0) + 10 * max(u - length, 0)) / chord
        # Locally generated arithmetic formula, not external input.
        new = eval(expr, ns, {"x": float(x), "y": float(y)})
        assert new == pytest.approx(old, abs=1e-6), (x, y, new, old)


def test_legacy_expression_text_is_byte_identical_to_old_mesher():
    """The legacy MathEval string must keep the exact old rounding/order."""
    p = mesher.MeshParams(wake=True, wake_length_c=0.837, wake_width_c=0.2137,
                          wake_shift_deg=7.3)
    te, le, chord = (103.217, -2.414), (-1.37, 9.52), 97.83
    d = np.subtract(te, le)
    nrm = float(np.hypot(d[0], d[1]))
    ca, sa = float(d[0] / nrm), float(d[1] / nrm)
    sh = np.radians(p.wake_shift_deg)
    ca, sa = (ca * np.cos(sh) - sa * np.sin(sh), ca * np.sin(sh) + sa * np.cos(sh))
    w0 = p.wake_width_c * chord
    slope = 0.10
    expected = (
        f"((abs(-(x-({te[0]:.6f}))*({sa:.9f})+(y-({te[1]:.6f}))*({ca:.9f}))"
        f"-({w0:.6f})-({slope:.6f})*max((x-({te[0]:.6f}))*({ca:.9f})+(y-({te[1]:.6f}))*({sa:.9f}),0))"
        f"+10*max(-((x-({te[0]:.6f}))*({ca:.9f})+(y-({te[1]:.6f}))*({sa:.9f})),0)"
        f"+10*max(((x-({te[0]:.6f}))*({ca:.9f})+(y-({te[1]:.6f}))*({sa:.9f}))"
        f"-({p.wake_length_c * chord:.6f}),0))"
        f"/{chord:.6f}"
    )
    assert mesher.wake_math_expression(te, le, p, chord) == expected


@pytest.mark.parametrize("raw, expected", [
    (True, True), (False, False), ("true", True), ("false", False),
    ("on", True), ("off", False), ("1", True), ("0", False),
    ("yes", True), ("no", False), (None, False),
])
def test_wake_boolean_coercion(raw, expected):
    block = {"wake": raw, "wake_width_start_c": 0.0, "wake_width_end_c": 0.0}
    # A disabled wake must not validate shape fields; an enabled one must.
    if expected:
        with pytest.raises(ValueError, match="both be zero"):
            wake.parse_wake(block)
    else:
        assert wake.parse_wake(block)["wake"] is False


@pytest.mark.parametrize("kw, match", [
    (dict(wake_ratio=0.0), "Wake cell size ratio"),
    (dict(wake_ratio=-0.2), "Wake cell size ratio"),
    (dict(wake_ratio=float("nan")), "Wake cell size ratio"),
    (dict(wake_ratio=float("inf")), "Wake cell size ratio"),
    (dict(wake_shift_deg=float("nan")), "Wake shift angle"),
    (dict(wake_shift_deg=float("inf")), "Wake shift angle"),
])
def test_wake_rejects_nonfinite_ratio_and_shift(kw, match):
    with pytest.raises(ValueError, match=match):
        mesher.MeshParams(wake=True, **kw).validate()


def test_runner_mesh_params_wake_boolean_strings_and_bad_numbers():
    base = {"mesh": {"wake": "false", "wake_width_start_c": 0.0,
                     "wake_width_end_c": 0.0},
            "sizing": {"layers": 8, "growth": 1.2}}
    assert runner.mesh_params(base, 0.01).wake is False
    base["mesh"]["wake"] = "true"
    with pytest.raises(ValueError, match="both be zero"):
        runner.mesh_params(base, 0.01)
    for bad, msg in ((("wake_ratio", "nan"), "Wake cell size ratio"),
                     (("wake_shift_deg", "inf"), "Wake shift angle")):
        payload = {"mesh": {"wake": True, bad[0]: bad[1]},
                   "sizing": {"layers": 8, "growth": 1.2}}
        with pytest.raises(ValueError, match=msg):
            runner.mesh_params(payload, 0.01)


def test_wake_band_shifts_ahead_and_aft_of_te():
    pts = [[79, 0], [90, 1], [120, 1], [129, 1], [171, 0]]
    ahead = _mask(pts, wake_start_c=-0.2, wake_length_c=0.5,
                  wake_width_start_c=0.1, wake_width_end_c=0.1)
    assert ahead.tolist() == [False, True, True, True, False]
    aft = _mask(pts, wake_start_c=0.2, wake_length_c=0.5,
                wake_width_start_c=0.1, wake_width_end_c=0.1)
    assert aft.tolist() == [False, False, True, True, False]


def test_wake_band_triangle_square_trapezoid():
    triangle = _mask([[110, 1], [110, 5], [180, 5]],
                     wake_start_c=0.0, wake_length_c=1.0,
                     wake_width_start_c=0.0, wake_width_end_c=0.2)
    assert triangle.tolist() == [True, False, True]
    square = _mask([[110, 9], [110, 11], [180, 9], [180, 11]],
                   wake_start_c=0.0, wake_length_c=1.0,
                   wake_width_start_c=0.1, wake_width_end_c=0.1)
    assert square.tolist() == [True, False, True, False]
    trapezoid = _mask([[120, 6], [120, 8], [190, 14]],
                      wake_start_c=0.0, wake_length_c=1.0,
                      wake_width_start_c=0.05, wake_width_end_c=0.15)
    assert trapezoid.tolist() == [True, False, True]


def test_wake_params_forwarded_from_payload():
    payload = {
        "mesh": {"wake": True, "wake_length_c": 1.5, "wake_start_c": -0.2,
                 "wake_width_start_c": 0.0, "wake_width_end_c": 0.25},
        "sizing": {"layers": 8, "growth": 1.2},
    }
    p = runner.mesh_params(payload, 0.01)
    assert p.wake_start_c == pytest.approx(-0.2)
    assert p.wake_widths_c() == pytest.approx((0.0, 0.25))
    p.validate()
    legacy = runner.mesh_params({"mesh": {"wake": True, "wake_length_c": 2.0,
                                           "wake_width_c": 0.25},
                                 "sizing": {"layers": 8, "growth": 1.2}}, 0.01)
    assert legacy.wake_widths_c() == pytest.approx((0.25, 0.45))
    legacy.validate()


def test_wake_band_shift_angle_rotates_the_band():
    # 90 deg shift points the band up the +y axis from the TE.
    pts = [[100, 30], [130, 0], [100, -30]]
    mask = _mask(pts, wake_start_c=0.0, wake_length_c=0.5,
                 wake_width_start_c=0.1, wake_width_end_c=0.1,
                 wake_shift_deg=90.0)
    assert mask.tolist() == [True, False, False]


def test_real_gmsh_wake_refines_shifted_tapered_band():
    """Real Gmsh mesh: fine inside the shifted tapered band, coarse outside."""
    gmsh = pytest.importorskip("gmsh")
    el = _element()
    p = mesher.MeshParams(
        topology="quad", dy1_mm=0.05, layers=1, growth=1.2, max_size_mm=20.0,
        wake=True, wake_length_c=1.0, wake_start_c=-0.2,
        wake_width_start_c=0.02, wake_width_end_c=0.25,
        wake_ratio=0.1, wake_thickness_c=0.1,
    )
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("wake_band_test")
        geo = gmsh.model.geo
        x0, x1, y0, y1 = 20.0, 260.0, -100.0, 100.0
        pts = [geo.addPoint(x0, y0, 0), geo.addPoint(x1, y0, 0),
               geo.addPoint(x1, y1, 0), geo.addPoint(x0, y1, 0)]
        lines = [geo.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        geo.addPlaneSurface([geo.addCurveLoop(lines)])
        geo.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 20.0)
        fields = mesher._wake_size_fields(gmsh, [el], p, 100.0)
        mesher._set_background(gmsh, fields)
        gmsh.model.mesh.generate(2)
        _, coords, _ = gmsh.model.mesh.getNodes()
    finally:
        gmsh.finalize()
    xy = np.asarray(coords).reshape(-1, 3)[:, :2]

    def count(xa, xb, ya, yb):
        return int(((xy[:, 0] >= xa) & (xy[:, 0] <= xb) &
                    (xy[:, 1] >= ya) & (xy[:, 1] <= yb)).sum())

    inside = count(120, 160, -8, 8)
    beyond = count(190, 230, -8, 8)
    lateral = count(120, 160, 40, 60)
    assert inside > 5 * max(beyond, lateral, 1), (inside, beyond, lateral)

    # Taper: equal-area off-axis boxes at the same lateral distance |y| in
    # 16..22 mm. At the narrow end (x 95..115) the band half-width is
    # 10.4..14.6 mm, so those points are outside; at the wide end
    # (x 155..175) the half-width is 23.8..25 mm, so they are inside.
    narrow = count(95, 115, 16, 22)
    wide = count(155, 175, 16, 22)
    assert wide >= 10 and narrow <= 2 and wide > 5 * max(narrow, 1), (narrow, wide)

    # Shift: the band starts at x=80 (TE 100 - 0.2 chord), so the box ahead
    # of the TE is refined, while an equal coarse reference box far from the
    # band is not. A shifted-start expression also evaluates inside at
    # (90, 0); the unshifted expression stays outside the band there.
    ahead_shifted = count(82, 99, -4, 4)
    coarse_ref = count(30, 47, -4, 4)
    assert ahead_shifted > 2 * max(coarse_ref, 1), (ahead_shifted, coarse_ref)
    ns = {"__builtins__": {}, "max": max, "abs": abs}
    # Expressions are locally generated arithmetic formulas, not external input.
    e_shift = mesher.wake_math_expression((100.0, 0.0), (0.0, 0.0), p, 100.0)
    p0 = mesher.MeshParams(wake=True, wake_length_c=1.0, wake_start_c=0.0,
                           wake_width_start_c=0.02, wake_width_end_c=0.25)
    e_zero = mesher.wake_math_expression((100.0, 0.0), (0.0, 0.0), p0, 100.0)
    assert eval(e_shift, ns, {"x": 85.0, "y": 0.0}) < 0.0
    assert eval(e_zero, ns, {"x": 85.0, "y": 0.0}) > p.wake_thickness_c

    # Short, wide explicit band (length 0.5 chord, half-width 0.25 chord,
    # transition 0.1 chord): the full-refinement region ends at x=150 and
    # starts at x=100. Equal boxes inside must be finer than both beyond the
    # end and ahead of the start; the old additive cutoff wrongly refined past
    # x=150.
    p2 = mesher.MeshParams(
        topology="quad", dy1_mm=0.05, layers=1, growth=1.2, max_size_mm=20.0,
        wake=True, wake_length_c=0.5, wake_start_c=0.0,
        wake_width_start_c=0.25, wake_width_end_c=0.25,
        wake_ratio=0.1, wake_thickness_c=0.1,
    )
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("wake_short_wide_test")
        geo = gmsh.model.geo
        pts = [geo.addPoint(x0, y0, 0), geo.addPoint(x1, y0, 0),
               geo.addPoint(x1, y1, 0), geo.addPoint(x0, y1, 0)]
        lines = [geo.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        geo.addPlaneSurface([geo.addCurveLoop(lines)])
        geo.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 20.0)
        fields = mesher._wake_size_fields(gmsh, [el], p2, 100.0)
        mesher._set_background(gmsh, fields)
        gmsh.model.mesh.generate(2)
        _, coords2, _ = gmsh.model.mesh.getNodes()
    finally:
        gmsh.finalize()
    xy2 = np.asarray(coords2).reshape(-1, 3)[:, :2]

    def count2(xa, xb, ya, yb):
        return int(((xy2[:, 0] >= xa) & (xy2[:, 0] <= xb) &
                    (xy2[:, 1] >= ya) & (xy2[:, 1] <= yb)).sum())

    inside_start = count2(100, 110, -10, 10)
    inside_end = count2(140, 150, -10, 10)
    trans_end = count2(150, 160, -10, 10)
    coarse_end = count2(165, 175, -10, 10)
    trans_ahead = count2(90, 100, -10, 10)
    coarse_ahead = count2(60, 80, -10, 10)
    side2 = count2(105, 145, 30, 50)
    assert inside_start > 5 * max(trans_ahead, coarse_ahead, side2, 1), (
        inside_start, trans_ahead, coarse_ahead, side2)
    assert inside_end > 5 * max(trans_end, coarse_end, side2, 1), (
        inside_end, trans_end, coarse_end, side2)
    assert trans_end > coarse_end and trans_ahead > coarse_ahead, (
        trans_end, coarse_end, trans_ahead, coarse_ahead)
    assert coarse_end <= 2 and coarse_ahead <= 2 and side2 <= 8, (
        coarse_end, coarse_ahead, side2)


def test_boundary_min_wake_fields_are_finite():
    p = mesher.MeshParams(wake=True, wake_length_c=1e-3, wake_start_c=-5.0,
                          wake_width_start_c=0.0, wake_width_end_c=1e-4)
    p.validate()
    expr = mesher.wake_math_expression((100.0, 0.0), (0.0, 0.0), p, 100.0)
    # Locally generated arithmetic expression, not external input.
    ns = {"__builtins__": {}, "max": max, "abs": abs}
    val = eval(expr, ns, {"x": 100.0, "y": 0.0})
    assert np.isfinite(val)
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize()
    try:
        fields = mesher._wake_size_fields(gmsh, [_element()], p, 100.0)
        assert len(fields) == 1
    finally:
        gmsh.finalize()


def _foil_file(tmp_path):
    xs = np.linspace(0.0, 1.0, 31)
    yt = 0.12 * (0.2969 * np.sqrt(xs) - 0.1260 * xs - 0.3516 * xs ** 2
                 + 0.2843 * xs ** 3 - 0.1015 * xs ** 4)
    lines = [f"{x * 100:.4f} {y * 100:.4f}" for x, y in zip(xs, yt)]
    lines += [f"{x * 100:.4f} {-y * 100:.4f}"
              for x, y in zip(xs[-2:0:-1], yt[-2:0:-1])]
    p = tmp_path / "foil.txt"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_sizemap_shares_wake_validation_and_renders_triangle(tmp_path):
    from fastapi.testclient import TestClient
    from airmesh import api

    foil = _foil_file(tmp_path)
    base = {"elements": [{"label": "main", "path": str(foil), "chord_mm": 100}],
            "flow": {"U": 30.0}, "sizing": {"layers": 4}}
    headers = {"host": "127.0.0.9:8090"}
    client = TestClient(api.app)
    bad = {**base, "mesh": {"wake": True, "wake_width_start_c": 0.0,
                            "wake_width_end_c": 0.0}}
    r = client.post("/api/sizemap", json=bad, headers=headers)
    assert r.status_code == 400 and "both be zero" in r.json()["detail"]
    bad2 = {**base, "mesh": {"wake": True, "wake_start_c": 9.0}}
    r = client.post("/api/sizemap", json=bad2, headers=headers)
    assert r.status_code == 400 and "Wake start offset" in r.json()["detail"]
    good = {**base, "mesh": {
        "wake": True, "wake_length_c": 1.0, "wake_start_c": -0.2,
        "wake_width_start_c": 0.0, "wake_width_end_c": 0.2,
        "wake_ratio": 0.2}}
    r = client.post("/api/sizemap", json=good, headers=headers)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("image/png")
    assert len(r.content) > 1000
    for off in ("false", "off", "0"):
        r = client.post("/api/sizemap",
                        json={**base, "mesh": {"wake": off,
                                               "wake_width_start_c": 0.0,
                                               "wake_width_end_c": 0.0}},
                        headers=headers)
        assert r.status_code == 200, (off, r.text)
    for on in ("true", "on", "1"):
        r = client.post("/api/sizemap",
                        json={**base, "mesh": {"wake": on,
                                               "wake_width_start_c": 0.0,
                                               "wake_width_end_c": 0.0}},
                        headers=headers)
        assert r.status_code == 400 and "both be zero" in r.json()["detail"], (on, r.text)
    for key, value, msg in (("wake_ratio", "nan", "Wake cell size ratio"),
                            ("wake_ratio", "inf", "Wake cell size ratio"),
                            ("wake_shift_deg", "nan", "Wake shift angle"),
                            ("wake_shift_deg", "inf", "Wake shift angle")):
        r = client.post("/api/sizemap",
                        json={**base, "mesh": {"wake": True, key: value}},
                        headers=headers)
        assert r.status_code == 400 and msg in r.json()["detail"], (key, value, r.text)
