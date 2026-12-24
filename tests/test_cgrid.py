from collections import Counter, defaultdict
from pathlib import Path
import math

import gmsh
import numpy as np
import pytest

from airmesh import cgrid, hexcore, mesher, placement, quality


def sharp_section(angle=0):
    t = np.linspace(0, np.pi, 91)
    x = (1 + np.cos(t)) / 2
    half = 0.6 * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2
                  + 0.2843*x**3 - 0.1036*x**4)
    half[[0, -1]] = 0
    camber = 0.06 * x * (1 - x)
    wall = np.vstack([np.column_stack([x, camber + half]),
                      np.column_stack([x, camber - half])[-2::-1]]) * 100
    a = np.deg2rad(angle)
    return wall @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def test_outer_valence_check_rejects_third_quad_on_wall_vertex():
    boundary = {"top": [(0, 1), (1, 2)], "inlet": [(0, 3)],
                "outlet": [(2, 5)], "bottom": [(3, 4), (4, 5)]}
    points = np.zeros((9, 2))
    quads = np.array([[0, 1, 4, 3], [1, 2, 5, 4]])
    assert cgrid._outer_valence_ok(points, quads, boundary)
    # A third quad meeting the top wall vertex 1 makes it a valence-3 node.
    bad = np.vstack([quads, [1, 6, 7, 4]])
    assert not cgrid._outer_valence_ok(points, bad, boundary)


def test_polygon_sides_valid_range_boundaries():
    assert cgrid._polygon_sides_valid([(0, 1, 2, 3), (0, 1, 2, 3, 4),
                                       (0, 1, 2, 3, 4, 5, 6, 7)])
    assert not cgrid._polygon_sides_valid([(0, 1, 2)])
    assert not cgrid._polygon_sides_valid([(0, 1, 2, 3, 4, 5, 6, 7, 8)])


def test_solve_diagonals_relaxes_infeasible_hard_degree_range():
    # One quad whose four vertices are all interior: the hard 4..8 interior
    # degree range cannot be met, so the solver relaxes the range rows instead
    # of raising "no feasible solution"; the wall-plan diagonal preference
    # still selects the requested option.
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    quads = [[0, 1, 2, 3]]
    tris = np.zeros((0, 3), dtype=int)
    allowed = {0: (True, True)}
    assert hexcore._solve_diagonals(
        points, quads, tris, {}, allowed, forced={0: 1}).tolist() == [1]
    assert hexcore._solve_diagonals(
        points, quads, tris, {}, allowed, forced={0: 0}).tolist() == [0]


def test_hexagonal_coarse_wall_falls_back_to_valid_core_algorithm(tmp_path):
    # A 17-station-per-surface wall is the app's default for a 33-point foil.
    # Algorithm 8's hex dual can miss the polygon quality floor here; the core
    # must try the remaining algorithms and return only 4-8 sided polygons.
    t = np.linspace(0, np.pi, 17)
    x = (1 + np.cos(t)) / 2
    half = 0.6 * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2
                  + 0.2843*x**3 - 0.1036*x**4)
    half[[0, -1]] = 0
    camber = 0.06 * x * (1 - x)
    wall = np.vstack([np.column_stack([x, camber + half]),
                      np.column_stack([x, camber - half])[-2::-1]]) * 100
    p = mesher.MeshParams(topology='hexagonal', dy1_mm=0.01, layers=12,
                          max_size_mm=30, min_size_mm=10, inlet_c=2,
                          outlet_c=4, top_c=2, bottom_c=2,
                          cgrid_wake_columns=16, wake=False)
    result = mesher.build_and_write([wall], p, tmp_path / 'coarse.msh')
    assert result.passed, result.gates
    xy, quads, tris, polys, _zones = read_mesh(tmp_path / 'coarse.msh')
    assert polys
    assert all(4 <= len(poly) <= 8 for poly in polys)
    assert result.metrics['cells'] > 0


def read_mesh(path):
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.open(str(path))
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(tags)
        xy = np.asarray(xyz).reshape(-1, 3)[order, :2]
        index = {int(t): i for i, t in enumerate(np.asarray(tags)[order])}
        etypes = list(gmsh.model.mesh.getElements(2)[0])
        if 2 in etypes:
            tris = np.array([[index[int(n)] for n in row] for row in
                             gmsh.model.mesh.getElementsByType(2)[1].reshape(-1, 3)], dtype=int)
        else:
            tris = np.zeros((0, 3), dtype=int)
        if 3 in etypes:
            quads = np.array([[index[int(n)] for n in row] for row in
                              gmsh.model.mesh.getElementsByType(3)[1].reshape(-1, 4)], dtype=int)
        else:
            quads = np.zeros((0, 4), dtype=int)
        polys = []
        if 34 in etypes:
            _ptags, pnodes, pcounts = gmsh.model.mesh.getPolygons(-1)
            pnodes = [int(n) for n in np.asarray(pnodes).ravel()]
            pos = 0
            for n in np.asarray(pcounts).ravel():
                n = int(n)
                polys.append(tuple(index[t] for t in pnodes[pos:pos + n]))
                pos += n
        zones = {}
        for dim, tag in gmsh.model.getPhysicalGroups():
            name = gmsh.model.getPhysicalName(dim, tag)
            zones[name] = []
            if dim == 1:
                for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
                    edges = gmsh.model.mesh.getElementsByType(1, ent)[1]
                    zones[name].extend(tuple(sorted(int(v) - 1 for v in edge))
                                       for edge in edges.reshape(-1, 2))
        return xy, quads, tris, polys, zones
    finally:
        gmsh.finalize()


@pytest.mark.parametrize('mode', ['triangular', 'quadrilateral'])
@pytest.mark.parametrize('angle,reverse,columns', [(0, False, 16), (18, True, 28), (-18, False, 20)])
def test_cgrid_export_is_conforming_with_full_wall_layers(tmp_path, angle, reverse, columns, mode):
    wall = sharp_section(angle)
    p = mesher.MeshParams(topology=mode, dy1_mm=0.01, layers=16, max_size_mm=30,
                          inlet_c=2, outlet_c=4, top_c=2, bottom_c=2)
    p.cgrid_wake_columns = columns
    out = tmp_path / 'cgrid.msh'
    result = mesher.build_and_write([wall[::-1] if reverse else wall], p, out)
    xy, quads, tris, polys, zones = read_mesh(out)
    assert not polys
    assert set(zones) == {'inlet', 'outlet', 'top', 'bottom', 'airfoil_1_wall', 'fluid'}
    layers = 16 * 180 + 15 * columns + columns // 2
    if mode == 'triangular':
        assert len(tris) > 0
        assert len(quads) == layers
    else:
        assert result.metrics['cgrid_core_quads'] > 0
        assert result.passed, result.gates
    assert result.metrics['cgrid_wake_quads'] == 15 * columns + columns // 2
    assert np.all(quality.quad_sj(xy, quads) > 0)
    if len(tris):
        assert np.all(quality.tri_sicn(xy, tris) > 0)
    assert result.passed, result.gates
    def area(polygons):
        following = np.roll(polygons, -1, axis=-2)
        return (polygons[..., 0] * following[..., 1] - polygons[..., 1] * following[..., 0]).sum() / 2

    box_area = 7 * np.ptp(wall[:, 0]) * (np.ptp(wall[:, 1]) + 4 * np.ptp(wall[:, 0]))
    assert area(xy[quads]) + area(xy[tris]) == pytest.approx(box_area - area(wall), rel=1e-9)

    incidence = Counter(tuple(sorted((a, b))) for cells in (quads, tris)
                        for cell in cells for a, b in zip(cell, np.roll(cell, -1)))
    assert set(incidence.values()) == {1, 2}
    assert {edge for edge, count in incidence.items() if count == 1} == {
        edge for edges in zones.values() for edge in edges}
    wall_edges = set(zones['airfoil_1_wall'])
    assert len(wall_edges) == 180
    heights = []
    tip_edges = []
    for quad in quads:
        for i in range(4):
            a, b, c, d = np.roll(quad, -i)
            if tuple(sorted((a, b))) not in wall_edges:
                continue
            heights.extend([np.linalg.norm(xy[d] - xy[a]), np.linalg.norm(xy[c] - xy[b])])
            if min(np.linalg.norm(xy[a]-wall[0]), np.linalg.norm(xy[b]-wall[0])) < 1e-6:
                tip_edges.append((a, b))
    assert len(tip_edges) == 2
    assert len(heights) == 360
    assert heights == pytest.approx([0.01] * 360, abs=1e-6)


@pytest.mark.parametrize('variant,message', [('stack', 'overlap'), ('blunt', 'sharp'),
                                            ('LE first', 'trailing edge'), ('tight box', 'far field'),
                                            ('thick layers', 'layer'), ('columns', 'columns')])
def test_cgrid_rejects_unsupported_geometry_or_parameters(tmp_path, variant, message):
    wall = sharp_section()
    p = mesher.MeshParams(topology='cgrid')
    elements = [wall]
    if variant == 'stack':
        elements.append(wall - [0, 1])
    elif variant == 'blunt':
        wall[-1, 1] -= 0.2
    elif variant == 'LE first':
        shifted = np.roll(wall[:-1], -90, axis=0)
        elements = [np.vstack((shifted, shifted[0]))]
    elif variant == 'tight box':
        p.top_c = p.bottom_c = 0.00001
    elif variant == 'thick layers':
        p.layers = 50000
    else:
        p.cgrid_wake_columns = 0
    out = tmp_path / 'invalid.msh'
    with pytest.raises(ValueError, match=message):
        mesher.build_and_write(elements, p, out)
    assert not out.exists()


@pytest.mark.parametrize('mode', ['triangular', 'quadrilateral'])
def test_two_elements_have_independent_fans_and_nose_guides(tmp_path, mode):
    walls = [sharp_section(), sharp_section(12) * 0.72 + [70, -18]]
    p = mesher.MeshParams(topology=mode, layers=16, cgrid_wake_columns=20)
    out = tmp_path / 'stack.msh'
    result = mesher.build_and_write(walls, p, out)
    xy, quads, tris, polys, zones = read_mesh(out)
    assert len(zones['airfoil_1_wall']) == len(zones['airfoil_2_wall']) == 180
    assert result.metrics['cgrid_wake_quads'] == 620
    # the horizontal split line is single-element only: in a stack every upstream
    # ray meets the element ahead, so no nose guide is placed
    assert result.metrics['cgrid_nose_guides'] == 0
    assert result.metrics['inverted'] == 0
    assert result.passed, result.gates
    if mode == 'quadrilateral':
        assert result.metrics['cgrid_core_quads'] > len(tris)
    else:
        assert len(quads) == 6380
    edges = Counter(tuple(sorted((a, b))) for cells in (quads, tris) for cell in cells
                    for a, b in zip(cell, np.roll(cell, -1)))
    assert {edge for edge, n in edges.items() if n == 1} == {
        edge for boundary in zones.values() for edge in boundary}
    assert max(edges.values()) == 2
    for wall in walls:
        tip = int(np.argmin(np.linalg.norm(xy - wall[0], axis=1)))
        assert (quads == tip).any(axis=1).sum() == 12
        assert not (tris == tip).any()
    # no nose split in a stack, so every placed guide is a wake guide
    assert result.metrics['cgrid_guides'] == result.metrics['cgrid_wake_guides']


@pytest.mark.parametrize('angle', [0, 12])
def test_polyhedral_core_writes_convex_polygons_in_msh42(tmp_path, angle):
    wall = sharp_section(angle)
    p = mesher.MeshParams(topology='polyhedral', dy1_mm=0.01, layers=16, max_size_mm=30,
                          inlet_c=2, outlet_c=4, top_c=2, bottom_c=2)
    out = tmp_path / 'poly.msh'
    result = mesher.build_and_write([wall], p, out)
    assert result.metrics['polys'] > 0
    assert result.passed, result.gates
    text = out.read_text(encoding='ascii', errors='replace')[:80]
    assert '$MeshFormat' in text and '4.2' in text
    xy, quads, tris, polys, zones = read_mesh(out)
    assert len(polys) == result.metrics['polys']
    assert set(zones) == {'inlet', 'outlet', 'top', 'bottom', 'airfoil_1_wall', 'fluid'}
    assert all(4 <= len(poly) <= 8 for poly in polys)
    assert np.all(quality.polygon_sj(xy, polys) > 0)
    assert result.metrics['min_poly_sj'] is not None
    assert result.metrics['min_poly_sj'] >= quality.SJ_FLOOR - 1e-9
    # the core polygons + remaining triangles + quad layers still tile the domain exactly
    def area(polygons):
        following = np.roll(polygons, -1, axis=-2)
        return (polygons[..., 0] * following[..., 1] - polygons[..., 1] * following[..., 0]).sum() / 2
    box_area = 7 * np.ptp(wall[:, 0]) * (np.ptp(wall[:, 1]) + 4 * np.ptp(wall[:, 0]))
    poly_area = sum(area(xy[np.asarray(poly)]) for poly in polys)
    assert area(xy[quads]) + (area(xy[tris]) if len(tris) else 0.0) + poly_area == pytest.approx(
        box_area - area(wall), rel=1e-9)


@pytest.mark.parametrize('angle', [0, 12])
def test_hexagonal_core_is_hexagon_dominant_and_conforming(tmp_path, angle):
    """The separate hex topology writes a dual polygon core whose majority cells are hexagons."""
    wall = sharp_section(angle)
    p = mesher.MeshParams(topology='hexagonal', dy1_mm=0.01, layers=16, max_size_mm=30,
                          inlet_c=2, outlet_c=4, top_c=2, bottom_c=2)
    out = tmp_path / 'hex.msh'
    result = mesher.build_and_write([wall], p, out)
    assert result.passed, result.gates
    assert result.metrics['polys'] > 0 and result.metrics['tris'] == 0
    hist = result.metrics['poly_sides_hist']
    assert set(hist) <= {'4', '5', '6', '7', '8'}
    assert int(max(hist, key=lambda k: hist[k])) == 6
    assert hist['6'] > sum(v for k, v in hist.items() if k != '6')
    text = out.read_text(encoding='ascii', errors='replace')[:80]
    assert '$MeshFormat' in text and '4.2' in text
    xy, quads, tris, polys, zones = read_mesh(out)
    assert len(tris) == 0 and len(polys) == result.metrics['polys']
    assert set(zones) == {'inlet', 'outlet', 'top', 'bottom', 'airfoil_1_wall', 'fluid'}
    assert all(4 <= len(poly) <= 8 for poly in polys)
    assert np.all(quality.polygon_sj(xy, polys) > 0)
    assert result.metrics['min_poly_sj'] >= quality.SJ_FLOOR - 1e-9
    assert result.metrics['polys_below_15deg'] == 0
    def area(polygons):
        following = np.roll(polygons, -1, axis=-2)
        return (polygons[..., 0] * following[..., 1] - polygons[..., 1] * following[..., 0]).sum() / 2
    box_area = 7 * np.ptp(wall[:, 0]) * (np.ptp(wall[:, 1]) + 4 * np.ptp(wall[:, 0]))
    poly_area = sum(area(xy[np.asarray(poly)]) for poly in polys)
    assert area(xy[quads]) + poly_area == pytest.approx(box_area - area(wall), rel=1e-9)
    edges = Counter(tuple(sorted((int(a), int(b)))) for cells in (quads, polys)
                    for cell in cells for a, b in zip(cell, np.roll(cell, -1)))
    assert max(edges.values()) == 2
    assert {edge for edge, n in edges.items() if n == 1} == {
        edge for boundary in zones.values() for edge in boundary}


def test_hexagonal_two_elements_build_and_pass(tmp_path):
    walls = [sharp_section(), sharp_section(12) * 0.72 + [70, -18]]
    p = mesher.MeshParams(topology='hexagonal', layers=16, cgrid_wake_columns=20)
    out = tmp_path / 'hex_stack.msh'
    result = mesher.build_and_write(walls, p, out)
    assert result.passed, result.gates
    assert result.metrics['inverted'] == 0
    assert result.metrics['polys'] > 0
    hist = result.metrics['poly_sides_hist']
    assert int(max(hist, key=lambda k: hist[k])) == 6
    xy, quads, tris, polys, zones = read_mesh(out)
    assert len(tris) == 0 and len(polys) == result.metrics['polys']
    assert len(zones['airfoil_1_wall']) == len(zones['airfoil_2_wall']) == 180
    assert max(Counter(tuple(sorted((int(a), int(b)))) for cells in (quads, polys)
                       for cell in cells for a, b in zip(cell, np.roll(cell, -1))).values()) == 2


def test_metrics_report_the_worst_quad_angle():
    """A thin quad can keep a positive scaled Jacobian, so report the angle too."""
    from airmesh import quality

    xy = np.array([[0., 0.], [10., 0.], [10., 1.], [.05, .001],
                   [20., 0.], [30., 0.], [30., 1.], [20., 1.]])
    quads = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    m = quality.metrics(xy, quads)
    assert m["min_angle_deg"] < 2.0
    assert m["quads_below_15deg"] == 1


BE_123_125 = """Be 123-125 Benzing
1.00000000 0.00100000
0.95000000 0.03600000
0.90000000 0.06360000
0.80000000 0.10580000
0.70000000 0.13660000
0.60000000 0.15910000
0.50000000 0.17200000
0.40000000 0.17360000
0.30000000 0.16500000
0.20000000 0.14530000
0.15000000 0.12920000
0.10000000 0.10670000
0.07500000 0.09210000
0.05000000 0.07420000
0.02500000 0.05120000
0.01250000 0.03610000
0.00000000 0.00640000
0.01250000 -0.00670000
0.02500000 -0.00720000
0.05000000 -0.00330000
0.07500000 0.00240000
0.10000000 0.00830000
0.15000000 0.01930000
0.20000000 0.02860000
0.30000000 0.04420000
0.40000000 0.05770000
0.50000000 0.06790000
0.60000000 0.07340000
0.70000000 0.07470000
0.80000000 0.07000000
0.90000000 0.05020000
0.95000000 0.03080000
1.00000000 0.00000000
"""


def test_hexagonal_core_domain_walls_are_upright_pentagons(tmp_path):
    """Outer wall cells should be uniform house pentagons, not leaning stars."""
    wall = sharp_section()
    p = mesher.MeshParams(topology='hexagonal', dy1_mm=0.014357, layers=20, growth=1.1,
                          max_size_mm=30, min_size_mm=20, inlet_c=2, outlet_c=4,
                          top_c=2, bottom_c=2, cgrid_wake_columns=16)
    p.cgrid_wake_guides = 1
    out = tmp_path / 'hex-walls.msh'
    result = mesher.build_and_write([wall], p, out)
    assert result.passed, result.gates
    xy, quads, tris, polys, zones = read_mesh(out)
    assert len(tris) == 0
    outer = {edge for name in ('inlet', 'outlet', 'top', 'bottom')
             for edge in zones[name]}
    wall_polys, sides = [], Counter()
    for poly in polys:
        edges = {tuple(sorted((poly[i], poly[(i + 1) % len(poly)])))
                 for i in range(len(poly))}
        if edges & outer:
            wall_polys.append(poly)
            sides[len(poly)] += 1
    assert len(wall_polys) == len(outer) == 76
    assert set(sides) <= {4, 5} and sides[5] >= 68
    # Every pentagon is a well-behaved house shape (no leaning needle corners);
    # the small set of corner/transition quads are the only exceptions.
    for poly in wall_polys:
        if len(poly) != 5:
            continue
        q = xy[list(poly)]
        prev = np.roll(q, 1, axis=0) - q
        nxt = np.roll(q, -1, axis=0) - q
        cs = (prev * nxt).sum(axis=1) / (np.linalg.norm(prev, axis=1)
                                         * np.linalg.norm(nxt, axis=1) + 1e-30)
        angle = np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))
        assert angle.min() >= 75.0 and angle.max() <= 130.0, angle


@pytest.mark.parametrize('mode', ['triangular', 'quadrilateral', 'hexagonal', 'polyhedral'])
def test_shallow_domain_with_oversized_min_size_still_passes(tmp_path, mode):
    """A shallow top clips a tilted wake guide; a 20 mm floor against a 0.09 mm
    layer interface forces slivers. Neither may turn a deliverable case into a
    SICN 0.015 rejection: the guide is dropped with clearance and the floor is
    capped at the ring target, while the ring size field grades the shallow gap.
    """
    path = tmp_path / 'Be_123-125.txt'
    path.write_text(BE_123_125, encoding='ascii')
    spec = placement.ElementSpec(path=str(path), name=path.name, chord_mm=100.0,
                                 mirror='auto', n_per_surface=17, spline=True,
                                 spline_density=1)
    wall = placement.place([spec])[0]
    p = mesher.MeshParams(topology=mode, dy1_mm=0.014357, layers=20, growth=1.1,
                          max_size_mm=30, min_size_mm=20, inlet_c=1, outlet_c=4,
                          top_c=0.1, bottom_c=0.35, cgrid_wake_columns=16)
    p.cgrid_wake_guides = 1
    result = mesher.build_and_write([wall], p, tmp_path / f'{mode}.msh')
    assert result.metrics['cgrid_wake_guides'] == 0
    assert result.passed, result.gates
    assert any('min cell size capped' in w for w in result.warnings)
    if mode == 'hexagonal':
        assert result.metrics['min_poly_sj'] >= quality.SJ_FLOOR - 1e-9
    else:
        assert result.metrics['min_core_sicn'] >= quality.SICN_GATE


BE_123_155 = """Be 123-155 Benzing
1.00000000 0.00100000
0.95000000 0.04600000
0.90000000 0.08060000
0.80000000 0.13160000
0.70000000 0.16750000
0.60000000 0.19300000
0.50000000 0.20690000
0.40000000 0.20750000
0.30000000 0.19560000
0.20000000 0.17090000
0.15000000 0.15130000
0.10000000 0.12400000
0.07500000 0.10640000
0.05000000 0.08500000
0.02500000 0.05790000
0.01250000 0.04020000
0.00000000 0.00680000
0.01250000 -0.00460000
0.02500000 -0.00300000
0.05000000 0.00490000
0.07500000 0.01440000
0.10000000 0.02360000
0.15000000 0.04000000
0.20000000 0.05350000
0.30000000 0.07450000
0.40000000 0.09140000
0.50000000 0.10280000
0.60000000 0.10710000
0.70000000 0.10500000
0.80000000 0.09480000
0.90000000 0.06620000
0.95000000 0.04020000
1.00000000 0.00000000
"""


@pytest.mark.parametrize('mode,n', [
    ('triangular', 80), ('quadrilateral', 100), ('polyhedral', 100), ('hexagonal', 100)])
def test_high_surface_points_with_default_clustering_pass(tmp_path, mode, n):
    """Full cosine clustering leaves micrometre stations at the TE/LE at 80-100
    Surface pts; the 0.18 mm ring target then makes SICN slivers on triangular
    and quad-recombined cores. The default 0.8 cosine blend keeps a finite first
    station and all four topologies pass."""
    path = tmp_path / 'Be_123-155.txt'
    path.write_text(BE_123_155, encoding='ascii')
    spec = placement.ElementSpec(path=str(path), name=path.name, chord_mm=100.0,
                                 mirror='auto', n_per_surface=n, spline=True,
                                 spline_density=1)
    assert spec.nose_cluster == pytest.approx(0.8)
    wall = placement.place([spec])[0]
    p = mesher.MeshParams(topology=mode, dy1_mm=0.014357, layers=20, growth=1.1,
                          max_size_mm=30, min_size_mm=20, inlet_c=2, outlet_c=4,
                          top_c=2, bottom_c=2, cgrid_wake_columns=16)
    p.cgrid_wake_guides = 1
    result = mesher.build([wall], p)
    assert result.passed, result.gates
    if mode == 'hexagonal':
        assert result.metrics['min_poly_sj'] >= quality.SJ_FLOOR - 1e-9
    else:
        assert result.metrics['min_core_sicn'] >= quality.SICN_GATE

def test_hexagonal_inner_layer_cells_follow_inflation_normals(tmp_path):
    """Hex core cells leaving the airfoil inflation strips must be perpendicular
    to the layer lines (uniform upright cells, not leaning sideways)."""
    path = tmp_path / 'Be_123-155.txt'
    path.write_text(BE_123_155, encoding='ascii')
    spec = placement.ElementSpec(path=str(path), name=path.name, chord_mm=100.0,
                                 mirror='auto', n_per_surface=80, spline=True,
                                 spline_density=1)
    wall = placement.place([spec])[0]
    p = mesher.MeshParams(topology='hexagonal', dy1_mm=0.014357, layers=20, growth=1.1,
                          max_size_mm=30, min_size_mm=20, inlet_c=2, outlet_c=4,
                          top_c=2, bottom_c=2, cgrid_wake_columns=16)
    p.cgrid_wake_guides = 1
    out = tmp_path / 'hex-inner.msh'
    result = mesher.build_and_write([wall], p, out)
    assert result.passed, result.gates
    xy, quads, tris, polys, zones = read_mesh(out)
    edge_cells = defaultdict(list)
    for ci, q in enumerate(quads):
        for k in range(4):
            e = tuple(sorted((int(q[k]), int(q[(k + 1) % 4]))))
            edge_cells[e].append(('q', ci))
    for pi, poly in enumerate(polys):
        for k in range(len(poly)):
            e = tuple(sorted((int(poly[k]), int(poly[(k + 1) % len(poly)]))))
            edge_cells[e].append(('p', pi))
    inner_base, inner_layer = {}, {}
    for pi, poly in enumerate(polys):
        poly = [int(v) for v in poly]
        for k in range(len(poly)):
            a, b = poly[k], poly[(k + 1) % len(poly)]
            nbrs = edge_cells[tuple(sorted((a, b)))]
            if len(nbrs) != 2 or {kind for kind, _ in nbrs} != {'q', 'p'}:
                continue
            inner_base[pi] = (a, b, k)
            qi = next(idx for kind, idx in nbrs if kind == 'q')
            q = [int(v) for v in quads[qi]]
            for node, other in ((a, b), (b, a)):
                if node in inner_layer:
                    continue
                pos = q.index(node)
                adj = {q[(pos - 1) % 4], q[(pos + 1) % 4]}
                adj.discard(other)
                if len(adj) != 1:
                    continue
                v = xy[node] - xy[next(iter(adj))]
                n = np.linalg.norm(v)
                if n > 0:
                    inner_layer[node] = v / n
    assert len(inner_base) >= 500
    devs, base_angles = [], []
    for pi, (a, b, k) in inner_base.items():
        poly = [int(v) for v in polys[pi]]
        prev_c = xy[poly[k - 1]]
        next_c = xy[poly[(k + 2) % len(poly)]]
        for node, side in ((a, prev_c - xy[a]), (b, next_c - xy[b])):
            if node in inner_layer and np.linalg.norm(side) > 1e-12:
                u = side / np.linalg.norm(side)
                devs.append(math.degrees(math.acos(
                    float(np.clip(u @ inner_layer[node], -1.0, 1.0)))))
        q = xy[list(poly)]
        prev = np.roll(q, 1, axis=0) - q
        nxt = np.roll(q, -1, axis=0) - q
        cs = (prev * nxt).sum(axis=1) / (
            np.linalg.norm(prev, axis=1) * np.linalg.norm(nxt, axis=1) + 1e-30)
        ang = np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))
        base_angles.extend((ang[k], ang[(k + 1) % len(poly)]))
    devs = np.asarray(devs)
    base_angles = np.asarray(base_angles)
    assert devs.mean() < 5.0, devs.mean()
    assert np.percentile(devs, 90) < 15.0
    assert ((base_angles < 75.0) | (base_angles > 105.0)).sum() <= 20
