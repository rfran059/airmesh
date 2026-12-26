from dataclasses import replace

import numpy as np
import pytest

from test_cgrid import BE_123_125, read_mesh, sharp_section
from airmesh import hexjunction, hexpenta, mesher, placement, runner


def test_primal_flip_reduces_wall_degree_without_moving_its_base():
    # Interior spoke 5 sits in front of the replacement diagonal 3–4.
    # Move it just behind that diagonal, retaining the surrounding triangles.
    xy = np.array([[0., 0.], [1.4, 0.], [-1.4, 0.], [1.2, 1.], [-1.2, 1.],
                   [0., .75], [.65, 2.], [-.55, 2.]])
    faces = [(0, 1, 3), (0, 3, 5), (0, 5, 4), (0, 4, 2),
             (5, 3, 6), (5, 6, 7), (5, 7, 4)]
    boundary = {0, 1, 2, 6, 7}
    after, triangles = hexjunction.repair(xy, faces, boundary, {0}, preserve=5)
    assert sum(0 in t for t in triangles) == 3
    assert sum({3, 4} <= set(t) for t in triangles) == 2
    np.testing.assert_array_equal(after[sorted(boundary)], xy[sorted(boundary)])
    areas, _ = hexjunction._triangle_metrics(after[np.array(triangles)])
    original, _ = hexjunction._triangle_metrics(xy[np.array(faces)])
    assert (areas > 0).all()
    assert areas.sum() == pytest.approx(original.sum())
    fixed, unchanged = hexjunction.repair(xy, faces, boundary, {0}, preserve=6)
    assert unchanged == faces
    np.testing.assert_array_equal(fixed, xy)


def test_hex_penta_runner_defaults_to_polygon_export():
    params = runner.mesh_params({'mesh': {'topology': 'hex_penta'}, 'sizing': {}}, .01)
    assert (params.topology, params.msh_version) == ('hex_penta', '4.2')


def _pinched_patch():
    points = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [.96, .98], [2, 1],
                       [0, 2], [1, 2], [2, 2]], dtype=float)
    polygons = [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)]
    return points, polygons


def test_polish_removes_pinches_without_moving_interface():
    points, polygons = _pinched_patch()
    fixed = np.array([0, 1, 2, 3, 5, 6, 7, 8])
    original = points.copy()
    before = hexpenta.aspect_summary(points, polygons)
    improved = hexpenta.polish(points, polygons)
    after = hexpenta.aspect_summary(improved, polygons)
    assert after['core_edge_aspect_max'] - 1 < 0.2 * (before['core_edge_aspect_max'] - 1)
    np.testing.assert_array_equal(improved[fixed], original[fixed])
    np.testing.assert_array_equal(points, original)
    areas = []
    for poly in polygons:
        xy = improved[list(poly)]
        next_xy = np.roll(xy, -1, axis=0)
        edges = next_xy - xy
        following = np.roll(edges, -1, axis=0)
        turns = edges[:, 0]*following[:, 1] - edges[:, 1]*following[:, 0]
        assert np.all(turns > 0)
        areas.append(.5 * np.sum(xy[:, 0]*next_xy[:, 1] - xy[:, 1]*next_xy[:, 0]))
    np.testing.assert_allclose(sum(areas), 4.0)


def test_polish_on_polygon_with_no_free_nodes_is_an_exact_noop():
    points, polygons = _pinched_patch()
    ring = polygons[0]
    np.testing.assert_array_equal(hexpenta.polish(points, [ring]), points)


def test_hex_penta_build_improves_core_with_identical_layer_geometry(tmp_path):
    wall = sharp_section()[::3].copy()
    params = mesher.MeshParams(topology='hexagonal', layers=12, dy1_mm=.01,
                               min_size_mm=10, max_size_mm=30, inlet_c=2,
                               outlet_c=4, top_c=2, bottom_c=2, wake=False)
    before, after = tmp_path/'hex.msh', tmp_path/'hex-penta.msh'
    legacy = mesher.build_and_write([wall], params, before)
    result = mesher.build_and_write([wall], replace(params, topology='hex_penta'), after, fluent=True)
    assert legacy.passed and result.passed, (legacy.gates, result.gates)
    xy0, quad0, tri0, poly0, zones0 = read_mesh(before)
    xy1, quad1, tri1, poly1, zones1 = read_mesh(after)
    assert not len(tri0) and not len(tri1)
    # The near-airfoil structured patch and outer boundary stay identical even
    # if pentagon repair changes a few interior roof edges.
    assert len(poly0) == len(poly1)
    for name in zones0:
        np.testing.assert_array_equal(xy0[np.array(zones0[name], dtype=int)],
                                      xy1[np.array(zones1[name], dtype=int)])
    assert sum(len(p) in (5, 6) for p in poly1) > 0.7*len(poly1)
    np.testing.assert_array_equal(xy0[quad0], xy1[quad1])
    baseline = hexpenta.aspect_summary(xy0, poly0)
    assert result.metrics['core_edge_aspect_p99'] < 0.85*baseline['core_edge_aspect_p99']
    area = lambda xy, ps: sum(.5*np.sum(hexpenta._cross(xy[list(p)], xy[np.roll(p, -1)])) for p in ps)
    assert area(xy0, poly0) == pytest.approx(area(xy1, poly1))
    assert (tmp_path/'hex-penta_fluent.msh').stat().st_size > 0


def test_be_123_125_hex_penta_has_upright_wall_pentagons(tmp_path):
    foil = tmp_path/'Be_123-125.txt'
    foil.write_text(BE_123_125, encoding='ascii')
    wall = placement.place([placement.ElementSpec(path=str(foil), chord_mm=100, pivot_frac=0,
                            n_per_surface=100, mirror='auto', spline=True, spline_density=1)])[0]
    params = mesher.MeshParams(topology='hex_penta', layers=20, growth=1.1,
                               dy1_mm=.014357271075025874, min_size_mm=20,
                               max_size_mm=50, inlet_c=3, outlet_c=6,
                               top_c=3, bottom_c=3, wake=False, cgrid_wake_guides=1)
    out = tmp_path/'wall.msh'
    result = mesher.build_and_write([wall], params, out, fluent=True)
    assert result.passed, result.gates
    xy, _, _, polys, zones = read_mesh(out)
    owners = {tuple(sorted((a, b))): poly[k:]+poly[:k]
              for poly in polys for k, (a, b) in enumerate(zip(poly, poly[1:]+poly[:1]))}
    for name in ('outlet', 'inlet', 'top', 'bottom'):
        cells = [owners[edge] for edge in zones[name]]
        assert sorted(map(len, cells)) == [4, 4] + [5]*(len(cells)-2), name
        for p in cells:
            if len(p) != 5:
                continue
            a, b, right, peak, left = xy[list(p)]
            width = np.linalg.norm(b-a)
            tangent = (b-a)/width
            normal = np.array([-tangent[1], tangent[0]])
            for side in (right-b, left-a):
                assert np.degrees(np.arctan2(abs(side@tangent), side@normal)) < 5, (name, a, side)
            assert abs((peak-(a+b)/2)@tangent) < .08*width, (name, a, peak)
    # Grade the blue cells directly behind the wall, not just the cyan wall
    # cells or global percentiles. A few flattened outlet cells disappear in
    # the global p99 across thousands of foil-side polygons.
    outer_edges = {edge for name in ('outlet', 'inlet', 'top', 'bottom') for edge in zones[name]}
    walls = [p for p in polys if any(tuple(sorted(e)) in outer_edges
                                   for e in zip(p, p[1:]+p[:1]))]
    incidence = {}
    for i, p in enumerate(polys):
        for v in p:
            incidence.setdefault(v, set()).add(i)
    junctions = {v for p in walls for v in p if len(incidence[v]) > 3}
    assert not junctions, xy[sorted(junctions)].round(2).tolist()
    seam = {tuple(sorted(e)) for p in walls for e in zip(p, p[1:]+p[:1])} - outer_edges
    inside = [p for p in polys if p not in walls and any(tuple(sorted(e)) in seam
                                                       for e in zip(p, p[1:]+p[:1]))]
    assert len(inside) >= 60
    for poly in inside:
        coordinates = xy[list(poly)]
        edges = np.linalg.norm(np.roll(coordinates, -1, axis=0)-coordinates, axis=1)
        assert edges.max()/edges.min() < 2.1, coordinates.mean(axis=0)
        principal_spans = np.linalg.svd(coordinates-coordinates.mean(axis=0), compute_uv=False)
        assert principal_spans[0]/principal_spans[1] < 1.9, coordinates.mean(axis=0)
    areas = {}
    by_edge = {}
    for poly in polys:
        coordinates = xy[list(poly)]
        areas[poly] = .5*abs(np.sum(hexpenta._cross(coordinates, np.roll(coordinates, -1, axis=0))))
        for edge in zip(poly, poly[1:]+poly[:1]):
            by_edge.setdefault(tuple(sorted(edge)), []).append(poly)
    # Independent size requirement: compact cells can still be oversized. Grade
    # every full-edge neighbour of the first core ring, not just the wall faces.
    inner = set(inside)
    jumps = [max(areas[u], areas[v])/min(areas[u], areas[v])
             for ab in by_edge.values() if len(ab) == 2 for u, v in [ab] if u in inner or v in inner]
    assert np.percentile(jumps, 95) < 2.25 and max(jumps) < 3.25, max(jumps)
    assert max(areas[p] for p in inside) < 2400
    graph = {p: set() for p in polys}
    for pair in by_edge.values():
        if len(pair) == 2:
            u, v = pair
            graph[u].add(v)
            graph[v].add(u)
    visited = set(walls) | inner
    row = inner
    core_rows = []
    for depth in range(2, 5):
        row = {v for u in row for v in graph[u]} - visited
        visited.update(row)
        core_rows.append(row)
        deviation = []
        for p in row:
            q = xy[list(p)]
            edge = np.roll(q, -1, axis=0)-q
            previous = np.roll(edge, 1, axis=0)
            turn = np.arctan2(hexpenta._cross(previous, edge), (previous*edge).sum(axis=1))
            deviation.append(np.degrees(abs(turn-2*np.pi/len(p))).max())
        assert np.percentile(deviation, 95) < {2: 26, 3: 26, 4: 20}[depth], (depth, np.percentile(deviation, 95))

    def centroid(poly):
        vertices = xy[list(poly)]
        local = vertices-vertices[0]
        following = np.roll(local, -1, axis=0)
        return vertices[0] + (hexpenta._cross(local, following)[:, None]*(local+following)).sum(axis=0)/(6*areas[poly])

    band = set().union(*core_rows)
    angles = []
    for (a, b), pair in by_edge.items():
        if len(pair) == 2 and any(p in band for p in pair):
            face = xy[b]-xy[a]
            direction = centroid(pair[1])-centroid(pair[0])
            angles.append(np.degrees(np.arctan2(abs(face@direction), abs(hexpenta._cross(face, direction)))))
    assert max(angles) < 25, max(angles)
    assert result.metrics['core_edge_aspect_p99'] < 2.5
