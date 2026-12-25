from dataclasses import replace

import numpy as np
import pytest

from test_cgrid import read_mesh, sharp_section
from airmesh import hexpenta, mesher, runner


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
    assert poly0 == poly1
    assert zones0 == zones1
    assert sum(len(p) in (5, 6) for p in poly1) > 0.7*len(poly1)
    np.testing.assert_array_equal(xy0[quad0], xy1[quad1])
    baseline = hexpenta.aspect_summary(xy0, poly0)
    assert result.metrics['core_edge_aspect_p99'] < 0.85*baseline['core_edge_aspect_p99']
    area = lambda xy, ps: sum(.5*np.sum(hexpenta._cross(xy[list(p)], xy[np.roll(p, -1)])) for p in ps)
    assert area(xy0, poly0) == pytest.approx(area(xy1, poly1))
    assert (tmp_path/'hex-penta_fluent.msh').stat().st_size > 0
