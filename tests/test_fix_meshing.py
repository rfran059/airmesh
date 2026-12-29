"""Regression tests for the meshing-core review fixes."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from airmesh import (channel_size, cgrid, cgrid_aspect, hexcore, hexpenta, mesher,
                     polycore, quality, sizefield, wake)


def sharp(angle=0.0, n=61):
    t = np.linspace(0, np.pi, n)
    x = (1 + np.cos(t)) / 2
    half = 0.6 * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2
                  + 0.2843*x**3 - 0.1036*x**4)
    half[[0, -1]] = 0
    camber = 0.06 * x * (1 - x)
    wall = np.vstack([np.column_stack([x, camber + half]),
                      np.column_stack([x, camber - half])[-2::-1]]) * 100
    a = np.deg2rad(angle)
    return wall @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def _square_grid():
    xy = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    quads = np.array([[0, 1, 2, 3]], dtype=int)
    boundary = {'inlet': [(3, 0)], 'outlet': [(1, 2)],
                'top': [(2, 3)], 'bottom': [(0, 1)]}
    blocks = {'cgrid_layer_sj': 1.0, 'cgrid_cap_sj': 1.0,
              'cgrid_core_sj': 1.0, 'cgrid_core_quads': 1,
              'cgrid_wake_guides': 0}
    return xy, quads, np.zeros((0, 3), dtype=int), [], boundary, blocks


class _Captured(Exception):
    pass


def test_quad_core_share_requires_quads_and_meaningful_share():
    assert cgrid._quad_core_share_ok(np.zeros((3, 4), int), np.zeros((0, 3), int))
    assert not cgrid._quad_core_share_ok(np.zeros((0, 4), int), np.zeros((3, 3), int))
    # Half triangles is not a quad core.
    assert not cgrid._quad_core_share_ok(np.zeros((10, 4), int), np.zeros((10, 3), int))
    # A rare BL-termination triangle is tolerated (same share rule as quality).
    assert cgrid._quad_core_share_ok(np.zeros((1000, 4), int), np.ones((1, 3), int))
    assert not cgrid._quad_core_share_ok(np.zeros((1000, 4), int), np.ones((5, 3), int))


def test_channel_clamp_is_applied_before_gap_station_budget(monkeypatch):
    walls = [sharp(), 0.72 * sharp() + [77.0, 23.0]]
    p = mesher.MeshParams(topology='quadrilateral', dy1_mm=.012, layers=10,
                          growth=1.18, channel_size_mm=.02, max_size_mm=14.0,
                          min_size_mm=.01, channel_length_c=1.0)
    span = float(np.ptp(walls[0][:, 0]))
    joined = np.vstack(walls)
    xmin, ymin = joined.min(axis=0)
    xmax, ymax = joined.max(axis=0)
    box = (xmin - p.inlet_c * span, ymin - p.bottom_c * span,
           xmax + p.outlet_c * span, ymax + p.top_c * span)
    bands = channel_size.corridors(walls, box, p.channel_length_c)
    expected = channel_size.clamped_target(bands, p.channel_size_mm, p.max_size_mm)
    assert expected > p.channel_size_mm        # the fixture really needs clamping
    seen = []
    original_gap = cgrid._gap_stations

    def spy(wall, outward, bands_, pe, target, chord):
        seen.append((target, float(pe.growth)))
        return original_gap(wall, outward, bands_, pe, target, chord)

    monkeypatch.setattr(cgrid, '_gap_stations', spy)
    monkeypatch.setattr(cgrid, '_core_mesh', lambda *a, **k: (_ for _ in ()).throw(_Captured()))
    with pytest.raises(_Captured):
        cgrid.build_grid(walls, p, None)
    assert seen and all(target == pytest.approx(expected) for target, _ in seen)
    assert p.channel_size_clamped_mm == pytest.approx(expected)


def test_core_mesh_receives_per_interface_last_layer_heights(monkeypatch):
    walls = [sharp(), 0.72 * sharp() + [77.0, 23.0]]
    heights = (0.01, 0.004)
    p = mesher.MeshParams(topology='triangular', dy1_mm=heights[0],
                          element_dy1_mm=heights, layers=6, growth=1.15,
                          max_size_mm=30.0, min_size_mm=.001)
    captured = {}

    def fake_core_mesh(xy, interfaces, wake_, *args, **kwargs):
        captured['last_heights'] = kwargs.get('last_heights')
        raise _Captured()

    monkeypatch.setattr(cgrid, '_core_mesh', fake_core_mesh)
    with pytest.raises(_Captured):
        cgrid.build_grid(walls, p, None)
    factor = p.growth ** (p.layers - 1)
    assert captured['last_heights'] == pytest.approx([h * factor for h in heights])


def test_per_element_last_layer_warning_uses_the_thinnest_interface(monkeypatch):
    monkeypatch.setattr(cgrid, 'build_grid', lambda *a, **k: _square_grid())
    p = mesher.MeshParams(topology='quadrilateral', dy1_mm=.01,
                          element_dy1_mm=(.02, .005), layers=3, growth=1.1,
                          max_size_mm=30.0, min_size_mm=.02)
    result = mesher.build([sharp(), 0.72 * sharp() + [77.0, 23.0]], p)
    worst = min(.02, .005) * p.growth ** (p.layers - 1)
    assert any('min cell size capped' in w and f'{2 * worst:.3g}' in w
               for w in result.warnings), result.warnings


def test_aspect_cap_is_wired_and_reverted_on_failure(monkeypatch):
    monkeypatch.setattr(cgrid, 'build_grid', lambda *a, **k: _square_grid())
    calls = []

    def ok_cap(xy, quads, free, cap, sj_floor=0.2):
        calls.append((np.array(free), cap, sj_floor))
        return xy.copy(), {'ok': True, 'max_before': 5.0, 'max_after': 2.0,
                           'sj_after': 1.0}

    monkeypatch.setattr(cgrid_aspect, 'cap_aspect', ok_cap)
    p = mesher.MeshParams(topology='quadrilateral', dy1_mm=.01, layers=1,
                          max_size_mm=30.0, min_size_mm=.001, aspect_cap=2.0)
    result = mesher.build([sharp()], p)
    assert calls and not calls[0][0].any()       # every node lies on a boundary edge
    assert calls[0][1] == 2.0 and calls[0][2] == pytest.approx(quality.SJ_FLOOR)
    assert any('aspect cap 2' in w and 'max aspect' in w for w in result.warnings)

    def failed_cap(xy, quads, free, cap, sj_floor=0.2):
        return xy.copy(), {'ok': False, 'max_before': 5.0, 'max_after': 5.0,
                           'sj_after': 1.0}

    monkeypatch.setattr(cgrid_aspect, 'cap_aspect', failed_cap)
    failed = mesher.build([sharp()], p)
    assert any('aspect cap 2 not applied' in w for w in failed.warnings)
    assert failed.passed


def test_cap_aspect_rejects_floor_violating_candidate(monkeypatch):
    n = 5
    xs = np.array([0., 1., 2., 2.004, 3., 4.])
    ys = np.arange(n, dtype=float)
    xy = np.array([[x, y] for y in ys for x in xs], dtype=float)
    quads = np.array([[j * len(xs) + i, j * len(xs) + i + 1,
                       (j + 1) * len(xs) + i + 1, (j + 1) * len(xs) + i]
                      for j in range(n - 1) for i in range(len(xs) - 1)], dtype=int)
    free = np.ones(len(xy), bool)
    free[0] = free[-1] = False
    calls = []

    def fake_sj(points, cells):
        calls.append(points)
        return np.full(len(cells), .5 if len(calls) == 1 else .05)

    monkeypatch.setattr(cgrid_aspect.quality, 'quad_sj', fake_sj)
    out, info = cgrid_aspect.cap_aspect(xy, quads, free, cap=8.0, sj_floor=0.2)
    assert info['valid'] is False and info['ok'] is False
    assert np.array_equal(out, xy)


def test_apply_to_grid_raises_when_cap_cannot_be_met(monkeypatch):
    xy, quads, _ = (np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]),
                    np.array([[0, 1, 2, 3]]), 1)
    monkeypatch.setattr(cgrid_aspect, 'cap_aspect',
                        lambda *a, **k: (xy, {'ok': False}))
    with pytest.raises(ValueError, match='aspect cap'):
        cgrid_aspect.apply_to_grid(xy, quads, 1, (0., 0., 1., 1.), 2.0)


def test_channel_size_without_bands_warns_and_records_zero_metric(monkeypatch):
    def fake_build_grid(elements, params, *args, **kwargs):
        channel_size.add_fields(None, [], params, 100.0)
        xy, quads, tris, polys, boundary, blocks = _square_grid()
        blocks['channel_size_bands'] = getattr(params, 'channel_size_bands', 0)
        return xy, quads, tris, polys, boundary, blocks

    monkeypatch.setattr(cgrid, 'build_grid', fake_build_grid)
    p = mesher.MeshParams(topology='quadrilateral', dy1_mm=.01, layers=1,
                          max_size_mm=30.0, min_size_mm=.001, channel_size_mm=.5)
    result = mesher.build([sharp()], p)
    assert result.metrics['channel_size_bands'] == 0
    assert any('no refinement corridor was built' in w for w in result.warnings)


def test_removed_dead_modules_and_hooks():
    here = Path(mesher.__file__).parent
    assert not (here / 'cgrid_relax.py').exists()
    assert not hasattr(mesher, '_set_background')
    assert 'noses' in inspect.signature(cgrid._core_mesh).parameters
    assert 'cgrid_nose_guides' in Path(cgrid.__file__).read_text(encoding='utf-8')


@pytest.mark.parametrize('kwargs, match', [
    ({'wake_thickness_c': 0.0}, 'wake thickness'),
    ({'wake_thickness_c': float('nan')}, 'wake thickness'),
    ({'wake_ratio': 0.0}, 'ratio'),
    ({'wake_ratio': 1.5}, 'ratio'),
])
def test_wake_ratio_and_thickness_are_validated(kwargs, match):
    with pytest.raises(ValueError, match=match):
        mesher.MeshParams(**kwargs).validate()


def test_normalised_rejects_explicit_msh_version_mismatch_before_coercing():
    p = mesher.MeshParams(topology='polyhedral')
    assert p.msh_version is None
    assert p.normalised().msh_version == '4.2'
    assert mesher.MeshParams(topology='quadrilateral').normalised().msh_version == '2.2'
    with pytest.raises(ValueError, match='polyhedral writes MSH 4.2'):
        mesher.MeshParams(topology='polyhedral', msh_version='2.2').normalised()
    with pytest.raises(ValueError, match='allowlisted'):
        mesher.MeshParams(topology='quadrilateral', msh_version='4.1').normalised()


def test_sizefield_scales_domain_and_wake_from_main_chord_not_combined_bbox():
    main = sharp()
    aft = 0.72 * sharp() + np.array([500.0, 0.0])
    X, Y, size, ext = sizefield.size_map([main, aft], max_size_mm=30.0,
                                         dy1_mm=.01, layers=5, growth=1.2, n=24)
    joined = np.vstack([main, aft])
    xmin, xmax = joined[:, 0].min(), joined[:, 0].max()
    chord = float(np.ptp(main[:, 0]))
    assert ext[0] == pytest.approx(xmin - 2.0 * chord)
    assert ext[1] == pytest.approx(xmax + 4.0 * chord)


def test_channel_corridor_uses_chord_frame_for_pitched_stack():
    def pair(angle):
        a = np.deg2rad(angle)
        fore = sharp(angle)
        u = np.array([np.cos(a), np.sin(a)])
        n = np.array([-np.sin(a), np.cos(a)])
        aft = 0.72 * fore + 77.0 * u + 23.0 * n
        return [fore, aft]

    bands0 = channel_size.corridors(pair(0.0), (-300., -300., 600., 300.), 1.0)
    bands12 = channel_size.corridors(pair(12.0), (-300., -300., 600., 300.), 1.0)
    assert len(bands0) == len(bands12) == 1, (len(bands0), len(bands12))
    w0 = np.median(bands0[0].high - bands0[0].low)
    w12 = np.median(bands12[0].high - bands12[0].low)
    assert w12 == pytest.approx(w0, rel=0.05)
    assert np.all(bands12[0].high > bands12[0].low)
    assert channel_size.band_is_clear(bands12[0], pair(12.0))


def test_solve_diagonals_integrality_and_shared_time_budget(monkeypatch):
    points = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    quads = [[0, 1, 2, 3]]
    tris = np.zeros((0, 3), dtype=int)
    calls = []

    def fake_milp(c=None, **kwargs):
        calls.append({'c': c, **kwargs})
        n = len(kwargs['integrality'])
        if len(calls) == 1:
            return SimpleNamespace(x=None)
        return SimpleNamespace(x=np.zeros(n))

    monkeypatch.setattr(hexcore, 'milp', fake_milp)
    out = hexcore._solve_diagonals(points, quads, tris, {}, {0: (True, True)},
                                   forced={0: 1})
    assert out.tolist() == [0]
    first, second = calls
    integrality = first['integrality']
    assert integrality.tolist() == [1.0] + [0.0] * (len(integrality) - 1)
    assert first['c'][0] < -1e5          # soft preference for the requested diagonal
    assert first['options']['time_limit'] <= 45.0 + 1e-9
    assert second['options']['time_limit'] <= first['options']['time_limit'] + 1e-9


def test_wall_plan_diagonal_only_forced_when_geometry_allowed():
    points = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    quads = [[0, 1, 2, 3]]
    tris = np.zeros((0, 3), dtype=int)
    # Option 1 is geometrically disallowed, so the preference cannot pick it.
    assert hexcore._solve_diagonals(points, quads, tris, {}, {0: (True, False)},
                                    forced={0: 1}).tolist() == [0]
    assert hexcore._solve_diagonals(points, quads, tris, {}, {0: (True, True)},
                                    forced={0: 1}).tolist() == [1]


def test_dual_topology_builds_square_polygons_once():
    points = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    bnext = {0: 1, 1: 2, 2: 3, 3: 0}
    polys, interior, boundary, cen = hexcore._build_dual_topology(points, tris, bnext)
    assert len(polys) == 4 and interior == {}
    assert all(len(p) >= 3 and len(set(p)) == len(p) for p in polys)
    assert set(boundary) == {0, 1, 2, 3}


def test_hexcore_gate_uses_the_sj_floor_with_margin():
    floor_deg = math.degrees(math.asin(quality.SJ_FLOOR))
    assert not hexcore._gate_ok(floor_deg)
    assert hexcore._gate_ok(floor_deg + 0.5)
    assert not hexcore._gate_ok(5.0)


def test_regularise_walls_recomputes_wall_targets_after_each_pass(monkeypatch):
    polygons = [(0, 1, 2, 3, 4)]
    target_calls = []
    polish_targets = []

    def fake_cells(polygons_, boundary):
        return {0: 0}

    def fake_targets(xy, polygons_, boundary):
        target_calls.append(np.asarray(xy).copy())
        i = len(target_calls)
        return (np.array([i]), np.zeros((1, 2)), np.ones((1, 1)), np.ones((1, 2)))

    def fake_polish(xy, polygons_, preserve=0, wall_targets=None):
        polish_targets.append(int(wall_targets[0][0]))
        return np.asarray(xy) + 0.01

    monkeypatch.setattr(hexpenta, '_wall_cells', fake_cells)
    monkeypatch.setattr(hexpenta, '_wall_targets', fake_targets)
    monkeypatch.setattr(hexpenta, 'polish', fake_polish)
    monkeypatch.setattr(hexpenta, 'aspect_summary',
                        lambda xy, p: {'core_edge_aspect_p99': 1.0,
                                       'core_edge_aspect_max': 1.0})
    monkeypatch.setattr(hexpenta, '_transition_polish',
                        lambda xy, p, w, preserve, **kw: xy)
    points = np.zeros((5, 2))
    out = hexpenta.regularise_walls(points, polygons, {})
    assert len(target_calls) == 3
    assert polish_targets == [1, 2]
    assert not np.array_equal(out, points)


def test_polycore_repair_budget_is_shared_closure_state():
    # The budget list must live outside _fan_patch_cover so successive repair
    # patches draw from one allowance instead of resetting it each call.
    source = inspect.getsource(polycore.polygonize)
    assert source.index('repair_budget = [') < source.index('def _fan_patch_cover')
