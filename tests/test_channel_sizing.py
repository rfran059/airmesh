"""Sizing controls must change exported geometry, or say they cannot."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from airmesh import cgrid, channel_size, mesher, placement, quality, runner
from airmesh.fluent_cli import read_msh as _read_msh


def read_msh(path):
    """The channel tests read a classic mesh without polygons; drop the 5th value."""
    xy, quads, tris, zones, polys = _read_msh(path)
    return xy, quads, tris, zones

from test_cgrid import sharp_section


def foils(offset_y=23.):
    return [sharp_section(), .72 * sharp_section(8) + [77., offset_y]]


def gap_cells(xy, cells, box=(81, 95, 8, 17)):
    centre = xy[cells].mean(axis=1)
    keep = ((box[0] < centre[:, 0]) & (centre[:, 0] < box[1])
            & (box[2] < centre[:, 1]) & (centre[:, 1] < box[3]))
    polygons = xy[cells[keep]]
    return np.abs(cgrid._cross(polygons, np.roll(polygons, -1, axis=1)).sum(axis=1)) / 2


def test_the_corridor_sits_in_the_gap_and_reaches_past_the_first_trailing_edge():
    walls = foils()
    bands = channel_size.corridors(walls, (-300., -200., 500., 300.), 1.0)
    assert len(bands) == 1
    band = bands[0]
    gap = band.x < walls[0][:, 0].max()
    assert np.any(gap) and band.high[gap].min() > band.low[gap].max()
    assert band.x.max() == pytest.approx(walls[1][:, 0].max())
    x = walls[0][:, 0].max() + .75 * (band.x.max() - walls[0][:, 0].max())
    underside = channel_size.intersections(walls[1], x).min()
    assert 0 < underside - np.interp(x, band.x, band.high) < 1.0
    widths = band.high - band.low
    assert np.all(widths > 0) and np.isfinite(widths).all()


def test_the_band_follows_the_upper_aft_surface_if_the_stack_is_reflected():
    walls = [wall * [1., -1.] for wall in foils()]
    band, = channel_size.corridors(walls, (-300., -200., 500., 300.), 1.)
    x = 135.
    upper = channel_size.intersections(walls[1], x).max()
    assert 0 < np.interp(x, band.x, band.low) - upper < 1.


def test_gap_station_refinement_keeps_inflation_height_and_shrinks_shared_edges():
    walls = foils()
    bands = channel_size.corridors(walls, (-300., -200., 500., 300.), 1.)
    wall, outward, downstream, chord = cgrid._wall_frame(walls[1])
    p = mesher.MeshParams(topology='quadrilateral', dy1_mm=.012, layers=10, growth=1.18)
    dense, normals = cgrid._gap_stations(wall, outward, bands, p, .6, chord)
    assert len(dense) > len(wall)
    assert all(np.any(np.all(dense == point, axis=1)) for point in wall)
    xy, _, _, _, _, _, _, _, outer, _ = cgrid._structured(dense, normals, downstream, p)
    span = (xy[outer[:-1], 0] > 106.) & (xy[outer[:-1], 0] < 135.)
    facing = span & (normals[:-1, 1] < -.5)
    assert facing.sum() > 30
    assert np.percentile(np.linalg.norm(np.diff(xy[outer], axis=0)[facing], axis=1), 90) < .7
    np.testing.assert_allclose(np.linalg.norm(xy[len(dense)-1:2*len(dense)-1] - dense, axis=1), p.dy1_mm)


@pytest.mark.parametrize('topology', ['quadrilateral'])
def test_channel_cell_size_refines_the_gap_in_the_export(tmp_path, topology):
    """The knob must change real exported cells: this is the reported bug."""
    walls = foils()
    payload = {'mesh': {'topology': topology, 'max_size_mm': 14,
                        'cgrid_wake_guides': 0, 'min_size_mm': .01},
               'sizing': {'layers': 10, 'growth': 1.18}}

    def build(target):
        payload['mesh']['channel_size_mm'] = target
        params = runner.mesh_params(payload, .012)
        path = tmp_path / f'{topology}_{target:g}.msh'
        result = mesher.build_and_write(walls, params, path)
        xy, quads, tris, zones = read_msh(path)
        assert int(result.metrics['inverted']) == 0
        cgrid._check_connectivity(quads, tris, zones)
        areas = np.r_[gap_cells(xy, quads), gap_cells(xy, tris)] if len(tris) else gap_cells(xy, quads)
        assert len(areas) > 20
        return areas

    base, fine = build(0.), build(.6)
    assert len(fine) >= 1.8 * len(base), (len(base), len(fine))
    assert np.median(fine) <= .55 * np.median(base), (np.median(base), np.median(fine))


def test_channel_size_leaves_the_far_field_alone(tmp_path):
    walls = foils()
    payload = {'mesh': {'topology': 'quadrilateral', 'max_size_mm': 14,
                        'cgrid_wake_guides': 0, 'min_size_mm': .01},
               'sizing': {'layers': 10, 'growth': 1.18}}

    def far_cells(target):
        payload['mesh']['channel_size_mm'] = target
        path = tmp_path / f'far_{target:g}.msh'
        mesher.build_and_write(walls, runner.mesh_params(payload, .012), path)
        xy, quads, tris, _ = read_msh(path)
        areas = gap_cells(xy, quads, (-120, -20, -120, 120))
        return len(areas), float(np.median(areas))

    base_n, base_med = far_cells(0.)
    fine_n, fine_med = far_cells(.6)
    assert abs(fine_n - base_n) <= .03 * base_n   # no refinement leaks out there
    assert fine_med == pytest.approx(base_med, rel=.10)


def test_removed_core_controls_are_not_exposed():
    """Geometry layers and the mapped-block core controls were removed in 5.0."""
    html = (__import__('pathlib').Path(__file__).resolve().parent.parent
            / 'static' / 'index.html').read_text(encoding='utf-8')
    for gone in ('id="coreGrowth"', 'id="coreFirstRow"', 'id="layeredCore"',
                 'id="cgridBlockRows"', 'id="wallCells"', 'id="curvature"',
                 'id="teTrim"', 'id="aspectCap"', 'id="sizeMap"'):
        assert gone not in html, gone
    assert 'id="cgridColumns"' in html
    assert 'id="topology"' in html
    for mode in ('triangular', 'quadrilateral', 'hexagonal', 'polyhedral'):
        assert f'<option value="{mode}"' in html
    assert '<option value="quad"' not in html
    assert html.index('<option value="hexagonal"') < html.index('<option value="polyhedral"')
    assert 'anchored <b>tail to front' not in html     # stale anchor help removed


def test_channel_size_is_rejected_outside_the_size_range():
    with pytest.raises(ValueError):
        mesher.MeshParams(topology='quad', channel_size_mm=30., max_size_mm=14.).validate()
    with pytest.raises(ValueError):
        mesher.MeshParams(topology='quadrilateral', channel_length_c=0.).validate()
    # Equal to max is accepted (inclusive) so a clamped 100%-of-max value works.
    mesher.MeshParams(topology='quadrilateral', channel_size_mm=14., max_size_mm=14.,
                      min_size_mm=.01).validate()


def test_saved_channel_size_outside_min_max_is_clamped_by_runner():
    """The two-airfoil worker bug: a stale UI channel size crossed validation."""
    def params(channel):
        return runner.mesh_params(
            {'mesh': {'topology': 'quadrilateral', 'max_size_mm': 14,
                      'min_size_mm': .02, 'channel_size_mm': channel},
             'sizing': {'layers': 10, 'growth': 1.18}}, .012)

    low = params(.001)
    high = params(30.)
    assert low.channel_size_mm == pytest.approx(.02)
    assert high.channel_size_mm == pytest.approx(14.)
    low.validate()
    high.validate()


def test_over_fine_channel_target_is_clamped_not_fatal():
    """A stale sub-min channel size is clamped, then the 150k corridor cap raises it."""
    payload = {'mesh': {'topology': 'quadrilateral', 'max_size_mm': 14,
                        'min_size_mm': .02, 'channel_size_mm': .001,
                        'cgrid_wake_guides': 0},
               'sizing': {'layers': 10, 'growth': 1.18}}
    p = runner.mesh_params(payload, .012)
    result = mesher.build(foils(), p)
    assert result.passed
    assert any("150,000-cell corridor budget" in w for w in result.warnings)


def test_the_corridor_grades_into_the_core_instead_of_stepping(tmp_path):
    """The reported bug: cells leaving the layers into the refined channel were huge.

    The old single ramp reached max_size over 0.055*chord (a ~2.8x jump per cell) and at
    0.2 mm it dropped min scaled J to 0.193, so the whole corridor was rebuilt away. The
    two-stage ramp holds the band and still passes the gates.
    """
    foil = (Path.home() / 'Documents/Highlander Racing/26E-Aerodynamics/Wing Coords'
            / 'xflr5/BE122 125.dat')
    if not foil.is_file():
        pytest.skip('local Highlander Racing section not available')
    spec = {'path': str(foil), 'n_per_surface': 90, 'pivot_frac': 0, 'chord_mm': 100}
    payload = {'elements': [spec, dict(spec, chord_mm=85, dx_c=.8, dy_c=.1, aoa_deg=14,
                                             mode='absolute', anchor='front')],
               'mesh': {'topology': 'quadrilateral', 'max_size_mm': 30,
                        'min_size_mm': .0072, 'channel_size_mm': .2, 'channel_length_c': 1.5},
               'sizing': {'mode': 'yplus', 'y_plus': .8, 'layers': 20, 'growth': 1.1},
               'flow': {'U': 15}}
    specs = runner.build_elements(payload)
    main, per = runner.resolve_sizing(payload, specs)
    params = runner.mesh_params(payload, main.dy1_mm, tuple(e.dy1_mm for e in per))
    path = tmp_path / 'graded.msh'
    result = mesher.build_and_write(placement.place(specs), params, path)
    assert result.passed
    assert not any('rebuilt without it' in w for w in result.warnings), result.warnings

    xy, quads, tris, zones = read_msh(path)
    cgrid._check_connectivity(quads, tris, zones)
    stop = len(quads) - result.metrics['cgrid_core_quads']
    layer_edges = np.sort(cgrid._cell_edges(quads[:stop]), axis=1)
    edges, counts = np.unique(layer_edges, axis=0, return_counts=True)
    walls = {tuple(sorted(edge)) for name, group in zones.items()
             if name.startswith('airfoil_') for edge in group}
    interface = {tuple(edge) for edge in edges[counts == 1]} - walls
    lengths, cell_sizes, overlap_sizes = [], [], []
    band, = channel_size.corridors(placement.place(specs), (-300., -300., 600., 300.), 1.5)
    for cells in (quads[stop:], tris):
        for cell in cells:
            for a, b in zip(cell, np.roll(cell, -1)):
                if tuple(sorted((a, b))) in interface:
                    x, y = (xy[a] + xy[b]) / 2
                    lo, hi = np.interp(x, band.x, band.low), np.interp(x, band.x, band.high)
                    if lo - .65 < y < hi + .65:
                        pts = xy[cell]
                        size = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).max()
                        if 106 < x < 145:
                            lengths.append(np.linalg.norm(xy[a] - xy[b]))
                            cell_sizes.append(size)
                        elif 88 < x < 98:
                            overlap_sizes.append(size)
    assert len(lengths) > 100
    assert np.percentile(lengths, 90) <= .24
    assert np.percentile(cell_sizes, 90) <= .32
    assert len(overlap_sizes) > 50
    assert np.percentile(overlap_sizes, 90) <= .32
    print('interface p90 longest edge (mm): overlap', np.percentile(overlap_sizes, 90),
          'aft underside', np.percentile(cell_sizes, 90))
    polygons = xy[quads]
    area = np.abs(cgrid._cross(polygons, np.roll(polygons, -1, axis=1)).sum(axis=1)) / 2
    centre = polygons.mean(axis=1)
    keep = (centre[:, 0] > 90) & (centre[:, 0] < 170) & (centre[:, 1] > -10) & (centre[:, 1] < 30)
    edge = {}
    for i in np.flatnonzero(keep):
        for k in range(4):
            edge.setdefault(tuple(sorted((quads[i, k], quads[i, (k + 1) % 4]))), []).append(i)
    ratio = np.array([max(area[c[0]], 1e-9) / max(area[c[1]], 1e-9) if area[c[0]] > area[c[1]]
                      else max(area[c[1]], 1e-9) / max(area[c[0]], 1e-9)
                      for c in edge.values() if len(c) == 2])
    assert np.median(ratio) < 1.6, float(np.median(ratio))
    assert np.percentile(ratio, 99) < 4.0, float(np.percentile(ratio, 99))
    # and the corridor still holds its target past the first trailing edge
    deep = (centre[:, 0] > 110) & (centre[:, 0] < 160) & (centre[:, 1] > 0) & (centre[:, 1] < 25)
    assert np.median(area[deep]) < .09, float(np.median(area[deep]))
