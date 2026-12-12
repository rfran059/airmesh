from collections import Counter
from pathlib import Path

import gmsh
import numpy as np
import pytest

from airmesh import cgrid, cgrid_blocks, mesher, placement, quality


@pytest.mark.parametrize('angle', [-12, 0, 12])
def test_mshd_structured_passes_at_normal_settings(tmp_path, angle):
    fixture = (Path.home() / 'Documents/Highlander Racing/26E-Aerodynamics'
               / 'Wing Coords/xflr5/MSHD.dat')
    if not fixture.is_file():
        pytest.skip('local Highlander Racing MSHD fixture not available')
    elements = placement.place([placement.ElementSpec(
        str(fixture), chord_mm=100, aoa_deg=angle, mirror='auto', n_per_surface=90,
        nose_cluster=0.6)])
    params = mesher.MeshParams(topology='cgrid_blocks', dy1_mm=0.009617, layers=16,
                              cgrid_wake_columns=16, cgrid_block_rows=56,
                              inlet_c=2, outlet_c=4, top_c=2, bottom_c=2)
    path = tmp_path / 'mshd.msh'
    result = mesher.build_and_write(elements, params, path, fluent=True)
    assert result.passed, result.gates
    xy, quads, tris, zones = read_mesh(path)
    native = path.with_stem('mshd_fluent').read_text(encoding='ascii')
    assert '\n(2 2)\n' in native
    # One mixed fluid cell section (element type 0) with a per-cell type list;
    # the old writer emitted a second `zone 2` block per element type.
    assert f'(12 (2 1 {len(quads):x} 1 0)(' in native
    assert native.count('(12 (2 ') == 1
    assert 'wall airfoil_1_wall)' in native
    assert len(tris) == 0
    assert result.metrics['cgrid_core_sj'] >= 0.2
    assert np.all(quality.quad_sj(xy, quads) > 0)
    assert len(zones['airfoil_1_wall']) == len(elements[0]) - 1
    wall = xy[np.unique(zones['airfoil_1_wall'])]
    le = wall[np.argmin(wall[:, 0])]
    near = np.linalg.norm(wall - le, axis=1)
    first = np.linalg.norm(np.diff(wall[np.argsort(near)[:2]], axis=0)[0])
    # the leading edge keeps a finite station spacing: one column per station, so a
    # clustered cusp would fan the front of the core out of a near-point
    assert first > 0.25 * 100 / len(wall)
    top = np.sort(xy[np.unique(zones['top']), 0])
    gap = np.diff(top)
    # the block seam is not a size step; the top edge grades gently toward the corner
    assert np.max(np.maximum(gap[1:] / gap[:-1], gap[:-1] / gap[1:])) <= 2.05
    # the core grades from the last layer to the far-field size and then holds it, so the
    # band of sub-millimetre rows stays thin and the outer rows are not oversized
    fractions = cgrid_blocks._fractions(56, 0.1482 / (4.75 * 100), 11.5 / (4.75 * 100))
    rows = np.diff(fractions) * 220.0
    # the distribution is normalised, so the first row keeps its share of the reach
    assert rows[0] / rows.sum() == pytest.approx(0.1482 / (4.75 * 100), rel=0.06)
    assert int((rows < 1.0).sum()) <= 12
    assert rows.max() <= 14.0
    # and the rear wall keeps uniform columns: one oversized cell is what looked
    # under-refined behind the aerofoil
    outlet = np.array([np.linalg.norm(xy[a] - xy[b]) for a, b in zones['outlet']])
    assert outlet.max() / np.median(outlet) <= 2.2
    assert outlet.max() < 40.0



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


def read_mesh(path):
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.open(str(path))
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        xy = np.asarray(xyz).reshape(-1, 3)[np.argsort(tags), :2]
        tris = gmsh.model.mesh.getElementsByType(2)[1].reshape(-1, 3) - 1
        quads = gmsh.model.mesh.getElementsByType(3)[1].reshape(-1, 4) - 1
        zones = {}
        for dim, tag in gmsh.model.getPhysicalGroups():
            name = gmsh.model.getPhysicalName(dim, tag)
            zones[name] = []
            if dim == 1:
                for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
                    edges = gmsh.model.mesh.getElementsByType(1, ent)[1]
                    zones[name].extend(tuple(sorted(edge)) for edge in edges.reshape(-1, 2)-1)
        return xy, quads, tris, zones
    finally:
        gmsh.finalize()


@pytest.mark.parametrize('mode', ['cgrid', 'cgrid_blocks'])
@pytest.mark.parametrize('angle,reverse,columns', [(0, False, 16), (18, True, 28), (-18, False, 20)])
def test_cgrid_export_is_conforming_with_full_wall_layers(tmp_path, angle, reverse, columns, mode):
    wall = sharp_section(angle)
    p = mesher.MeshParams(topology=mode, dy1_mm=0.01, layers=16, max_size_mm=30,
                          inlet_c=2, outlet_c=4, top_c=2, bottom_c=2)
    p.cgrid_wake_columns = columns
    out = tmp_path / 'cgrid.msh'
    result = mesher.build_and_write([wall[::-1] if reverse else wall], p, out)
    xy, quads, tris, zones = read_mesh(out)
    assert set(zones) == {'inlet', 'outlet', 'top', 'bottom', 'airfoil_1_wall', 'fluid'}
    layers = 16 * 180 + 15 * columns + columns // 2
    if mode == 'cgrid_blocks':
        assert len(tris) == 0
        # upper surface, fan arc, lower surface, and two half-edge nose blocks
        assert result.metrics['cgrid_blocks'] == 5
        assert len(quads) > layers
        assert len(result.metrics['cgrid_block_sj']) == 5
        assert min(result.metrics['cgrid_block_sj']) > 0
        for zone in ('inlet', 'outlet', 'bottom', 'top'):
            nodes = np.unique(np.array(zones[zone]).ravel())
            assert len(nodes) > 1
            assert xy[nodes, 0].min() >= xy[:, 0].min() - 1e-6
            assert xy[nodes, 0].max() <= xy[:, 0].max() + 1e-6
            assert xy[nodes, 1].min() >= xy[:, 1].min() - 1e-6
            assert xy[nodes, 1].max() <= xy[:, 1].max() + 1e-6
    else:
        assert len(tris) > 0
        assert len(quads) == layers
    assert result.metrics['cgrid_wake_quads'] == 15 * columns + columns // 2
    assert np.all(quality.quad_sj(xy, quads) > 0)
    assert np.all(quality.tri_sicn(xy, tris) > 0)
    if mode == 'cgrid_blocks':
        assert result.metrics['cgrid_core_sj'] >= 0.2
        assert {g['name'] for g in result.gates} >= {'no inverted cells', 'core quad min sj'}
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


@pytest.mark.parametrize('mode', ['cgrid', 'cgrid_quad'])
def test_two_elements_have_independent_fans_and_nose_guides(tmp_path, mode):
    walls = [sharp_section(), sharp_section(12) * 0.72 + [70, -18]]
    p = mesher.MeshParams(topology=mode, layers=16, cgrid_wake_columns=20)
    out = tmp_path / 'stack.msh'
    result = mesher.build_and_write(walls, p, out)
    xy, quads, tris, zones = read_mesh(out)
    assert len(zones['airfoil_1_wall']) == len(zones['airfoil_2_wall']) == 180
    assert result.metrics['cgrid_wake_quads'] == 620
    # the horizontal split line is single-element only: in a stack every upstream
    # ray meets the element ahead, so no nose guide is placed
    assert result.metrics['cgrid_nose_guides'] == 0
    assert result.metrics['inverted'] == 0
    assert result.passed, result.gates
    if mode == 'cgrid_quad':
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
def test_single_element_far_field_columns_stay_even(angle):
    """The stretched band along the block diagonals is a column-width disparity."""
    p = mesher.MeshParams(topology='cgrid_blocks', dy1_mm=0.009617, layers=16)
    result = mesher.build([sharp_section(angle)], p)
    assert result.passed, result.gates
    assert result.metrics['cgrid_far_ratio'] < 2.0, result.metrics['cgrid_far_ratio']
    assert result.metrics['cgrid_core_sj'] >= 0.35, result.metrics['cgrid_core_sj']


def test_core_start_size_scales_the_first_core_row():
    """The 'first core row' control must actually move the ramp off the stack."""
    from airmesh import cgrid_blocks, mesher as m

    def thickness(mult):
        p = m.MeshParams(topology="cgrid_blocks", dy1_mm=.009617, layers=12, growth=1.2,
                         cgrid_block_rows=14, cgrid_wake_columns=6,
                         cgrid_core_first_mult=mult)
        xy, quads, tris, boundary, metrics = cgrid_blocks.build_grid(sharp_section(), p)
        core = quads[-metrics["cgrid_core_quads"]:]
        edges = np.stack([np.linalg.norm(xy[core[:, (i + 1) % 4]] - xy[core[:, i]], axis=1)
                          for i in range(4)], axis=1)
        return float(np.percentile(edges.min(axis=1), 5)), metrics

    base, _ = thickness(1.5)
    bigger, metrics = thickness(3.0)
    assert bigger > 1.6 * base
    assert metrics["cgrid_core_sj"] > .2


def test_metrics_report_the_worst_quad_angle():
    """A thin quad can keep a positive scaled Jacobian, so report the angle too."""
    from airmesh import quality

    xy = np.array([[0., 0.], [10., 0.], [10., 1.], [.05, .001],
                   [20., 0.], [30., 0.], [30., 1.], [20., 1.]])
    quads = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    m = quality.metrics(xy, quads)
    assert m["min_angle_deg"] < 2.0
    assert m["quads_below_15deg"] == 1