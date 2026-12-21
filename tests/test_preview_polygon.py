"""Polygon (MSH 4.2, gmsh type 34) support in the preview renderer."""

from __future__ import annotations

import math

import numpy as np
import pytest

from airmesh import preview

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def polygon_msh(tmp_path_factory):
    """Write a small MSH 4.2 ASCII mesh with polygon cells and a wall zone."""
    import gmsh

    path = tmp_path_factory.mktemp("polygon_preview") / "polygon.msh"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.2)
        gmsh.model.add("polygon_preview")

        # 1D wall zone along y = 0, chord = 240.5 mm.
        wall = gmsh.model.addDiscreteEntity(1)
        wall_tags = [1, 2, 3, 4, 5]
        wall_coords = []
        for x in (0.0, 60.0, 120.0, 180.0, 240.5):
            wall_coords.extend([float(x), 0.0, 0.0])
        gmsh.model.mesh.addNodes(1, wall, wall_tags, wall_coords)
        gmsh.model.mesh.addElementsByType(wall, 1, [], [1, 2, 2, 3, 3, 4, 4, 5])
        gmsh.model.addPhysicalGroup(1, [wall], name="airfoil_1_wall")

        # 2D discrete surface: a square (4 nodes), a hexagon (6 nodes) and a
        # far-away square that must be clipped out of the crop window.
        poly_tags = list(range(6, 20))
        poly_coords = []

        def add_polygon(points):
            start = len(poly_coords) // 3 + 6
            for x, y in points:
                poly_coords.extend([float(x), float(y), 0.0])
            return list(range(start, start + len(points)))

        square = add_polygon([(55.0, 1.0), (62.0, 1.0), (62.0, 4.0), (55.0, 4.0)])
        hexagon = add_polygon([
            (60.0 + 3.0 * math.cos(2 * math.pi * i / 6),
             8.0 + 3.0 * math.sin(2 * math.pi * i / 6))
            for i in range(6)
        ])
        far = add_polygon([(195.0, 25.0), (205.0, 25.0), (205.0, 35.0), (195.0, 35.0)])

        surface = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, surface, poly_tags, poly_coords)
        gmsh.model.mesh.addPolygons(
            surface, [],
            square + hexagon + far,
            [len(square), len(hexagon), len(far)],
        )
        gmsh.model.addPhysicalGroup(2, [surface], name="fluid")
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def test_read_returns_polygon_cells_segments_and_centroids(polygon_msh):
    conns, kinds, xyz, walls, wall_edges = preview._read(polygon_msh)

    assert walls, "wall physical group should be read"
    assert len(wall_edges) == 4

    polygon_blocks = [
        (conn, kind) for conn, kind in zip(conns, kinds) if int(kind[0]) == 34
    ]
    assert len(polygon_blocks) == 1
    cells, kind = polygon_blocks[0]
    assert len(kind) == 3
    assert sorted(len(cell) for cell in cells) == [4, 4, 6]

    centroids = sorted(
        (tuple(np.round(xyz[cell].mean(axis=0), 6)) for cell in cells)
    )
    assert centroids == sorted([
        (58.5, 2.5),
        (60.0, 8.0),
        (200.0, 30.0),
    ])

    # Consecutive boundary nodes close each polygon loop.
    square = next(cell for cell in cells if len(cell) == 4
                  and abs(xyz[cell][:, 0].mean() - 58.5) < 1e-9)
    segs = preview._polygon_edges(square, xyz)
    assert segs.shape == (4, 2, 2)
    np.testing.assert_allclose(segs[0], xyz[square[:2]])
    np.testing.assert_allclose(segs[-1], xyz[square[[-1, 0]]])

    all_centroids = preview._centroids(conns, kinds, xyz)
    assert len(all_centroids) == 3
    np.testing.assert_allclose(
        sorted(all_centroids.tolist()),
        sorted(np.array(centroids).tolist()),
    )


def test_png_outputs_for_polygon_mesh(polygon_msh, tmp_path):
    crop = preview.crop_png(polygon_msh, tmp_path / "crop.png",
                            station=0.25, chord_mm=240.5)
    overview = preview.overview_png(polygon_msh, tmp_path / "overview.png")

    for out in (crop, overview):
        assert out.exists()
        data = out.read_bytes()
        assert len(data) > 1000
        assert data[:8] == PNG_MAGIC
