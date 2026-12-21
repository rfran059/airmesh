"""MSH 4.2 polygon (Gmsh 5.0 polytope) support: MSH write/read, Fluent type-7 export
and the fluent_cli round-trip.

A polygonal core is a mix of convex cells with 3-8 vertices; MSH 2.2 has no
element type for polygons, so those meshes are written as MSH 4.2 with a
``$Polytopes`` block (element type 34).  The polygon cell still has ordinary
2-node linear faces, so Fluent writes it as element type 7 inside the mixed
fluid zone without touching the face/zones code.
"""

import contextlib

import numpy as np
import pytest

from airmesh import export_fluent, export_msh, fluent_cli


def _mixed_mesh():
    """Quad + pentagon + triangle covering one strip, sharing all interior edges."""
    xy = np.array([
        [0.0, 0.0],   # 0
        [1.0, 0.0],   # 1
        [2.0, 0.0],   # 2
        [2.5, 0.5],   # 3
        [2.0, 1.0],   # 4
        [1.0, 1.0],   # 5
        [0.0, 1.0],   # 6
        [3.0, 0.5],   # 7
    ])
    quads = np.array([[0, 1, 5, 6]])
    tris = np.array([[4, 3, 7]])
    polys = [(1, 2, 3, 4, 5)]
    boundary = {
        "bottom": [(0, 1), (1, 2)],
        "outlet": [(2, 3), (3, 7), (7, 4)],
        "top": [(4, 5), (5, 6)],
        "inlet": [(6, 0)],
    }
    return xy, quads, tris, polys, boundary


def _hexagons():
    """Two 6-sided convex polygons sharing one edge (a honeycomb pair)."""
    r3 = np.sqrt(3.0) / 2.0
    xy = np.array([
        [1.0, 0.0],          # 0
        [0.5, r3],           # 1
        [-0.5, r3],          # 2
        [-1.0, 0.0],         # 3
        [-0.5, -r3],         # 4
        [0.5, -r3],          # 5
        [2.5, -r3],          # 6
        [2.0, 0.0],          # 7
        [1.0, -2 * r3],      # 8
        [2.0, -2 * r3],      # 9
    ])
    polys = [(0, 1, 2, 3, 4, 5), (6, 7, 0, 5, 8, 9)]
    boundary = {
        "top": [(0, 1), (1, 2), (2, 3)],
        "inlet": [(3, 4)],
        "bottom": [(4, 5), (5, 8), (8, 9)],
        "outlet": [(9, 6), (6, 7), (7, 0)],
    }
    return xy, polys, boundary


def _square_mesh():
    """A plain quad square (2.2-compatible) for the legacy path."""
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    quads = np.array([[0, 1, 2, 3]])
    boundary = {"inlet": [(3, 0)], "bottom": [(0, 1)],
                "outlet": [(1, 2)], "top": [(2, 3)]}
    return xy, quads, boundary


@contextlib.contextmanager
def _gmsh_open(path):
    """Open *path* in a fresh Gmsh session and always finalize it again."""
    import gmsh

    if gmsh.isInitialized():
        gmsh.finalize()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.open(str(path))
        yield gmsh
    finally:
        gmsh.finalize()


def _split_polygons(node_tags, num_nodes):
    parts = np.split(np.asarray(node_tags), np.cumsum(np.asarray(num_nodes))[:-1])
    return [tuple(int(v) for v in part) for part in parts]


def test_msh42_file_layout_has_polytopes_and_physical_zones(tmp_path):
    xy, quads, tris, polys, boundary = _mixed_mesh()
    path = export_msh.write_msh42(tmp_path / "mix.msh", xy, quads=quads, tris=tris,
                                  polys=polys, boundary=boundary)
    text = path.read_text(encoding="ascii")
    assert text.startswith("$MeshFormat\n4.2 0 8\n$EndMeshFormat")
    assert "$Polytopes" in text and "$EndPolytopes" in text
    assert "2 1 34 1" in text                     # one type-34 polygon block
    for name in ("bottom", "outlet", "top", "inlet", "fluid"):
        assert f'"{name}"' in text


def test_gmsh_reopens_the_4_2_mesh_and_returns_polygons(tmp_path):
    xy, quads, tris, polys, boundary = _mixed_mesh()
    path = export_msh.write_msh42(tmp_path / "mix.msh", xy, quads=quads, tris=tris,
                                  polys=polys, boundary=boundary)
    with _gmsh_open(path) as gmsh:
        surfaces = [tag for dim, tag in gmsh.model.getEntities(2)]
        assert len(surfaces) == 1
        surface = surfaces[0]
        node_tags, xyz, _ = gmsh.model.mesh.getNodes()
        coords = {int(tag): np.round(xyz[3 * k: 3 * k + 2], 12)
                  for k, tag in enumerate(node_tags)}

        poly_tags, poly_nodes, poly_counts = gmsh.model.mesh.getPolygons(surface)
        assert len(poly_tags) == 1
        assert list(poly_counts) == [5]
        returned = _split_polygons(poly_nodes, poly_counts)
        assert len(returned) == 1
        expected = [tuple(coords[i + 1]) for i in polys[0]]
        assert [tuple(coords[t]) for t in returned[0]] == expected

        quad_tags, quad_nodes = gmsh.model.mesh.getElementsByType(3)
        tri_tags, tri_nodes = gmsh.model.mesh.getElementsByType(2)
        line_tags, _ = gmsh.model.mesh.getElementsByType(1)
        assert len(quad_tags) == len(quads) and len(tri_tags) == len(tris)
        assert len(line_tags) == sum(len(e) for e in boundary.values())
        assert [list(coords[int(v)]) for v in quad_nodes.reshape(-1, 4)[0]] == \
            [list(xy[i]) for i in quads[0]]
        assert [list(coords[int(v)]) for v in tri_nodes.reshape(-1, 3)[0]] == \
            [list(xy[i]) for i in tris[0]]
        # element tags are unique across the boundary and the cells
        every = [int(t) for t in quad_tags] + [int(t) for t in tri_tags] + \
                [int(t) for t in poly_tags] + [int(t) for t in line_tags]
        assert len(set(every)) == len(every)

        names = {gmsh.model.getPhysicalName(d, t)
                 for d, t in gmsh.model.getPhysicalGroups(-1)}
        assert names == {"bottom", "outlet", "top", "inlet", "fluid"}


def test_read_msh42_reports_cells_zones_and_boundary_counts(tmp_path):
    xy, quads, tris, polys, boundary = _mixed_mesh()
    path = export_msh.write_msh42(tmp_path / "mix.msh", xy, quads=quads, tris=tris,
                                  polys=polys, boundary=boundary)
    info = export_msh.read_msh42(path)
    assert info["nodes"] == len(xy)
    assert info["quads"] == 1 and info["triangles"] == 1 and info["polygons"] == 1
    assert info["lines"] == 8
    assert info["zones"] == {"bottom": 2, "outlet": 3, "top": 2, "inlet": 1, "fluid": 3}
    assert info["boundary"] == {"bottom": 2, "outlet": 3, "top": 2, "inlet": 1}
    assert info["zone_dims"]["fluid"] == {2}
    assert info["zone_dims"]["outlet"] == {1}
    assert set(info["zone_names"]) == {"bottom", "outlet", "top", "inlet", "fluid"}

    assert export_msh.msh_format_version(path) == "4.2"
    assert export_msh.read_msh(path) == info
    verified = export_msh.verify(path)
    assert verified["ok"] is True and verified["missing"] == []
    assert verified["polygons"] == 1
    bad = export_msh.verify(path, expect=("inlet", "outlet", "nozzle", "fluid"))
    assert bad["ok"] is False and "nozzle" in bad["missing"]


def test_hexagon_only_polygon_mesh_round_trips(tmp_path):
    xy, polys, boundary = _hexagons()
    path = export_msh.write_msh42(tmp_path / "hex.msh", xy, polys=polys, boundary=boundary)
    info = export_msh.read_msh42(path)
    assert info["nodes"] == len(xy)
    assert info["quads"] == 0 and info["triangles"] == 0 and info["polygons"] == 2
    assert info["lines"] == 10
    assert info["zones"]["fluid"] == 2
    assert export_msh.verify(path)["ok"] is True

    with _gmsh_open(path) as gmsh:
        surface, = [tag for dim, tag in gmsh.model.getEntities(2)]
        node_tags, xyz, _ = gmsh.model.mesh.getNodes()
        coords = {int(tag): np.round(xyz[3 * k: 3 * k + 2], 12)
                  for k, tag in enumerate(node_tags)}
        _, poly_nodes, poly_counts = gmsh.model.mesh.getPolygons(surface)
        assert list(poly_counts) == [6, 6]
        returned = _split_polygons(poly_nodes, poly_counts)
        expected = [[tuple(coords[i + 1]) for i in poly] for poly in polys]
        assert [[tuple(coords[t]) for t in poly] for poly in returned] == expected


def test_write_msh42_handles_initialized_and_uninitialized_gmsh(tmp_path):
    import gmsh

    xy, quads, tris, polys, boundary = _mixed_mesh()
    if gmsh.isInitialized():
        gmsh.finalize()
    first = export_msh.write_msh42(tmp_path / "own.msh", xy, quads=quads, tris=tris,
                                   polys=polys, boundary=boundary)
    assert not gmsh.isInitialized()          # initialized and finalized internally
    assert export_msh.read_msh42(first)["polygons"] == 1

    # Already initialized: fresh model left open, caller's model and options intact.
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("caller")
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        before = set(gmsh.model.list())
        paths = []
        for k in range(2):
            out = tmp_path / f"shared_{k}.msh"
            export_msh.write_msh42(out, xy, quads=quads, tris=tris, polys=polys,
                                   boundary=boundary)
            paths.append(out)
        after = set(gmsh.model.list())
        assert "caller" in after
        assert len(after - before) == 2       # one fresh model per call
        assert gmsh.model.getCurrent() in (after - before)
        assert gmsh.option.getNumber("Mesh.MshFileVersion") == pytest.approx(2.2)
        assert gmsh.isInitialized()
    finally:
        gmsh.finalize()
    for out in paths:
        assert export_msh.read_msh42(out)["polygons"] == 1
        assert export_msh.verify(out)["ok"] is True


def test_write_msh42_rejects_invalid_cells(tmp_path):
    xy, quads, tris, polys, boundary = _mixed_mesh()
    with pytest.raises(ValueError):
        export_msh.write_msh42(tmp_path / "bad.msh", xy, polys=[(0, 1)],
                               boundary=boundary)
    with pytest.raises(ValueError):
        export_msh.write_msh42(tmp_path / "bad.msh", xy, polys=[(0, 1, 1, 2)],
                               boundary=boundary)
    with pytest.raises(ValueError):
        export_msh.write_msh42(tmp_path / "bad.msh", xy, quads=[[0, 1, 2, 99]],
                               boundary=boundary)
    with pytest.raises(ValueError):
        export_msh.write_msh42(tmp_path / "bad.msh", xy, polys=polys,
                               boundary={"inlet": [(0, 42)]})


def test_legacy_2_2_path_still_reads_and_verifies(tmp_path):
    xy, quads, boundary = _square_mesh()
    path = export_msh.write_msh22(tmp_path / "sq.msh", xy, quads, boundary=boundary)
    assert export_msh.msh_format_version(path) == "2.2"
    info = export_msh.read_msh22(path)
    assert info["polygons"] == 0 and info["quads"] == 1 and info["lines"] == 4
    assert export_msh.read_msh(path) == info
    assert export_msh.verify(path)["ok"] is True


def test_fluent_export_writes_polygon_cells_as_type_7(tmp_path):
    xy, quads, tris, polys, boundary = _mixed_mesh()
    path = export_fluent.write(tmp_path / "mix_fluent.msh", xy, quads, boundary,
                               tris=tris, polys=polys)
    text = path.read_text(encoding="ascii")
    assert "(12 (0 1 3 0))" in text            # three cells in the header
    marker = "(12 (2 1 3 1 0)("
    assert marker in text
    block = text[text.index(marker):]
    block = block[:block.index("))") + 2]
    assert block.splitlines()[1:-1] == ["3", "1", "7"]    # quad, triangle, polygon

    # Faces live in the (13 ...) blocks: (a b c0 c1) with 1-based nodes/cells.
    faces = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4 and all(p.lstrip("-").isdigit() for p in parts):
            faces.append(tuple(int(p) for p in parts))
    # interior faces: the shared quad/pentagon and pentagon/triangle edges
    interior = [f for f in faces if f[3] != 0]
    assert len(interior) == 2
    assert all(3 in f[2:] for f in interior)             # polygon is cell 3
    exterior = [f for f in faces if f[3] == 0]
    assert len(exterior) == 8                             # 2 + 3 + 2 + 1 boundary edges
    polygon = polys[0]
    expected_edges = {tuple(sorted((polygon[k] + 1, polygon[(k + 1) % len(polygon)] + 1)))
                      for k in range(len(polygon))}
    face_edges = {tuple(sorted((f[0], f[1]))) for f in faces}
    assert expected_edges <= face_edges


def test_fluent_export_polygon_checks_orientation_and_manifold(tmp_path):
    xy, quads, tris, polys, boundary = _mixed_mesh()
    with pytest.raises(ValueError, match="not counter-clockwise"):
        export_fluent.write(tmp_path / "cw.msh", xy, quads, boundary, tris=tris,
                            polys=[tuple(reversed(polys[0]))])
    # A third cell glued onto an edge that already has two owners is non-manifold.
    xy2 = np.vstack([xy, [[1.0, -0.5], [0.0, -0.5], [1.0, -1.0], [0.0, -1.0]]])
    with pytest.raises(ValueError, match="non-manifold"):
        export_fluent.write(tmp_path / "nm.msh", xy2, quads, boundary, tris=tris,
                            polys=[(1, 2, 3, 4, 5), (1, 0, 9, 8), (1, 0, 11, 10)])
    with pytest.raises(ValueError, match="outside"):
        export_fluent.write(tmp_path / "oob.msh", xy, quads, boundary, tris=tris,
                            polys=[(1, 2, 3, 4, 99)])
    with pytest.raises(ValueError, match="vertices, expected 3..8"):
        export_fluent.write(tmp_path / "short.msh", xy, quads, boundary, tris=tris,
                            polys=[(1, 2)])


def test_fluent_cli_round_trips_a_4_2_polygon_msh(tmp_path, capsys):
    xy, quads, tris, polys, boundary = _mixed_mesh()
    src = export_msh.write_msh42(tmp_path / "src.msh", xy, quads=quads, tris=tris,
                                 polys=polys, boundary=boundary)
    out = tmp_path / "out.msh"
    assert fluent_cli.main(["--msh", str(src), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "1 polygons" in printed and "1 quads + 1 triangles" in printed
    text = out.read_text(encoding="ascii")
    marker = "(12 (2 1 3 1 0)("
    assert marker in text
    block = text[text.index(marker):]
    block = block[:block.index("))") + 2]
    assert block.splitlines()[1:-1] == ["3", "1", "7"]

    read_xy, read_quads, read_tris, read_boundary, read_polys = fluent_cli.read_msh(src)
    assert len(read_quads) == 1 and len(read_tris) == 1 and len(read_polys) == 1
    assert {zone: len(edges) for zone, edges in read_boundary.items()} == \
        {zone: len(edges) for zone, edges in boundary.items()}
    expected_edges = sorted(tuple(sorted((tuple(xy[a]), tuple(xy[b]))))
                            for edges in boundary.values() for a, b in edges)
    read_edges = sorted(tuple(sorted((tuple(read_xy[a]), tuple(read_xy[b]))))
                        for edges in read_boundary.values() for a, b in edges)
    assert read_edges == expected_edges
    # the polygon comes back as node indices whose coordinates are the pentagon
    based = {tuple(read_xy[i]) for i in read_polys[0]}
    assert based == {tuple(xy[i]) for i in polys[0]}


def test_fluent_cli_still_reads_a_2_2_mesh(tmp_path):
    xy, quads, boundary = _square_mesh()
    src = export_msh.write_msh22(tmp_path / "sq.msh", xy, quads, boundary=boundary)
    read_xy, read_quads, read_tris, read_boundary, read_polys = fluent_cli.read_msh(src)
    assert read_polys == []
    assert len(read_quads) == 1 and len(read_tris) == 0
    assert {tuple(p) for p in read_xy} == {tuple(p) for p in xy}
    assert sum(len(v) for v in read_boundary.values()) == 4
    out = tmp_path / "sq_fluent.msh"
    assert fluent_cli.main(["--msh", str(src), "--out", str(out)]) == 0
    assert "(12 (2 1 1 1 0)(" in out.read_text(encoding="ascii")
