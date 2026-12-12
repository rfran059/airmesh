"""The Fluent writer accepts the hybrid core's triangles instead of refusing the mesh.

A recombined hybrid mesh is quad-dominant, not all-quad. The writer used to walk only
quads, so every triangle's free edge looked like an undeclared boundary and the button
failed with "edge missing from the boundary zones" on a mesh that was perfectly closed.
"""

from pathlib import Path

import numpy as np
import pytest

from airmesh import export_fluent


def _square_with_triangle():
    """One quad plus two triangles: the triangles share the quad's right edge."""
    xy = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [2., 0.], [2., 1.]])
    quads = np.array([[0, 1, 2, 3]])
    tris = np.array([[1, 4, 5], [1, 5, 2]])
    boundary = {
        'inlet': [(0, 3)],
        'top': [(3, 2), (5, 2)],
        'outlet': [(4, 5)],
        'bottom': [(0, 1), (1, 4)],
    }
    return xy, quads, tris, boundary


def test_cells_are_written_as_one_mixed_fluid_section(tmp_path):
    xy, quads, tris, boundary = _square_with_triangle()
    path = export_fluent.write(tmp_path / "mixed.msh", xy, quads, boundary, tris)
    text = path.read_text(encoding="ascii")
    # one mixed fluid zone (element type 0), then a per-cell type list:
    # cell 1 = quad (3), cells 2-3 = triangles (1)
    assert "(12 (2 1 3 1 0)(" in text
    assert "(12 (0 1 3 0))" in text          # three cells declared in the header
    block = text[text.index("(12 (2 1 3 1 0)("):]
    block = block[:block.index("))") + 2]
    types = block.splitlines()[1:-1]
    assert types == ["3", "1", "1"]


def test_a_closed_hybrid_mesh_exports_without_missing_edges(tmp_path):
    xy, quads, tris, boundary = _square_with_triangle()
    path = export_fluent.write(tmp_path / "closed.msh", xy, quads, boundary, tris)
    text = path.read_text(encoding="ascii")
    assert "airfoil" not in text.lower() or "wall" in text.lower()
    # the interior faces between the quad and both triangles are real interior faces
    assert text.count("interior") >= 2


def test_an_undeclared_edge_names_where_it_is(tmp_path):
    xy, quads, tris, boundary = _square_with_triangle()
    boundary = {k: v for k, v in boundary.items() if k != 'outlet'}   # drop one zone
    with pytest.raises(ValueError) as excinfo:
        export_fluent.write(tmp_path / "broken.msh", xy, quads, boundary, tris)
    message = str(excinfo.value)
    assert "missing from the boundary zones" in message
    assert "mm" in message and "[" in message      # the coordinates are reported
