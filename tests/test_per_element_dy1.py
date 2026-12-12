"""Each element's first inflation layer is its own.

Two reasons the shared number is not enough: the boundary layer is a wall-normal
distance and each element runs at its own chord Reynolds number, so a flap wants a
different height for the same y+; and an operator sizing to a known y+ wants to type
the height per element and read the y+ back per element.

The geometry-layer topologies build every element's stack in python, so this measures
the depth each element's block was actually built at.
"""

from pathlib import Path

import numpy as np
import pytest

from airmesh import cgrid, mesher, placement

FIXTURE = (Path.home() / "Documents/Highlander Racing/26E-Aerodynamics"
           / "Wing Coords/xflr5/BE122 125.dat")

CHORD = 100.0
LAYERS = 6
GROWTH = 1.15
HEIGHTS = (0.010, 0.004)


@pytest.mark.skipif(not FIXTURE.is_file(), reason="BE122 fixture not available")
def _elements():
    """The section twice, the second one 8 chords of its own downstream."""
    specs = [placement.ElementSpec(str(FIXTURE), chord_mm=CHORD, aoa_deg=0.0,
                                   n_per_surface=40, dx_c=0.0 if i == 0 else 8.0)
             for i in range(2)]
    return placement.place(specs)


def _first_layer(points, n_wall):
    """Height between wall row 0 and row 1 of the built strip.

    ``_structured`` lays the strip out as (rows, wall points) flattened, dropping the
    duplicated trailing-edge node of row 0, so row 1 starts one node early.
    """
    row0 = points[1:n_wall - 3]                  # skip the cusp nodes on both sides
    row1 = points[n_wall:n_wall + (n_wall - 4)]
    return float(np.median(np.linalg.norm(row1 - row0, axis=1)))


@pytest.mark.skipif(not FIXTURE.is_file(), reason="BE122 fixture not available")
def test_each_cgrid_element_is_stacked_at_its_own_first_layer():
    """The C-grid path builds one element's strip and fan per call, so each strip is
    measured at the height it was actually built with."""
    import dataclasses

    elements = _elements()
    params = mesher.MeshParams(topology="cgrid_quad", dy1_mm=HEIGHTS[0], layers=LAYERS,
                              growth=GROWTH, max_size_mm=30.0,
                              element_dy1_mm=HEIGHTS)
    params.validate()
    for index, contour in enumerate(elements):
        pe = dataclasses.replace(params, dy1_mm=params.dy1_for(index))
        wall, outward, downstream, _chord = cgrid._wall_frame(contour)
        points = cgrid._structured(wall, outward, downstream, pe)[0]
        got = _first_layer(points, len(wall))
        assert got == pytest.approx(HEIGHTS[index], rel=0.02), (index, got, HEIGHTS[index])


@pytest.mark.skipif(not FIXTURE.is_file(), reason="BE122 fixture not available")
def test_mesh_params_report_the_height_of_each_element():
    params = mesher.MeshParams(topology="cgrid_quad", dy1_mm=HEIGHTS[0], layers=LAYERS,
                              growth=GROWTH, max_size_mm=30.0,
                              element_dy1_mm=HEIGHTS)
    params.validate()
    assert params.dy1_for(0) == pytest.approx(HEIGHTS[0])
    assert params.dy1_for(1) == pytest.approx(HEIGHTS[1])
    # a single-element case keeps the case height
    solo = mesher.MeshParams(topology="cgrid_quad", dy1_mm=0.012, layers=LAYERS,
                            growth=GROWTH, max_size_mm=30.0)
    assert solo.dy1_for(0) == pytest.approx(0.012) and solo.dy1_for(3) == pytest.approx(0.012)


@pytest.mark.skipif(not FIXTURE.is_file(), reason="BE122 fixture not available")
def test_sizing_solves_one_first_layer_per_element():
    """In first-layer mode each element's y+ follows from its own height and chord."""
    from airmesh import sizing

    flow = sizing.Flow(U=30.0, rho=1.225, T_c=15.0)
    out = sizing.solve_elements(flow, [100.0, 70.0], mode="height",
                               dy1_mm=[0.010, 0.004], layers=LAYERS, growth=GROWTH)
    assert [o.dy1_mm for o in out] == pytest.approx([0.010, 0.004])
    assert out[1].y_plus < out[0].y_plus          # the thinner layer, the lower y+
    with pytest.raises(ValueError):
        sizing.solve_elements(flow, [100.0, 70.0], mode="height",
                              dy1_mm=[0.010], layers=LAYERS, growth=GROWTH)


@pytest.mark.skipif(not FIXTURE.is_file(), reason="BE122 fixture not available")
def test_the_upload_reports_the_files_own_wall_density(tmp_path):
    """Surface pts is imported from the file: 33 points, leading edge at index 16,
    means 17 stations per surface, not an invented 90."""
    from fastapi.testclient import TestClient

    from airmesh import api

    client = TestClient(api.app)
    upload = [("files", (FIXTURE.name, FIXTURE.read_bytes(), "text/plain"))]
    out = client.post("/api/upload", files=upload).json()["files"][0]
    assert out["n_per_surface"] == 17
    assert out["n_per_surface"] == out["points"] // 2 + 1
