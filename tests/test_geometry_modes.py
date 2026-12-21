import os
from pathlib import Path

import numpy as np
import pytest

from airmesh import io_airfoil as io, placement, mesher

DL = Path(os.path.expanduser("~")) / "Downloads"
MAIN = DL / "naca2405.txt"

pytestmark = pytest.mark.skipif(not MAIN.exists(), reason="sample file missing")


def test_normalized_gives_unit_chord_with_le_at_origin():
    f = io.load(MAIN)
    n = f.normalized()
    assert n.chord == pytest.approx(1.0)
    assert n.le == pytest.approx([0.0, 0.0], abs=1e-12)
    te = 0.5 * (n.coords[0] + n.coords[-1])
    assert te == pytest.approx([1.0, 0.0], abs=1e-12)
    assert n.coords[:, 0].min() == pytest.approx(0.0, abs=1e-12)
    assert n.coords[:, 0].max() == pytest.approx(1.0, abs=1e-12)


def test_any_input_scale_normalizes_identically():
    a = io.load(MAIN).normalized()
    b = io.load(MAIN).scaled_to(200.0).normalized()     # 100 -> 200 units first
    assert np.allclose(a.coords, b.coords, atol=1e-9)


def test_blunt_te_opens_the_trailing_edge():
    chord, gap_c = 240.5, 0.001
    spec = placement.ElementSpec(path=str(MAIN), chord_mm=chord, te_gap_c=gap_c)
    foil = placement.prepare(spec)
    assert not foil.closed_te
    d = float(np.hypot(*(foil.coords[0] - foil.coords[-1])))
    assert d == pytest.approx(gap_c * chord, rel=1e-6)


def test_curve_mode_validation_and_removed_wall_controls():
    mesher.MeshParams(curve_mode="points").validate()
    with pytest.raises(ValueError, match="curve_mode"):
        mesher.MeshParams(curve_mode="nurbs").validate()
    # every topology builds C-grid geometry layers from imported points only
    with pytest.raises(ValueError, match="imported points"):
        mesher.MeshParams(curve_mode="spline").validate()
    with pytest.raises(ValueError, match="removed in 5.0"):
        mesher.MeshParams(topology="cgrid_blocks").validate()
    assert not hasattr(mesher.MeshParams(), "wall_cells")
    assert not hasattr(mesher.MeshParams(), "layered_core")
    assert not hasattr(mesher.MeshParams(), "curvature_points")


@pytest.mark.slow
def test_single_element_mesh_end_to_end(tmp_path):
    """Real gmsh run: zones present, no inverted cells, MSH round-trips."""
    from airmesh import sizing

    pts = placement.place([placement.ElementSpec(path=str(MAIN), chord_mm=240.5,
                                                 aoa_deg=4.0, n_per_surface=90)])
    s = sizing.solve(sizing.Flow(U=30.0, chord_mm=240.5), y_plus=1.0, layers=16, growth=1.2)
    p = mesher.MeshParams(dy1_mm=s.dy1_mm, layers=16, growth=1.2,
                          max_size_mm=30.0, curve_mode="points")
    out = tmp_path / "wing.msh"
    r = mesher.build_and_write(pts, p, str(out))
    assert out.exists() and out.stat().st_size > 1000
    assert r.metrics["inverted"] == 0
    assert r.metrics["min_sj"] > 0.1          # recombined core floor (quality.SJ_FLOOR)

    # the product guarantee: the first cell row really is dy1 thick
    import numpy as np
    from airmesh import preview

    conns, kinds, xyz, walls, _wall_edges = preview._read(str(out))
    wall = np.vstack(walls)
    probe = wall[np.argsort(np.abs(wall[:, 0] - 0.3 * 240.5))][:5]
    first = []
    for q in probe:
        d = np.hypot(xyz[:, 0] - q[0], xyz[:, 1] - q[1])
        d[d < 1e-9] = np.inf
        first.append(d.min())
    measured = float(np.median(first))
    assert measured == pytest.approx(s.dy1_mm, rel=0.25), (
        f"first layer measured {measured:.5f} mm, expected {s.dy1_mm:.5f} mm")
    assert r.passed

    info = mesher.inspect(str(out))
    for zone in ("inlet", "outlet", "top", "bottom", "airfoil_1_wall"):
        assert zone in info["zones"], f"missing zone {zone}"
    assert info["quads"] > 1000
