import numpy as np
import pytest

from airmesh import io_airfoil as io
from helpers import fixture

SAMPLE_2COL = fixture("naca2405.txt")
SAMPLE_3COL = fixture("naca2405_xyz.txt")
SAMPLE_TABLE = fixture("naca2405_xupperlower.txt")
SAMPLE_COARSE = fixture("naca2405_coarse.txt")
OPEN_BLUNT = fixture("open_blunt_te.txt")


def test_two_and_three_column_parse_to_same_chord():
    a = io.load(SAMPLE_2COL)
    b = io.load(SAMPLE_3COL)
    assert a.chord == pytest.approx(100.0, abs=0.5)
    assert b.chord == pytest.approx(100.0, abs=0.5)
    assert a.closed_te and b.closed_te
    assert a.te_gap < 1e-6 * a.chord
    assert len(a.coords) > 100


def test_x_upper_lower_table_builds_one_same_section():
    a = io.load(SAMPLE_2COL)
    b = io.load(SAMPLE_TABLE)
    assert b.chord == pytest.approx(a.chord, rel=1e-3)
    assert b.closed_te
    assert len(b.coords) > 100
    assert any("x, upper, lower" in note for note in b.notes)


def test_scaled_to_puts_le_at_origin():
    f = io.load(SAMPLE_2COL).scaled_to(240.5)
    assert f.chord == pytest.approx(240.5)
    assert f.le[0] == pytest.approx(0.0, abs=1e-9)
    te_x = 0.5 * (f.coords[0, 0] + f.coords[-1, 0])
    assert te_x == pytest.approx(240.5, abs=1e-6)


def test_resample_clusters_points_at_leading_edge():
    f = io.load(SAMPLE_COARSE)
    r = io.resample(f, n_per_surface=60)
    assert len(r.coords) == 2 * 60 - 1          # shared LE point
    up, _ = r.split()
    seg = np.hypot(*np.diff(up, axis=0).T)
    le_spacing = seg[-1]                        # last segment before the LE
    mid_spacing = float(np.median(seg[len(seg) // 2 - 2: len(seg) // 2 + 2]))
    assert le_spacing < 0.5 * mid_spacing


def test_max_thickness_matches_naca_2405():
    f = io.load(SAMPLE_2COL).scaled_to(240.5)
    t, xc = io.max_thickness(f)
    assert t / f.chord == pytest.approx(0.05, abs=0.01)
    assert 0.2 < xc < 0.6


def test_open_contour_is_closed_and_flagged():
    g = io.load(OPEN_BLUNT)
    assert g.coords[0] == pytest.approx(g.coords[-1])
    assert not g.closed_te and g.te_gap > 0.0
    assert any("open contour" in n for n in g.notes)


def test_rejects_garbage(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("x,y\nfoo,bar\n1,2\n")
    with pytest.raises(ValueError):
        io.load(p)
