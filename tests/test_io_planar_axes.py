import numpy as np
import pytest

from airmesh import io_airfoil as io


def _section():
    xs = np.linspace(0.0, 1.0, 41)
    yt = 0.06 * np.sin(np.pi * xs)
    upper = np.column_stack([xs * 100.0, yt * 100.0])
    lower = np.column_stack([xs[::-1] * 100.0, -yt[::-1] * 100.0])
    return np.vstack([upper, lower[1:-1], upper[0]])


def test_xz_three_column_section_uses_chord_axis(tmp_path):
    pts2 = _section()
    lines = [f"{y:.6f}, 0, {x:.6f}\t" for x, y in pts2]
    p = tmp_path / "section_xz.txt"
    p.write_text("\n".join(lines), encoding="utf-8")
    pts, count = io.read_points(p)
    assert pts.shape[1] == 2
    assert np.ptp(pts[:, 0]) > 90.0
    assert np.ptp(pts[:, 1]) > 5.0
    foil = io.load(p)
    assert foil.chord == pytest.approx(100.0, abs=0.5)
    assert np.ptp(foil.coords[:, 1]) > 5.0


def test_xy_three_column_section_keeps_first_two_axes(tmp_path):
    pts2 = _section()
    lines = [f"{x:.6f}, {y:.6f}, 0.0" for x, y in pts2]
    p = tmp_path / "section_xy.txt"
    p.write_text("\n".join(lines), encoding="utf-8")
    foil = io.load(p)
    assert foil.chord == pytest.approx(100.0, abs=0.5)
    assert np.ptp(foil.coords[:, 1]) > 5.0


def test_three_column_degenerate_axes_rejected(tmp_path):
    p = tmp_path / "degenerate.txt"
    p.write_text("\n".join("1, 1, 1" for _ in range(12)), encoding="utf-8")
    with pytest.raises(ValueError, match="degenerate"):
        io.load(p)


def test_three_column_nonfinite_rejected(tmp_path):
    p = tmp_path / "nonfinite.txt"
    p.write_text("\n".join(["0, 0, 0"] * 8 + ["1e309, 0, 1"]), encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        io.load(p)


def test_three_column_range_overflow_rejected(tmp_path):
    p = tmp_path / "range_overflow.txt"
    p.write_text("\n".join(["0, 0, 0"] * 8 + ["1e308, 0, 1", "-1e308, 0, 1"]),
                 encoding="utf-8")
    with pytest.raises(ValueError, match="range overflows"):
        io.load(p)


def test_repeated_leading_signs_parse_by_parity():
    assert io._numbers("--1.1211, 0, 0.22810") == [1.1211, 0.0, 0.2281]
    assert io._numbers("+-1.5, 0, 1") == [-1.5, 0.0, 1.0]
    assert io._numbers("---2.5; 0; 1") == [-2.5, 0.0, 1.0]
    assert io._numbers("1.1211, 0, 0.22810") == [1.1211, 0.0, 0.2281]


def test_repeated_signs_do_not_drop_rows(tmp_path):
    pts2 = _section()
    lines = []
    for x, y in pts2:
        # Positive thickness written as --value, matching CAD export glitches.
        ytxt = f"--{y:.6f}" if y > 0 else f"{y:.6f}"
        lines.append(f"{ytxt}, 0, {x:.6f}")
    p = tmp_path / "section_repeated_signs.txt"
    p.write_text("\n".join(lines), encoding="utf-8")
    foil = io.load(p)
    assert foil.points_in == len(pts2)
    assert foil.chord == pytest.approx(100.0, abs=0.5)
    assert np.ptp(foil.coords[:, 1]) > 5.0
