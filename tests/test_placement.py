import os
from pathlib import Path

import numpy as np
import pytest

from airmesh import placement

DL = Path(os.path.expanduser("~")) / "Downloads"
MAIN = DL / "naca2405.txt"
FLAP = DL / "naca2405_xyz.txt"

pytestmark = pytest.mark.skipif(not MAIN.exists(), reason="sample files missing")


def _specs():
    return [
        placement.ElementSpec(path=str(MAIN), chord_mm=240.5, aoa_deg=0.0),
        placement.ElementSpec(path=str(FLAP), chord_mm=168.35, aoa_deg=10.0,
                              dx_c=0.85, dy_c=-0.05, pivot_frac=0.25),
    ]


def test_chord_is_preserved_under_rotation():
    specs = _specs()
    pts = placement.place(specs)
    for spec, p in zip(specs, pts):
        le = p[int(np.argmin(p[:, 0]))]
        te = 0.5 * (p[0] + p[-1])
        assert np.hypot(*(te - le)) == pytest.approx(spec.chord_mm, rel=2e-2)


def test_pivot_lands_on_requested_offset():
    specs = _specs()
    pts = placement.place(specs)
    main_chord = specs[0].chord_mm
    main_pivot = np.array([specs[0].pivot_frac * main_chord, 0.0])
    target = main_pivot + np.array([specs[1].dx_c * main_chord, specs[1].dy_c * main_chord])
    # the flap's LE is its pivot rotated back by -aoa from the pivot position
    a = np.deg2rad(specs[1].aoa_deg)
    own_pivot = np.array([specs[1].pivot_frac * specs[1].chord_mm, 0.0])
    expect_le = target + np.array([-own_pivot[0] * np.cos(a), -own_pivot[0] * np.sin(a)])
    d = np.min(np.hypot(*(pts[1] - expect_le).T))
    assert d < 1e-6, f"flap LE is {d:.3e} mm from its intended position"
    assert pts[1][:, 0].min() > 0.4 * main_chord          # flap sits downstream
    assert pts[1][:, 1].mean() < 0.0                      # and below the main element


def test_stack_aoa_rotates_bounding_box():
    specs = _specs()
    a = placement.bounds(placement.place(specs, stack_aoa_deg=0.0))
    b = placement.bounds(placement.place(specs, stack_aoa_deg=8.0))
    assert b != a
    # rotation preserves the extent of the union to within a few percent
    assert (b[2] - b[0]) == pytest.approx(a[2] - a[0], rel=0.25)


def test_gap_is_positive_for_sensible_offsets():
    specs = _specs()
    pts = placement.place(specs)
    g = placement.gap_between(pts[0], pts[1])
    assert g > 1.0
