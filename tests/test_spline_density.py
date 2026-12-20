"""Backend station contract: 0 switches the spline off, a positive value fits it.

The UI now exposes Smooth outline as a checkbox and Surface pts as the numeric
wall-resolution control; these tests pin the legacy numeric contract that the API
still accepts.
"""

from pathlib import Path

import pytest

from airmesh import placement

FOIL = (Path.home() / "Documents/Highlander Racing/26E-Aerodynamics"
        / "Wing Coords/xflr5/BE122 125.dat")


def stations(density: int, n_per_surface: int = 90) -> int:
    """Wall stations for one element at this spline density (0 = spline off)."""
    spec = placement.ElementSpec(path=str(FOIL), chord_mm=100.0,
                                 n_per_surface=n_per_surface,
                                 spline=density > 0, spline_density=density)
    return len(placement.prepare(spec).coords)


@pytest.mark.skipif(not FOIL.is_file(), reason="local Highlander Racing section not available")
def test_density_adds_wall_stations_and_so_adds_cells():
    """The reported bug: raising the density changed nothing because the contour was
    resampled back to a fixed n_per_surface afterwards.

    The spline path samples the curve at 4x the requested Surface pts per side, so the
    cap is reached directly and the station count scales with the control (for a single
    element the density number only switches the spline on). The former resolution that
    the density bought is now controlled by Surface pts for every contour, including
    sparse open/blunt files.
    """
    off = stations(0)
    one = stations(1)
    six = stations(6)
    assert one > off, (off, one)                 # density 1 = spline on
    assert six == one == 4 * 2 * 90 - 1, (one, six)   # capped: points, not density
    assert six > 2 * off, (off, six)


@pytest.mark.skipif(not FOIL.is_file(), reason="local Highlander Racing section not available")
def test_zero_density_is_the_imported_points():
    """Density 0 is the off switch: the contour is the file's own points resampled to
    n_per_surface, so it carries none of the spline's nose refinement."""
    assert stations(0, n_per_surface=90) == 2 * 90 - 1


@pytest.mark.skipif(not FOIL.is_file(), reason="local Highlander Racing section not available")
def test_density_is_capped_at_four_times_the_requested_surface_points():
    capped = stations(20, n_per_surface=30)
    # two surfaces, each capped at 4 x 30, minus the shared trailing-edge point
    assert capped <= 2 * 4 * 30 + 1, capped


@pytest.mark.skipif(not FOIL.is_file(), reason="local Highlander Racing section not available")
def test_explicit_surface_points_still_win_when_larger():
    assert stations(4, n_per_surface=200) >= 200
