"""Tests for the single-block transfinite filler and elliptic smoother."""

from __future__ import annotations

import numpy as np
import pytest

from airmesh.block_tfi import block_sizes, elliptic, fill_block, signed_areas


def _square_edges(ni: int, nj: int):
    x = np.linspace(0.0, 1.0, ni)
    y = np.linspace(0.0, 1.0, nj)
    south = np.column_stack((x, np.zeros(ni)))
    north = np.column_stack((x, np.ones(ni)))
    west = np.column_stack((np.zeros(nj), y))
    east = np.column_stack((np.ones(nj), y))
    return west, south, east, north, x, y


def _second_difference_energy(xy: np.ndarray) -> float:
    di = xy[:, 2:, :] - 2.0 * xy[:, 1:-1, :] + xy[:, :-2, :]
    dj = xy[2:, :, :] - 2.0 * xy[1:-1, :, :] + xy[:-2, :, :]
    return float(np.sum(di * di) + np.sum(dj * dj))


def test_unit_square_is_bilinear_to_roundoff_and_edges_are_exact():
    ni, nj = 11, 7
    west, south, east, north, x, y = _square_edges(ni, nj)
    xy = fill_block(west, south, east, north, ni, nj)

    expected = np.empty((nj, ni, 2))
    expected[..., 0] = x[None, :]
    expected[..., 1] = y[:, None]
    assert np.allclose(xy, expected, rtol=0.0, atol=1e-12)

    assert np.array_equal(xy[0, :, :], south)
    assert np.array_equal(xy[-1, :, :], north)
    assert np.array_equal(xy[:, 0, :], west)
    assert np.array_equal(xy[:, -1, :], east)
    assert np.all(signed_areas(xy) > 0.0)

    lengths, aspect = block_sizes(xy)
    assert np.allclose(lengths, [1.0 / (nj - 1), 1.0 / (ni - 1), 1.0 / (nj - 1), 1.0 / (ni - 1)])
    assert aspect == pytest.approx((1.0 / (nj - 1)) / (1.0 / (ni - 1)))


def test_annular_sector_reproduces_analytic_polar_grid():
    # j runs along the arc (angle), i runs radially from r=1 to r=2.
    ni, nj = 41, 41
    theta = np.linspace(0.0, 0.5 * np.pi, nj)
    radius = np.linspace(1.0, 2.0, ni)

    west = np.column_stack((np.cos(theta), np.sin(theta)))
    east = 2.0 * west
    south = np.column_stack((radius, np.zeros(ni)))
    north = np.column_stack((np.zeros(ni), radius))
    # Share the exact corner values, as a real multi-block topology would.
    south[-1] = east[0]
    north[0] = west[-1]
    north[-1] = east[-1]

    xy = fill_block(west, south, east, north, ni, nj)

    expected = np.empty((nj, ni, 2))
    expected[..., 0] = radius[None, :] * np.cos(theta)[:, None]
    expected[..., 1] = radius[None, :] * np.sin(theta)[:, None]
    assert np.allclose(xy, expected, rtol=0.0, atol=1e-6)
    assert np.allclose(xy, expected, rtol=0.0, atol=1e-12)

    assert np.array_equal(xy[0, :, :], south)
    assert np.array_equal(xy[-1, :, :], north)
    assert np.array_equal(xy[:, 0, :], west)
    assert np.array_equal(xy[:, -1, :], east)
    areas = signed_areas(xy)
    assert np.all(areas > 0.0)

    radii = np.linalg.norm(xy, axis=2)
    assert radii.min() == pytest.approx(1.0)
    assert radii.max() == pytest.approx(2.0)


def test_skewed_edge_resampling_keeps_endpoints_and_positive_cells():
    ni, nj = 6, 21
    y_fine = np.linspace(0.0, 1.0, nj)
    y_coarse = np.linspace(0.0, 1.0, 6)
    x = np.linspace(0.0, 1.0, ni)

    west = np.column_stack((0.05 * np.sin(np.pi * y_fine), y_fine))
    east = np.column_stack((1.0 + 0.10 * np.sin(np.pi * y_coarse), y_coarse))
    south = np.column_stack((x, 0.02 * np.sin(np.pi * x)))
    north = np.column_stack((x, 1.0 + 0.02 * np.sin(np.pi * x)))
    south[-1] = east[0]
    north[0] = west[-1]
    north[-1] = east[-1]

    xy = fill_block(west, south, east, north, ni, nj)

    assert xy.shape == (nj, ni, 2)
    assert np.array_equal(xy[:, 0, :], west)
    assert np.array_equal(xy[0, :, :], south)
    assert np.array_equal(xy[-1, :, :], north)

    # The 6-node east edge was resampled onto 21 nodes with exact endpoints.
    east_out = xy[:, -1, :]
    assert east_out.shape == (nj, 2)
    assert np.array_equal(east_out[0], east[0])
    assert np.array_equal(east_out[-1], east[-1])
    assert np.all(signed_areas(xy) > 0.0)


def test_corner_mismatch_raises_clear_error():
    ni, nj = 5, 5
    west, south, east, north, _, _ = _square_edges(ni, nj)
    bad_south = south.copy()
    bad_south[0] = np.array([1e-3, 0.0])
    with pytest.raises(ValueError, match=r"west\[0\].*south\[0\]"):
        fill_block(west, bad_south, east, north, ni, nj)


def test_rejects_too_few_nodes():
    west, south, east, north, _, _ = _square_edges(5, 5)
    with pytest.raises(ValueError, match="at least 3"):
        fill_block(west, south, east, north, 2, 5)


def test_elliptic_is_monotone_boundary_fixed_and_non_inverting():
    ni, nj = 25, 19
    west, south, east, north, _, _ = _square_edges(ni, nj)
    xy = fill_block(west, south, east, north, ni, nj)

    u = np.linspace(0.0, 1.0, ni)[None, :]
    v = np.linspace(0.0, 1.0, nj)[:, None]
    xy[1:-1, 1:-1, 0] += 0.06 * np.sin(2.0 * np.pi * v[1:-1]) * np.sin(3.0 * np.pi * u[:, 1:-1])
    xy[1:-1, 1:-1, 1] += 0.06 * np.sin(3.0 * np.pi * v[1:-1]) * np.sin(2.0 * np.pi * u[:, 1:-1])

    edges_before = (xy[0].copy(), xy[-1].copy(), xy[:, 0].copy(), xy[:, -1].copy())
    energy_before = _second_difference_energy(xy)

    history = [energy_before]
    for _ in range(200):
        xy = elliptic(xy, iters=1, omega=1.5)
        history.append(_second_difference_energy(xy))

    for previous, current in zip(history, history[1:]):
        assert current <= previous * (1.0 + 1e-12)
    assert history[-1] < 1e-3 * energy_before

    assert np.array_equal(xy[0], edges_before[0])
    assert np.array_equal(xy[-1], edges_before[1])
    assert np.array_equal(xy[:, 0], edges_before[2])
    assert np.array_equal(xy[:, -1], edges_before[3])
    assert np.all(signed_areas(xy) > 0.0)

    smoothed = elliptic(
        fill_block(west, south, east, north, ni, nj), iters=200, omega=1.5
    )
    assert np.all(signed_areas(smoothed) > 0.0)
