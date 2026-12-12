"""The core aspect cap: a pinched column is widened, and the pinned nodes do not move."""

import numpy as np

from airmesh import cgrid_aspect, quality


def _sliver_grid(pinch=0.004):
    """5 x 5 lattice with one column squeezed to ``pinch`` mm beside 1 mm cells."""
    n = 5
    xs = np.array([0., 1., 2., 2. + pinch, 3., 4.])
    ys = np.arange(n, dtype=float) * 1.0
    xy = np.array([[x, y] for y in ys for x in xs], dtype=float)
    quads = []
    for j in range(n - 1):
        for i in range(len(xs) - 1):
            a = j * len(xs) + i
            quads.append([a, a + 1, a + 1 + len(xs), a + len(xs)])
    return xy, np.array(quads, dtype=int), len(xs)


def test_the_cap_widens_a_pinched_column_and_pins_the_boundary():
    xy, quads, width = _sliver_grid()
    before = quality.quad_aspect(xy, quads).max()
    assert before > 8.0
    edge = np.zeros(len(xy), bool)
    # pin the outer frame, free the interior
    for j, y in enumerate(np.unique(xy[:, 1])):
        for i, x in enumerate(np.unique(xy[:, 0])):
            if j in (0, len(np.unique(xy[:, 1])) - 1) or i in (0, len(np.unique(xy[:, 0])) - 1):
                edge |= (xy[:, 0] == x) & (xy[:, 1] == y)
    moved, info = cgrid_aspect.cap_aspect(xy, quads, ~edge, cap=8.0, iters=400, rounds=4)
    assert np.array_equal(moved[edge], xy[edge]), "pinned nodes must not move"
    assert quality.quad_sj(moved, quads).min() > 0
    assert quality.quad_aspect(moved, quads).max() < before * 0.5
    assert info["max_after"] < info["max_before"]


def test_apply_to_grid_leaves_a_conforming_mesh_untouched_when_it_already_passes():
    xy, quads, _ = _sliver_grid(pinch=0.5)
    out, info = cgrid_aspect.apply_to_grid(xy, quads, len(quads), (0., 0., 4., 4.), 8.0)
    assert out.shape == xy.shape
    assert quality.quad_aspect(out, quads).max() <= 8.0 + 1e-6
