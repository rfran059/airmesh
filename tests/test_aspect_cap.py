"""The core aspect cap: a pinched column is widened, and the pinned nodes do not move."""

import numpy as np
import pytest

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
    moved, info = cgrid_aspect.cap_aspect(xy, quads, ~edge, cap=8.0, sj_floor=0.1, iters=400, rounds=4)
    assert np.array_equal(moved[edge], xy[edge]), "pinned nodes must not move"
    assert quality.quad_sj(moved, quads).min() > 0
    assert quality.quad_aspect(moved, quads).max() < before * 0.5
    assert info["max_after"] < info["max_before"]


def test_apply_to_grid_leaves_a_conforming_mesh_untouched_when_it_already_passes():
    xy, quads, _ = _sliver_grid(pinch=0.5)
    out, info = cgrid_aspect.apply_to_grid(xy, quads, len(quads), (0., 0., 4., 4.), 8.0)
    assert out.shape == xy.shape
    assert quality.quad_aspect(out, quads).max() <= 8.0 + 1e-6


class _FakeMesh:
    """The two gmsh calls ``quality.from_gmsh`` makes, nothing more."""

    def __init__(self, etypes, enodes, node_tags):
        self._etypes = etypes
        self._enodes = enodes
        self._tags = node_tags

    def getElements(self, dim=2):
        return self._etypes, None, self._enodes

    def getNodes(self):
        xyz = [float(t) for t in self._tags] * 3
        return self._tags, xyz, None


class _FakeModel:
    def __init__(self, mesh):
        self.mesh = mesh


class _FakeGmsh:
    def __init__(self, mesh):
        self.model = _FakeModel(mesh)


def test_from_gmsh_refuses_a_block_with_unknown_node_tags():
    """Fail closed: a tag that getNodes() never returned must raise, not skip.

    The old code swallowed the KeyError and scored only the blocks it could
    index, which reports a clean quality for a mesh it never fully saw.
    """
    import pytest

    # a quad block referencing node 99 that getNodes() does not list
    quads = np.array([[0, 1, 2, 99]], dtype=np.int64)
    fake = _FakeGmsh(_FakeMesh([3], [quads.ravel()], [0, 1, 2, 3]))
    with pytest.raises(ValueError, match="absent from getNodes"):
        quality.from_gmsh(fake, 2)


def test_from_gmsh_scores_a_complete_block():
    xy = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    quads = np.array([[0, 1, 2, 3]], dtype=np.int64)
    xyz = np.column_stack([xy, np.zeros(len(xy))]).ravel()   # gmsh returns flat xyz
    # getNodes returns (tags, flat xyz, None)
    class Mesh(_FakeMesh):
        def getNodes(self):
            return (np.arange(4), xyz, None)
    m = quality.from_gmsh(_FakeGmsh(Mesh([3], [quads.ravel()], np.arange(4))), 2)
    assert m["quads"] == 1 and m["min_sj"] == pytest.approx(1.0)
