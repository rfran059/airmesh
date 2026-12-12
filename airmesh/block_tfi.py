"""Transfinite filling and boundary-fixed smoothing of one structured quad block.

A block is stored as ``xy[j, i, :]`` with ``j`` running south to north and ``i``
running west to east, so ``j == 0`` is the south edge, ``j == -1`` the north edge,
``i == 0`` the west edge and ``i == -1`` the east edge.  The four boundary
polylines are the shared arrays of the neighbouring blocks.

Blending
--------
With ``u = i / (ni - 1)`` along ``i`` and ``v = j / (nj - 1)`` along ``j`` the
bilinear transfinite (Coons) interpolant is

    P(u, v) = (1 - u) W(v) + u E(v) + (1 - v) S(u) + v N(u)
              - [(1 - u)(1 - v) P00 + u (1 - v) P10
                 + (1 - u) v P01 + u v P11]

where ``W``/``E`` are the west/east polylines indexed by ``j`` (they run
south->north, so their running parameter is ``v``) and ``S``/``N`` are the
south/north polylines indexed by ``i`` (they run west->east, so their running
parameter is ``u``).  Each edge is therefore blended by the parameter that is
constant on it, which reproduces the four edges exactly.  The last line subtracts
the bilinear blend of the four corners so the edge terms are not counted twice.
An edge whose node count already matches the target is used as given, so it is
reproduced bit-for-bit.  A mismatched edge is resampled
by cumulative chord length with :func:`numpy.interp`; its two endpoints are kept
exactly and every other node is taken from the arc-length parameterisation.

Elliptic smoothing
------------------
:func:`elliptic` performs Jacobi updates of the discrete Laplace equation on the
interior nodes, with over-relaxation ``omega``.  With ``edge_fixed=True`` the
four boundary polylines are never written and stay bit-identical to the input.
Each tentative update is accepted only if it keeps every quadrilateral positively
oriented and does not increase the discrete Laplacian energy; otherwise the
relaxation factor is halved for that iteration and the step is retried (and the
iteration is skipped when even a tiny step is rejected).  This makes the
smoothing safe on warped multi-block layouts, where a full step can fold a cell.
"""

from __future__ import annotations

import numpy as np

__all__ = ["fill_block", "elliptic", "block_sizes"]

_LAPLACE_TOL = 1e-14
_MIN_STEP = 1e-6


def _edge_array(edge: np.ndarray, name: str) -> np.ndarray:
    """Validate one boundary polyline and return it as a float array."""
    arr = np.asarray(edge, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} edge must have shape (k, 2), got {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError(f"{name} edge needs at least two nodes, got {arr.shape[0]}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} edge contains non-finite coordinates")
    return arr


def _arc_length(edge: np.ndarray) -> np.ndarray:
    """Cumulative chord length along a polyline, starting at zero."""
    steps = np.linalg.norm(np.diff(edge, axis=0), axis=1)
    return np.concatenate((np.zeros(1), np.cumsum(steps)))


def _resample_edge(edge: np.ndarray, count: int, name: str) -> np.ndarray:
    """Resample a polyline to ``count`` nodes by arc length, keeping the ends."""
    if edge.shape[0] == count:
        return np.array(edge, dtype=float, copy=True)
    length = _arc_length(edge)
    total = float(length[-1])
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"{name} edge has zero arc length and cannot be resampled")
    target = np.linspace(0.0, total, count)
    out = np.empty((count, 2), dtype=float)
    out[:, 0] = np.interp(target, length, edge[:, 0])
    out[:, 1] = np.interp(target, length, edge[:, 1])
    out[0] = edge[0]
    out[-1] = edge[-1]
    return out


def _check_corners(
    west: np.ndarray,
    south: np.ndarray,
    east: np.ndarray,
    north: np.ndarray,
) -> None:
    """Require the four shared corners to agree exactly before resampling."""
    pairs = (
        ("west[0]", west[0], "south[0]", south[0]),
        ("south[-1]", south[-1], "east[0]", east[0]),
        ("west[-1]", west[-1], "north[0]", north[0]),
        ("north[-1]", north[-1], "east[-1]", east[-1]),
    )
    for name_a, point_a, name_b, point_b in pairs:
        if not np.array_equal(point_a, point_b):
            raise ValueError(
                f"block corners do not agree: {name_a} = {point_a.tolist()} but "
                f"{name_b} = {point_b.tolist()}; shared boundary arrays must "
                "carry identical corner coordinates"
            )


def fill_block(
    west: np.ndarray,
    south: np.ndarray,
    east: np.ndarray,
    north: np.ndarray,
    ni: int,
    nj: int,
    corners: bool = True,
) -> np.ndarray:
    """Fill one structured quad block from its four boundary polylines.

    Parameters
    ----------
    west, east:
        ``(k, 2)`` polylines running south->north; they become columns ``i=0``
        and ``i=-1`` of the result.
    south, north:
        ``(k, 2)`` polylines running west->east; they become rows ``j=0`` and
        ``j=-1``.
    ni, nj:
        Node counts along ``i`` and ``j``; both must be at least three.
    corners:
        When true the four shared corners are checked for exact agreement and a
        :class:`ValueError` is raised otherwise.  Set false to skip that check
        for callers that already validated a whole multi-block topology.

    Returns
    -------
    numpy.ndarray
        ``(nj, ni, 2)`` block coordinates.  Edges are reproduced exactly: when
        an input edge already has the target node count its values appear
        bit-identically in the output; otherwise the arc-length resampled edge
        (with exact endpoints) appears.
    """
    if int(ni) != ni or int(nj) != nj:
        raise ValueError(f"ni and nj must be integers, got ni={ni!r}, nj={nj!r}")
    ni = int(ni)
    nj = int(nj)
    if ni < 3 or nj < 3:
        raise ValueError(f"ni and nj must both be at least 3, got ni={ni}, nj={nj}")

    west = _edge_array(west, "west")
    south = _edge_array(south, "south")
    east = _edge_array(east, "east")
    north = _edge_array(north, "north")

    if corners:
        _check_corners(west, south, east, north)

    # West/east are j-indexed (south->north), south/north are i-indexed.
    west_j = _resample_edge(west, nj, "west")
    east_j = _resample_edge(east, nj, "east")
    south_i = _resample_edge(south, ni, "south")
    north_i = _resample_edge(north, ni, "north")

    u = np.linspace(0.0, 1.0, ni)[None, :, None]
    v = np.linspace(0.0, 1.0, nj)[:, None, None]

    p00 = west_j[0]
    p10 = east_j[0]
    p01 = west_j[-1]
    p11 = east_j[-1]

    # Each edge carries its own running parameter: west/east run with v (j),
    # south/north run with u (i).  Hence the west/east terms are weighted by the
    # u blend and the south/north terms by the v blend.
    xy = (
        (1.0 - u) * west_j[:, None, :]
        + u * east_j[:, None, :]
        + (1.0 - v) * south_i[None, :, :]
        + v * north_i[None, :, :]
        - (
            (1.0 - u) * (1.0 - v) * p00
            + u * (1.0 - v) * p10
            + (1.0 - u) * v * p01
            + u * v * p11
        )
    )

    # The formula is exact on the boundary up to floating-point cancellation;
    # write the shared polylines back so reproduction is bit-identical.
    xy[0, :, :] = south_i
    xy[-1, :, :] = north_i
    xy[:, 0, :] = west_j
    xy[:, -1, :] = east_j
    return np.ascontiguousarray(xy, dtype=float)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """2-D cross product of the last axis of two coordinate arrays."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def signed_areas(xy: np.ndarray) -> np.ndarray:
    """Signed areas of all ``(nj-1, ni-1)`` cells; positive means CCW."""
    grid = np.asarray(xy, dtype=float)
    if grid.ndim != 3 or grid.shape[2] != 2:
        raise ValueError(f"block must have shape (nj, ni, 2), got {grid.shape}")
    a = grid[:-1, :-1]
    b = grid[:-1, 1:]
    c = grid[1:, 1:]
    d = grid[1:, :-1]
    return 0.5 * (
        _cross(a, b) + _cross(b, c) + _cross(c, d) + _cross(d, a)
    )


def _convex_corners_positive(grid: np.ndarray) -> bool:
    """True when every cell corner has a positive local cross product.

    Positive signed area alone admits a reflex (bow-tie-free but folded) corner:
    a cell can enclose positive area while one corner turns the wrong way.  The
    test uses edge *differences* only, so it is translation invariant.
    """
    a = grid[:-1, :-1]
    b = grid[:-1, 1:]
    c = grid[1:, 1:]
    d = grid[1:, :-1]
    corners = (
        _cross(b - a, d - a),   # at a
        _cross(c - b, a - b),   # at b
        _cross(d - c, b - c),   # at c
        _cross(a - d, c - d),   # at d
    )
    return all(bool(np.all(v > 0.0)) for v in corners)


def _folded(grid: np.ndarray) -> bool:
    return not _convex_corners_positive(grid)


def _laplacian_energy(grid: np.ndarray) -> float:
    """Sum of squared second differences over the whole block."""
    di = grid[:, 2:, :] - 2.0 * grid[:, 1:-1, :] + grid[:, :-2, :]
    dj = grid[2:, :, :] - 2.0 * grid[1:-1, :, :] + grid[:-2, :, :]
    return float(np.sum(di * di) + np.sum(dj * dj))


def elliptic(
    xy: np.ndarray,
    iters: int = 200,
    omega: float = 1.5,
    edge_fixed: bool = True,
) -> np.ndarray:
    """Laplace/Thomas-Middlecoff smooth the interior of a structured block.

    Interior nodes are updated towards the four-neighbour average, i.e. the
    discrete Laplace equation, with over-relaxation ``omega``.  With
    ``edge_fixed=True`` the four boundary rows/columns are never written and stay
    bit-identical to the input.

    A tentative iteration is accepted only when every cell keeps a positive
    signed area and the discrete Laplacian energy does not increase.  Otherwise
    ``omega`` is halved for that iteration and the step retried; if even a tiny
    retry is rejected the iteration is skipped.  This protects warped blocks
    whose boundary data would otherwise fold a cell.

    Parameters
    ----------
    xy:
        ``(nj, ni, 2)`` block; at least 3x3 nodes.
    iters:
        Maximum number of relaxation sweeps.
    omega:
        Initial over-relaxation factor; must be positive.
    edge_fixed:
        Keep the boundary bit-identical.  ``False`` lets boundary nodes relax
        too, which is rarely wanted for shared multi-block edges.

    Returns
    -------
    numpy.ndarray
        Smoothed block, same shape as the input.
    """
    grid = np.array(xy, dtype=float, copy=True)
    if grid.ndim != 3 or grid.shape[2] != 2:
        raise ValueError(f"block must have shape (nj, ni, 2), got {grid.shape}")
    if grid.shape[0] < 3 or grid.shape[1] < 3:
        raise ValueError(f"block must be at least 3x3 nodes, got {grid.shape}")
    if not np.isfinite(grid).all():
        raise ValueError("block contains non-finite coordinates")
    if int(iters) != iters or iters < 0:
        raise ValueError(f"iters must be a non-negative integer, got {iters!r}")
    if not np.isfinite(omega) or omega <= 0.0:
        raise ValueError(f"omega must be positive and finite, got {omega!r}")
    if _folded(grid):
        raise ValueError("block is already inverted before smoothing")

    # Free-boundary (edge_fixed=False) uses a zero-gradient stencil at the block
    # edge; shared multi-block edges should stay on the default fixed path so
    # neighbouring blocks remain conformal.

    for _ in range(int(iters)):
        converged = False
        if edge_fixed:
            inner = grid[1:-1, 1:-1, :]
            average = 0.25 * (
                grid[:-2, 1:-1, :]
                + grid[2:, 1:-1, :]
                + grid[1:-1, :-2, :]
                + grid[1:-1, 2:, :]
            )
            delta = average - inner
            apply_slice = np.s_[1:-1, 1:-1, :]
        else:
            padded = np.pad(grid, ((1, 1), (1, 1), (0, 0)), mode="edge")
            average = 0.25 * (
                padded[:-2, 1:-1, :]
                + padded[2:, 1:-1, :]
                + padded[1:-1, :-2, :]
                + padded[1:-1, 2:, :]
            )
            delta = average - grid
            apply_slice = np.s_[:, :, :]
        if not np.any(delta):
            break
        energy = _laplacian_energy(grid)
        scale = 1.0
        accepted = False
        for _attempt in range(24):
            candidate = grid.copy()
            candidate[apply_slice] = grid[apply_slice] + scale * omega * delta
            if not _folded(candidate):
                new_energy = _laplacian_energy(candidate)
                if new_energy <= energy:
                    grid = candidate
                    accepted = True
                    if energy - new_energy <= _LAPLACE_TOL * max(energy, 1.0):
                        converged = True
                    break
            scale *= 0.5
            if scale < _MIN_STEP:
                break
        if converged or not accepted:
            break

    if _folded(grid):
        raise ValueError("elliptic smoothing produced an inverted cell")
    return np.ascontiguousarray(grid)


def block_sizes(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(mean_edge_lengths, aspect)`` diagnostics for one block.

    ``mean_edge_lengths`` has four entries ordered west, south, east, north and
    holds the mean length of the cell sides on each boundary polyline.  ``aspect``
    is the mean, over all cells, of the longest cell side divided by the shortest
    side (``inf`` for a degenerate cell), which is the usual quadrature measure
    of how stretched the interior is.
    """
    grid = np.asarray(xy, dtype=float)
    if grid.ndim != 3 or grid.shape[2] != 2:
        raise ValueError(f"block must have shape (nj, ni, 2), got {grid.shape}")
    if grid.shape[0] < 2 or grid.shape[1] < 2:
        raise ValueError(f"block must be at least 2x2 nodes, got {grid.shape}")
    if not np.isfinite(grid).all():
        raise ValueError("block contains non-finite coordinates")

    west = np.linalg.norm(np.diff(grid[:, 0, :], axis=0), axis=1).mean()
    south = np.linalg.norm(np.diff(grid[0, :, :], axis=0), axis=1).mean()
    east = np.linalg.norm(np.diff(grid[:, -1, :], axis=0), axis=1).mean()
    north = np.linalg.norm(np.diff(grid[-1, :, :], axis=0), axis=1).mean()
    mean_edge_lengths = np.array([west, south, east, north], dtype=float)

    di = np.linalg.norm(grid[:, 1:, :] - grid[:, :-1, :], axis=2)
    dj = np.linalg.norm(grid[1:, :, :] - grid[:-1, :, :], axis=2)
    sides = np.stack((di[:-1, :], di[1:, :], dj[:, :-1], dj[:, 1:]), axis=-1)
    longest = sides.max(axis=-1)
    shortest = sides.min(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(shortest > 0.0, longest / shortest, np.inf)
    aspect = float(np.mean(ratio))
    return mean_edge_lengths, aspect
