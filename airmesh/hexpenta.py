"""Quality-first geometry pass for the experimental hex–penta core.

Keep the valid dual's connectivity and boundary coordinates. Optimise shared
vertices, not individual cells, so the mesh stays stitched at every edge.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

# Turning angles away from 0 and pi protect both almost-flat and sharp corners.
_TURN_TARGET = 0.34
_TURN_FLOOR = np.arcsin(0.2) + 0.001


def _groups(polygons):
    return [np.asarray(group, dtype=int) for group in
            ([p for p in polygons if len(p) == n] for n in range(4, 9)) if group]


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _rot(a):
    return np.stack((-a[..., 1], a[..., 0]), axis=-1)


def _geometry(points, ids):
    p = points[ids]
    next_p = np.roll(p, -1, axis=1)
    edges = next_p - p
    prev = np.roll(edges, 1, axis=1)
    squared = np.maximum(np.einsum('ijk,ijk->ij', edges, edges), 1e-28)
    turn = np.arctan2(_cross(prev, edges), np.einsum('ijk,ijk->ij', prev, edges))
    area = .5*_cross(p-p[:, :1], next_p-p[:, :1]).sum(axis=1)
    return p, edges, squared, turn, area


def _aspect(squared):
    return np.sqrt(squared.max(axis=1) / squared.min(axis=1))


def aspect_summary(points, polygons):
    """Length of longest / shortest side, excluding all structured cells."""
    a = np.concatenate([_aspect(_geometry(points, ids)[2]) for ids in _groups(polygons)])
    return dict(zip(('core_edge_aspect_p95', 'core_edge_aspect_p99', 'core_edge_aspect_max'),
                    map(float, np.percentile(a, [95, 99, 100]))))


def _adjacency(groups):
    """Return open boundary nodes and pairs of face indices sharing a side."""
    owners = {}
    pairs = []
    index = 0
    for ids in groups:
        for cell in ids.tolist():
            for a, b in zip(cell, cell[1:] + cell[:1]):
                key = (min(a, b), max(a, b))
                if key in owners:
                    pairs.append((owners.pop(key), index))
                else:
                    owners[key] = index
            index += 1
    return {v for edge in owners for v in edge}, np.asarray(pairs, dtype=int).reshape(-1, 2)


def polish(points, polygons, *, preserve=0):
    """Return a regularised copy, or the starting mesh if no safe step improves it.

    The seed is convex, consistently wound, and conforming. Never move its open
    boundary (including ring and outer-strip seams) or the structured prefix.
    """
    groups = _groups(polygons)
    if not groups:
        return points.copy()
    fixed, pairs = _adjacency(groups)
    left, right = pairs.T
    scales = np.full(len(points), np.inf)
    seed = [_geometry(points, ids) for ids in groups]
    offsets = np.cumsum([0, *map(len, groups)])
    sizes = np.concatenate([g[4] for g in seed])
    if (sizes <= 0).any():
        return points.copy()
    for ids, (_, _, squared, _, _) in zip(groups, seed):
        # Nondimensionalise each variable by the smallest incident cell size.
        np.minimum.at(scales, ids, np.sqrt(squared).mean(axis=1)[:, None])
    scales[list(fixed)] = np.inf
    scales[:preserve] = np.inf
    free = np.flatnonzero(np.isfinite(scales))
    if not free.size:
        return points.copy()
    scale = scales[free, None]

    def coordinates(displacement):
        xy = points.copy()
        xy[free] += displacement.reshape(-1, 2)*scale
        return xy

    def objective(displacement):
        xy = coordinates(displacement)
        grad = np.zeros_like(xy)
        shapes = [_geometry(xy, ids) for ids in groups]
        area = np.concatenate([g[4] for g in shapes])
        ratio = area/sizes
        log_area = np.log(np.maximum(ratio, 0.05)) + np.log(sizes)
        jump = log_area[left] - log_area[right]
        # Penalise abrupt transitions, not ordinary local size grading.
        excess = np.sign(jump)*np.maximum(np.abs(jump) - np.log(1.5), 0)
        jump_grad = (np.bincount(left, excess, minlength=len(area)) -
                     np.bincount(right, excess, minlength=len(area)))
        area_grad = .30*(ratio-1)/sizes + np.where(ratio > .05, 1.2*jump_grad / np.maximum(area, .05*sizes), 0)
        cost = .15*np.square(ratio-1).sum() + .60*np.square(excess).sum()
        for k, (ids, (p, edges, squared, turn, _)) in enumerate(zip(groups, shapes)):
            logs = .5*np.log(squared)
            length_error = logs - logs.mean(axis=1, keepdims=True)
            angle_error = turn - 2*np.pi/ids.shape[1]
            low = np.minimum(turn - _TURN_TARGET, 0)
            high = np.maximum(turn - (np.pi - _TURN_TARGET), 0)
            cost += (2*np.square(length_error).sum() + np.square(angle_error).sum() +
                     35*(np.square(low).sum() + np.square(high).sum()))
            angle_grad = 2*(angle_error + 35*(low + high))
            de = (4*length_error[..., None]*edges +
                  (angle_grad - np.roll(angle_grad, -1, axis=1))[..., None]*_rot(edges)) / squared[..., None]
            dp = np.roll(de, 1, axis=1) - de
            dp += .5*area_grad[offsets[k]:offsets[k+1], None, None]*_rot(
                np.roll(p, 1, axis=1) - np.roll(p, -1, axis=1))
            for j in range(2):
                grad[:, j] += np.bincount(ids.ravel(), dp[..., j].ravel(), minlength=len(points))
        return cost, (grad[free]*scale).ravel()

    zeros = np.zeros(2*len(free))
    result = minimize(objective, zeros, jac=True, method='L-BFGS-B',
                      options={'maxiter': 160, 'maxfun': 350, 'ftol': 1e-10})
    if not np.isfinite(result.x).all():
        return points.copy()

    worst_corner = min(float(np.minimum(g[3], np.pi-g[3]).min()) for g in seed)
    floor = max(_TURN_FLOOR, worst_corner - np.deg2rad(1))
    seed_aspect = np.percentile(np.concatenate([_aspect(g[2]) for g in seed]), [99, 100])
    for step in (1., .5, .25, .125, .0625):
        candidate = coordinates(step*result.x)
        trial = [_geometry(candidate, ids) for ids in groups]
        # Positive turns summing to one revolution guarantee convex simple
        # cells. With fixed boundary and unchanged incidence, the core stays
        # a non-overlapping partition of the same domain.
        if not all((g[4] > 0).all() and (g[3] >= floor).all() and
                   (g[3] <= np.pi-floor).all() and
                   np.allclose(g[3].sum(axis=1), 2*np.pi) for g in trial):
            continue
        aspect = np.percentile(np.concatenate([_aspect(g[2]) for g in trial]), [99, 100])
        if np.all(aspect <= seed_aspect) and np.any(aspect < seed_aspect):
            return candidate
    return points.copy()
