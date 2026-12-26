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
        for cell in ids:
            cell = tuple(cell)
            for a, b in zip(cell, cell[1:] + cell[:1]):
                key = (min(a, b), max(a, b))
                if key in owners:
                    pairs.append((owners.pop(key), index))
                else:
                    owners[key] = index
            index += 1
    return {v for edge in owners for v in edge}, np.asarray(pairs, dtype=int).reshape(-1, 2)


def _edge(a, b):
    return (min(a, b), max(a, b))


def _wall_cells(polygons, boundary):
    outer = {_edge(a, b) for edges in boundary.values() for a, b in edges}
    return {i: k for i, p in enumerate(polygons) for k, (a, b) in
            enumerate(zip(p, p[1:] + p[:1])) if _edge(a, b) in outer}


def _valid(shape, floor):
    _, _, _, turn, area = shape
    return ((area > 0).all() and (turn >= floor).all() and
            (turn <= np.pi-floor).all() and np.allclose(turn.sum(axis=1), 2*np.pi))


def _wall_targets(points, polygons, boundary):
    """Ideal house: vertical sides, equal eave heights, centred 120° roof."""
    nodes, targets, widths, tangents = [], [], [], []
    for i, k in _wall_cells(polygons, boundary).items():
        p = polygons[i]
        if len(p) != 5:
            continue
        a, b, *roof = p[k:]+p[:k]
        pa, pb = points[[a, b]]
        length = np.linalg.norm(pb-pa)
        eave = _rot(pb-pa) / np.sqrt(3.)
        nodes.extend(roof)
        targets.extend((pb+eave, (pa+pb)/2+1.5*eave, pa+eave))
        widths.extend([length]*3)
        tangents.extend([(pb-pa)/length]*3)
    return (np.asarray(nodes, dtype=int), np.asarray(targets).reshape(-1, 2),
            np.asarray(widths).reshape(-1, 1), np.asarray(tangents).reshape(-1, 2))


def polish(points, polygons, *, preserve=0, wall_targets=None):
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
    if wall_targets is not None:
        wall_nodes, target_xy, widths, tangents = wall_targets
        wall_weight = 220.

    def wall_error(xy):
        error = (xy[wall_nodes] - target_xy)/widths
        slip = np.sum(error*tangents, axis=1, keepdims=True)
        return (np.square(error).sum() + 3*np.square(slip).sum(),
                error + 3*slip*tangents)

    def coordinates(displacement):
        xy = points.copy()
        xy[free] += displacement.reshape(-1, 2)*scale
        return xy

    corner_weight = 180. if wall_targets is not None else 35.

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
        if wall_targets is not None:
            error_cost, error_grad = wall_error(xy)
            cost += wall_weight*error_cost
            np.add.at(grad, wall_nodes, 2*wall_weight*error_grad/widths)
        for k, (ids, (p, edges, squared, turn, _)) in enumerate(zip(groups, shapes)):
            logs = .5*np.log(squared)
            length_error = logs - logs.mean(axis=1, keepdims=True)
            angle_error = turn - 2*np.pi/ids.shape[1]
            low = np.minimum(turn - _TURN_TARGET, 0)
            high = np.maximum(turn - (np.pi - _TURN_TARGET), 0)
            cost += (2*np.square(length_error).sum() + np.square(angle_error).sum() +
                     corner_weight*(np.square(low).sum() + np.square(high).sum()))
            angle_grad = 2*(angle_error + corner_weight*(low + high))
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
    if wall_targets is not None:
        # Wall repair may trade a little global regularity for perpendicular
        # wall sides, but may not introduce a new core quality problem.
        seed_error, _ = wall_error(points)
        floor = _TURN_FLOOR
    for step in (1., .75, .5, .25, .125, .0625):
        candidate = coordinates(step*result.x)
        trial = [_geometry(candidate, ids) for ids in groups]
        # Positive turns summing to one revolution guarantee convex simple
        # cells. With fixed boundary and unchanged incidence, the core stays
        # a non-overlapping partition of the same domain.
        if not all(_valid(g, floor) for g in trial):
            continue
        aspect = np.percentile(np.concatenate([_aspect(g[2]) for g in trial]), [99, 100])
        if wall_targets is None:
            if np.all(aspect <= seed_aspect) and np.any(aspect < seed_aspect):
                return candidate
        elif (np.all(aspect <= seed_aspect*[1.03, 1.10]) and
              wall_error(candidate)[0] < seed_error):
            return candidate
    return points.copy()


def _transition_polish(points, polygons, wall, preserve):
    """Spread wall displacement into a graded band, with every wall cell locked."""
    if not wall:
        return points
    fixed, pairs = _adjacency([polygons])
    fixed.update(v for i in wall for v in polygons[i])
    adjacent = [set() for _ in polygons]
    for a, b in pairs:
        adjacent[a].add(b)
        adjacent[b].add(a)
    layers = {}
    front = set(wall)
    for depth in range(1, 6):
        front = {j for i in front for j in adjacent[i]} - wall.keys() - layers.keys()
        layers.update((i, depth) for i in front)
    free = np.array(sorted({v for i in layers for v in polygons[i] if v >= preserve} - fixed), int)
    if not len(free):
        return points
    live = np.zeros(len(points), dtype=bool)
    live[free] = True
    scales = np.full(len(points), np.inf)
    batches = []
    for n in range(4, 9):
        # A cell sharing just a vertex (e.g. at a contracted roof) also moves.
        # Include every such cell in the validation and the transition solve.
        ids = [i for i, p in enumerate(polygons) if len(p) == n and any(live[v] for v in p)]
        if not ids:
            continue
        cells = np.asarray([polygons[i] for i in ids], dtype=int)
        depth = np.array([layers.get(i, 6) for i in ids], dtype=float)
        _, _, squared, _, area = _geometry(points, cells)
        np.minimum.at(scales, cells, np.sqrt(squared).mean(axis=1)[:, None])
        batches.append((cells, depth == 1, 1 + 8/depth**2, area))
    if not any(first.any() for _, first, _, _ in batches):
        return points
    scale = scales[free, None]

    def coordinates(d):
        xy = points.copy()
        xy[free] += d.reshape(-1, 2)*scale
        return xy

    def compactness(squared, area, area0, n):
        # log(P²/(4*n*tan(pi/n)*A)): zero at the regular polygon, larger
        # for long/thin cells, even if their edge lengths happen to match.
        perimeter = np.sqrt(squared).sum(axis=1)
        comp = 2*np.log(perimeter) - np.log(4*n*np.tan(np.pi/n)*np.maximum(area, .04*area0))
        return np.maximum(comp, 0.), perimeter

    def objective(d):
        xy = coordinates(d)
        gradient = np.zeros_like(xy)
        cost = 0.
        for cells, _, weight, area0 in batches:
            vertices, edges, squared, turn, area = _geometry(xy, cells)
            n = cells.shape[1]
            comp, perimeter = compactness(squared, area, area0, n)
            logs = .5*np.log(squared)
            dlog = logs-logs.mean(axis=1, keepdims=True)
            long, short = logs.argmax(axis=1), logs.argmin(axis=1)
            rows = np.arange(len(cells))
            spread = np.maximum(logs[rows, long]-logs[rows, short]-np.log(1.75), 0.)
            dturn = turn-2*np.pi/n
            lo, hi = np.minimum(turn-.52, 0.), np.maximum(turn-(np.pi-.52), 0.)
            da = area/area0-1
            cost += np.dot(weight, np.square(dlog).sum(axis=1) + .8*np.square(dturn).sum(axis=1) +
                           60*(np.square(lo)+np.square(hi)).sum(axis=1) +
                           30*comp**2 + 10*spread**2 + .2*da**2)
            lg = 2*dlog
            lg[rows, long] += 20*spread
            lg[rows, short] -= 20*spread
            tg = 2*(.8*dturn+60*(lo+hi))
            eg = (lg[..., None]*edges + (tg-np.roll(tg, -1, axis=1))[..., None]*_rot(edges))/squared[..., None]
            eg += (120*comp/perimeter)[:, None, None]*edges/np.sqrt(squared)[..., None]
            ag = .4*da/area0 - np.where(area > .04*area0, 60*comp/np.maximum(area, .04*area0), 0.)
            vg = np.roll(eg, 1, axis=1)-eg + .5*ag[:, None, None]*_rot(
                np.roll(vertices, 1, axis=1)-np.roll(vertices, -1, axis=1))
            for j in range(2):
                gradient[:, j] += np.bincount(cells.ravel(), (weight[:, None]*vg[..., j]).ravel(), minlength=len(xy))
        return cost, (gradient[free]*scale).ravel()

    def scores(shapes):
        near_aspect, near_comp, band_aspect = [], [], []
        for (cells, first, _, area0), (_, _, squared, _, area) in zip(batches, shapes):
            aspect = _aspect(squared)
            band_aspect.extend(aspect)
            near_aspect.extend(aspect[first])
            near_comp.extend(compactness(squared, area, area0, cells.shape[1])[0][first])
        return np.array([max(near_aspect), max(near_comp), np.percentile(band_aspect, 95), max(band_aspect)])

    seed = scores([_geometry(points, cells) for cells, _, _, _ in batches])
    # Allow a modest redistribution even if the starting p95 is very low.
    # The worst cell in the band must still not deteriorate.
    band_p95_limit = max(1.85, 1.05*seed[2])
    limits = np.array([seed[0], seed[1], band_p95_limit, seed[3]])
    fit = minimize(objective, np.zeros(2*len(free)), jac=True, method='L-BFGS-B',
                   options={'maxiter': 200, 'maxfun': 350, 'ftol': 1e-10})
    if not np.isfinite(fit.x).all():
        return points
    for step in (1., .75, .5, .25):
        xy = coordinates(step*fit.x)
        shapes = [_geometry(xy, cells) for cells, _, _, _ in batches]
        if not all(_valid(shape, _TURN_FLOOR) for shape in shapes):
            continue
        measured = scores(shapes)
        if np.all(measured <= limits) and np.any(measured[:2] < seed[:2]):
            return xy
    return points


def regularise_walls(points, polygons, boundary, *, preserve=0):
    """Regularise the wall pentagons, then blend their shape into the core."""
    wall = _wall_cells(polygons, boundary)
    targets = _wall_targets(points, polygons, boundary)
    xy = points
    for _ in range(2):
        if not len(targets[0]):
            break
        refined = polish(xy, polygons, preserve=preserve, wall_targets=targets)
        if np.array_equal(refined, xy):
            break
        xy = refined
    result = aspect_summary(xy, polygons)
    original = aspect_summary(points, polygons)
    if (result['core_edge_aspect_p99'] > 1.05*original['core_edge_aspect_p99'] or
            result['core_edge_aspect_max'] > 1.15*original['core_edge_aspect_max']):
        xy = points
    return _transition_polish(xy, polygons, wall, preserve)
