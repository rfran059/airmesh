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


class _AreaGrading:
    """Grade cell areas across the transition without changing its density."""

    def __init__(self, points, polygons, batches, pairs, depth, *, balanced=False):
        self.batches = batches
        self.present = np.zeros(len(polygons), dtype=bool)
        self.initial = np.ones(len(polygons))
        for ids, _, _, _, area in batches:
            self.initial[ids] = area
            self.present[ids] = True
        self.left, self.right = pairs[self.present[pairs].any(axis=1)].T
        for i in np.unique(np.r_[self.left, self.right]):
            if not self.present[i]:
                self.initial[i] = _geometry(points, np.asarray([polygons[i]]))[4][0]
        nearer = np.minimum(depth[self.left], depth[self.right])
        self.weight = 16*(1 + 3/(1+nearer)**2)
        self.near = nearer <= 2
        self.first = depth == 1
        self.first_two = self.present & (depth <= 2)
        # Compare a first-row cell with the wall bases it actually touches,
        # rather than applying one area target to short and long wall zones.
        cross_wall = (depth[self.left] == 0) != (depth[self.right] == 0)
        left, right = self.left[cross_wall], self.right[cross_wall]
        inner = np.where(depth[left] == 0, right, left)
        wall = np.where(depth[left] == 0, left, right)
        count = np.bincount(inner, minlength=len(polygons))
        ref = np.bincount(inner, self.initial[wall], minlength=len(polygons))/np.maximum(count, 1)
        self.balanced = balanced
        target = np.minimum(1.10*ref, self.initial[self.first].max()) if balanced else 1.25*ref
        if balanced:
            # The second row can absorb some redistribution, not a new large
            # outlier. Penalise it before the line search has to reject it.
            target[depth == 2] = self.initial[self.first_two].max()
        self.target = np.log(np.maximum(target, 1e-40))
        self.anchored = (count > 0) | (balanced & (depth == 2))
        self.anchor_weight = np.where(depth == 2, 1600., 320.) if balanced else 40.

    def evaluate(self, shapes):
        area = self.initial.copy()
        for (ids, *_), shape in zip(self.batches, shapes):
            area[ids] = shape[4]
        safe = np.maximum(area, .04*self.initial)
        logs = np.log(safe)
        return area, safe, logs, logs[self.left]-logs[self.right]

    def loss(self, shapes):
        area, safe, logs, jump = self.evaluate(shapes)
        above = np.where(self.anchored, np.maximum(logs-self.target, 0.), 0.)
        excess = np.sign(jump)*np.maximum(np.abs(jump)-np.log(1.22), 0.)
        jump_cost = excess**2
        jump_gradient = excess
        if self.balanced:
            # Stronger penalties only at conspicuous size cliffs. The broad
            # band can still follow the fill's original small-to-large grading.
            tail = np.sign(jump)*np.maximum(np.abs(jump)-np.log(1.40), 0.)
            cliff = np.sign(jump)*np.maximum(np.abs(jump)-np.log(2.05), 0.)
            jump_gradient += 6*tail + 80*cliff
            jump_cost += 6*tail**2 + 80*cliff**2
        pull = 2*self.weight*jump_gradient
        gradient = (np.bincount(self.left, pull, minlength=len(area)) -
                    np.bincount(self.right, pull, minlength=len(area)) + 2*self.anchor_weight*above)
        anchor_cost = np.dot(self.anchor_weight, above**2) if self.balanced else 40*np.dot(above, above)
        cost = np.dot(self.weight, jump_cost) + anchor_cost
        return cost, np.where(area > .04*self.initial, gradient/safe, 0.)

    def scores(self, shapes):
        area, _, _, jump = self.evaluate(shapes)
        return np.array([np.percentile(np.abs(jump[self.near]), 95),
                         np.abs(jump[self.near]).max(), area[self.first].max(),
                         area[self.first_two].max(), np.abs(jump).max()])


def _cell_centroids(vertices):
    local = vertices-vertices[:, :1]
    following = np.roll(local, -1, axis=1)
    cross = _cross(local, following)
    return vertices[:, 0] + (cross[..., None]*(local+following)).sum(axis=1)/(3*cross.sum(axis=1)[:, None])


class _FaceAlignment:
    """Keep shared faces normal to the line between neighbouring cell centres."""

    def __init__(self, points, polygons, batches, depth):
        owners = {}
        moving = {int(i) for ids, *_ in batches for i in ids}
        faces = []
        for i, poly in enumerate(polygons):
            for a, b in zip(poly, poly[1:]+poly[:1]):
                e = _edge(a, b)
                if e in owners:
                    j = owners.pop(e)
                    if i in moving or j in moving:
                        faces.append((a, b, i, j))
                else:
                    owners[e] = i
        self.a, self.b, self.i, self.j = np.asarray(faces, dtype=int).reshape(-1, 4).T
        local = np.minimum(depth[self.i], depth[self.j])
        self.weight = 25*np.where(local == 0, .25, 1+np.clip((7-local)/6, 0., 1.))
        self.row_faces = [(depth[self.i] == d) | (depth[self.j] == d) for d in range(2, 5)]
        self.means = np.array([points[list(p)].mean(axis=0) for p in polygons])
        self.centroids = self.means.copy()
        # Only the fixed centres touched by a graded face are needed.
        for i in set(np.r_[self.i, self.j]) - moving:
            self.centroids[i] = _cell_centroids(points[np.array([polygons[i]])])[0]
        self.batches = batches

    def _edges(self, xy, centres):
        delta = centres[self.j]-centres[self.i]
        edge = xy[self.b]-xy[self.a]
        dl = np.maximum(np.linalg.norm(delta, axis=1), 1e-20)
        el = np.maximum(np.linalg.norm(edge, axis=1), 1e-20)
        return delta/dl[:, None], edge/el[:, None], dl, el

    def loss(self, xy, shapes):
        centres = self.means.copy()
        for (ids, *_), shape in zip(self.batches, shapes):
            centres[ids] = shape[0].mean(axis=1)
        d, e, dl, el = self._edges(xy, centres)
        cos = np.einsum('ij,ij->i', d, e)
        excess = np.sign(cos)*np.maximum(np.abs(cos)-np.sin(np.deg2rad(12)), 0.)
        response = 2*self.weight*(cos+8*excess)
        dc = (response/dl)[:, None]*(e-cos[:, None]*d)
        ec = (response/el)[:, None]*(d-cos[:, None]*e)
        centre_grad = np.zeros_like(centres)
        edge_grad = np.zeros_like(xy)
        np.add.at(centre_grad, self.j, dc)
        np.add.at(centre_grad, self.i, -dc)
        np.add.at(edge_grad, self.b, ec)
        np.add.at(edge_grad, self.a, -ec)
        return np.dot(self.weight, cos**2+8*excess**2), centre_grad, edge_grad

    def scores(self, xy, shapes):
        """Validate against area centroids, not the optimizer's vertex means."""
        centres = self.centroids.copy()
        for (ids, *_), shape in zip(self.batches, shapes):
            centres[ids] = _cell_centroids(shape[0])
        d, e, _, _ = self._edges(xy, centres)
        dot = np.abs(np.einsum('ij,ij->i', d, e))
        return np.array([np.percentile(dot[select], [95, 100]) if select.any() else [0., 0.]
                         for select in self.row_faces])


def _directional_stretch(vertices):
    """Squared anisotropy of the centred vertex cloud, and its derivative."""
    p = vertices-vertices.mean(axis=1, keepdims=True)
    x, y = p[..., 0], p[..., 1]
    xx, yy = (x*x).sum(axis=1), (y*y).sum(axis=1)
    u, v = xx-yy, 2*(x*y).sum(axis=1)
    trace = np.maximum(xx+yy, 1e-20)
    ratio = (u*u+v*v)/trace**2
    scale = 4/trace[:, None]**2
    correction = (ratio*trace)[:, None, None]*p
    d = np.stack((u[:, None]*x+v[:, None]*y, v[:, None]*x-u[:, None]*y), axis=-1)
    return ratio, scale[..., None]*(d-correction)


def _transition_polish(points, polygons, wall, preserve, *, grade_area=False, balance_band=False):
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
    band_depth = 8 if balance_band else 5
    for depth in range(1, band_depth+1):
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
        # Include even vertex-only neighbours of the movable band in the
        # solve and in the validity guard.
        ids = np.asarray([i for i, p in enumerate(polygons) if len(p) == n and any(live[v] for v in p)], int)
        if not len(ids):
            continue
        cells = np.asarray([polygons[i] for i in ids], dtype=int)
        depth = np.array([layers.get(i, band_depth+1) for i in ids], dtype=float)
        weight = (1+3*np.maximum(0, 1-(depth-1)/6)) if balance_band else 1+8/depth**2
        _, _, squared, _, area = _geometry(points, cells)
        np.minimum.at(scales, cells, np.sqrt(squared).mean(axis=1)[:, None])
        batches.append((ids, cells, depth == 1, weight, area))
    if not any(first.any() for _, _, first, _, _ in batches):
        return points
    scale = scales[free, None]
    grading = alignment = None
    if grade_area or balance_band:
        depth = np.array([0 if i in wall else layers.get(i, band_depth+1) for i in range(len(polygons))])
        grading = _AreaGrading(points, polygons, batches, pairs, depth, balanced=balance_band)
    if balance_band:
        grading.weight *= 11/16
        alignment = _FaceAlignment(points, polygons, batches, depth)
    angle_weight = 8. if balance_band else .8
    edge_weight = 2. if balance_band else 1.
    spread_weight = 80. if balance_band else 10.
    edge_goal = np.log(1.62 if balance_band else 1.75)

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
        shapes = [_geometry(xy, cells) for _, cells, _, _, _ in batches]
        cost, area_gradient = grading.loss(shapes) if grading is not None else (0., None)
        if alignment is not None:
            align_cost, centre_grad, edge_grad = alignment.loss(xy, shapes)
            cost += align_cost
            gradient += edge_grad
        for (ids, cells, first, weight, area0), (vertices, edges, squared, turn, area) in zip(batches, shapes):
            n = cells.shape[1]
            comp, perimeter = compactness(squared, area, area0, n)
            logs = .5*np.log(squared)
            dlog = logs-logs.mean(axis=1, keepdims=True)
            long, short = logs.argmax(axis=1), logs.argmin(axis=1)
            rows = np.arange(len(cells))
            spread = np.maximum(logs[rows, long]-logs[rows, short]-edge_goal, 0.)
            dturn = turn-2*np.pi/n
            lo, hi = np.minimum(turn-.52, 0.), np.maximum(turn-(np.pi-.52), 0.)
            da = area/area0-1
            if balance_band:
                stretch, stretch_grad = _directional_stretch(vertices)
                cost += 16*np.dot(weight, stretch)
                protected = np.where(first, np.maximum(logs[rows, long]-logs[rows, short]-np.log(2.02), 0.), 0.)
                cost += 400*np.dot(weight, protected**2)
            cost += np.dot(weight, edge_weight*np.square(dlog).sum(axis=1) + angle_weight*np.square(dturn).sum(axis=1) +
                           60*(np.square(lo)+np.square(hi)).sum(axis=1) +
                           30*comp**2 + spread_weight*spread**2 + .2*da**2)
            lg = 2*edge_weight*dlog
            extreme = 2*spread_weight*spread + (800*protected if balance_band else 0.)
            lg[rows, long] += extreme
            lg[rows, short] -= extreme
            tg = 2*(angle_weight*dturn+60*(lo+hi))
            eg = (lg[..., None]*edges + (tg-np.roll(tg, -1, axis=1))[..., None]*_rot(edges))/squared[..., None]
            eg += (120*comp/perimeter)[:, None, None]*edges/np.sqrt(squared)[..., None]
            ag = .4*da/area0 - np.where(area > .04*area0, 60*comp/np.maximum(area, .04*area0), 0.)
            if area_gradient is not None:
                ag += area_gradient[ids]/weight
            vg = np.roll(eg, 1, axis=1)-eg + .5*ag[:, None, None]*_rot(
                np.roll(vertices, 1, axis=1)-np.roll(vertices, -1, axis=1))
            if balance_band:
                vg += 16*stretch_grad
            for j in range(2):
                contribution = weight[:, None]*vg[..., j]
                if alignment is not None:
                    contribution += centre_grad[ids, j, None]/n
                gradient[:, j] += np.bincount(cells.ravel(), contribution.ravel(), minlength=len(xy))
        return cost, (gradient[free]*scale).ravel()

    def scores(shapes):
        near_aspect, near_comp, band_aspect = [], [], []
        for (_, cells, first, _, area0), (_, _, squared, _, area) in zip(batches, shapes):
            aspect = _aspect(squared)
            band_aspect.extend(aspect)
            near_aspect.extend(aspect[first])
            near_comp.extend(compactness(squared, area, area0, cells.shape[1])[0][first])
        return np.array([max(near_aspect), max(near_comp), np.percentile(band_aspect, 95), max(band_aspect)])

    def all_shapes(xy):
        return [_geometry(xy, cells) for _, cells, _, _, _ in batches]

    def row_shape(shapes):
        """Compare each ring independently instead of ranking only row one."""
        turns = [[] for _ in range(3)]
        ratios = [[] for _ in range(3)]
        for (ids, cells, _, _, _), (_, _, squared, angle, _) in zip(batches, shapes):
            bend = np.abs(angle-2*np.pi/cells.shape[1]).max(axis=1)
            for k in range(3):
                row = depth[ids] == k+2
                turns[k].extend(bend[row])
                ratios[k].extend(_aspect(squared[row]) if row.any() else [])
        return np.asarray([np.r_[np.percentile(a, [95, 100]), np.percentile(r, [95, 100])]
                           if a else [0., 0., 0., 0.] for a, r in zip(turns, ratios)])

    original = all_shapes(points)
    seed = scores(original)
    # Allow a modest redistribution even if the starting p95 is very low.
    band_p95_limit = max(1.85, 1.05*seed[2])
    limits = np.array([seed[0], seed[1], band_p95_limit, seed[3]])
    floor = _TURN_FLOOR
    if grading is not None:
        seed_area = grading.scores(original)
        if alignment is None and seed_area[0] <= np.log(1.55) and seed_area[1] <= np.log(2.):
            return points
        # The shape pass is already accepted. Size grading may use a little
        # of its margin, but cannot put strong skew back behind the wall.
        limits = np.maximum(limits, [2.10, .23, 1.92, 2.30])
        worst = min(float(np.minimum(g[3], np.pi-g[3]).min()) for g in original)
        floor = max(floor, worst-np.deg2rad(3.))
    if balance_band:
        seed_faces = alignment.scores(points, original)
        seed_rows = row_shape(original)
        if seed_faces.max() <= np.sin(np.deg2rad(15)):
            return points
        # Protect the prior improvement in area and first-row shape while
        # relieving shear. Judge the actual faces and corners in each row.
        area_limit = seed_area + np.array([np.log(1.12), np.log(1.03),
                                          .045*seed_area[2], .03*seed_area[3], np.log(1.03)])
        shape_limit = seed_rows + [np.deg2rad(1), np.deg2rad(1), .04, .06]
        face_limit = seed_faces + np.sin(np.deg2rad(1))
    fit = minimize(objective, np.zeros(2*len(free)), jac=True, method='L-BFGS-B',
                   options={'maxiter': 340 if balance_band else (270 if grading is not None else 200),
                            'maxfun': 700 if balance_band else (480 if grading is not None else 350),
                            'ftol': 1e-10})
    if not np.isfinite(fit.x).all():
        return points
    for step in (1., .75, .5, .25):
        xy = coordinates(step*fit.x)
        shapes = all_shapes(xy)
        if not all(_valid(shape, floor) for shape in shapes):
            continue
        measured = scores(shapes)
        if not np.all(measured <= limits):
            continue
        if grading is None:
            if np.any(measured[:2] < seed[:2]):
                return xy
        elif balance_band:
            faces = alignment.scores(xy, shapes)
            if (np.all(grading.scores(shapes) <= area_limit) and
                    np.all(row_shape(shapes) <= shape_limit) and np.all(faces <= face_limit) and
                    faces.max() <= .92*seed_faces.max()):
                return xy
        else:
            area = grading.scores(shapes)
            # Check both transition rings and the seam against fixed cells so
            # geometry cannot simply push the largest size jump farther inward.
            if np.all(area <= seed_area + 1e-10) and np.any(area[:3] < seed_area[:3] - 1e-10):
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
        targets = _wall_targets(xy, polygons, boundary)
    result = aspect_summary(xy, polygons)
    original = aspect_summary(points, polygons)
    if (result['core_edge_aspect_p99'] > 1.05*original['core_edge_aspect_p99'] or
            result['core_edge_aspect_max'] > 1.15*original['core_edge_aspect_max']):
        xy = points
    xy = _transition_polish(xy, polygons, wall, preserve)
    xy = _transition_polish(xy, polygons, wall, preserve, grade_area=True)
    return _transition_polish(xy, polygons, wall, preserve, balance_band=True)
