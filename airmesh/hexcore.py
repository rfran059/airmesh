"""Hexagon-dominant polygonal core from the C-grid quad core.

The polyhedral topology agglomerates the *triangular* core into 4-8 sided
polygons.  This module takes a different route for the separate ``hexagonal``
topology: it starts from the same recombined quad core the quad-dominant
topology uses, triangulates every quad, and builds the **dual** cell complex.
Each interior vertex becomes one polygon whose number of sides is that vertex's
triangle valence; picking the diagonal of every quad to put as many interior
vertices at valence 6 as possible is what makes the core hexagon-dominant.
The boundary cells own one ring edge each, so the interface with the structured
C-grid layer stays conforming without moving or adding a single ring node.

The dual cell centers are the only new nodes.  They are placed inside their
primal triangles (a softmax barycentric parameterisation keeps that true by
construction) and relaxed with L-BFGS on a hinge penalty for small/pinched
corners.  This turns the centroid dual into a valid convex polygon complex
without changing its topology or the boundary discretisation.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.sparse import csr_matrix, lil_matrix

# Boundary cells also contain their ring edge and the centers of the fan
# triangles at its endpoints.  Requiring every boundary triangle option to be
# able to reach this corner quality keeps the diagonal solver from choosing a
# flat triangle where no interior center can make a clean convex corner.
_GEOMETRY_TARGET_DEG = 20.0
_OPT_TARGET_DEG = 18.0
_MIN_GATE_SJ = 0.20
_WALL_REG_WEIGHT = 30.0
_HINGE_WEIGHT = 20.0
_INTERIOR_ANGLE_WEIGHT = 4.0
_INTERIOR_EDGE_WEIGHT = 12.0
_WALL_EDGE_WEIGHT = 20.0
# Convex-valence guards in the diagonal MILP are applied only to vertices whose
# local cell edge is much larger than the median (the far-field/core cells a
# viewer notices).  Small near-wall/interface defects are cheaper to keep than
# to trade for a wave of far-field pentagon/heptagon pairs.
_DEGREE_BIG_FACTOR = 50.0
_DEGREE_BIG_PENALTY = 10.0
_DEGREE_SMALL_PENALTY = 1.0

# Barycentric samples used for the small boundary-triangle feasibility test.
_N_SAMPLES = 5
_BARY = np.array([(i, j, _N_SAMPLES - i - j)
                  for i in range(_N_SAMPLES + 1)
                  for j in range(_N_SAMPLES + 1 - i)], dtype=float) / _N_SAMPLES


def _area2(points, cycle):
    p = points[list(cycle)]
    return float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)))


def _ccw(points, cycle):
    return tuple(int(i) for i in cycle) if _area2(points, cycle) > 0 else \
        tuple(int(i) for i in reversed(cycle))


def _boundary_value(points, u, v, a, next_v):
    """Best min-corner quality (degrees) of a boundary triangle at its head v.

    ``C`` is the dual center of the triangle (u, v, a), constrained inside it.
    Two boundary corners depend on it: cell u has corner v (edge u->v then
    v->C), and cell v has corner v (C->v then v->next_v).  The returned value is
    the best achievable minimum of those two corner qualities.  A tiny barycentric
    grid is enough because the feasible center region is one triangle.
    """
    p = points[[u, v, a]]
    centers = _BARY @ p
    e1 = points[v] - points[u]
    e2 = centers - points[v]
    cross1 = e1[0] * e2[:, 1] - e1[1] * e2[:, 0]
    dot1 = e2 @ e1
    t1 = np.degrees(np.arctan2(cross1, dot1))
    f1 = points[v] - centers
    f2 = points[next_v] - points[v]
    cross2 = f1[:, 0] * f2[1] - f1[:, 1] * f2[0]
    dot2 = f1 @ f2
    t2 = np.degrees(np.arctan2(cross2, dot2))
    q1 = np.where((t1 > 0) & (t1 < 180), np.minimum(t1, 180.0 - t1), -1.0)
    q2 = np.where((t2 > 0) & (t2 < 180), np.minimum(t2, 180.0 - t2), -1.0)
    return float(np.max(np.minimum(q1, q2)))


def _tri_area_sign(points, a, b, c):
    p, q, r = points[a], points[b], points[c]
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _option_tris(q, opt):
    if opt == 0:
        return ((q[0], q[1], q[2]), (q[0], q[2], q[3]))
    return ((q[0], q[1], q[3]), (q[1], q[2], q[3]))


def _edge_in_tri(t, u, v):
    if (t[0], t[1]) == (u, v):
        return t[2]
    if (t[1], t[2]) == (u, v):
        return t[0]
    if (t[2], t[0]) == (u, v):
        return t[1]
    return None


def _geometry_allowed(points, quads, tris_in, boundary_edges, bnext):
    """Diagonal options consistent with positive triangles and clean boundary corners.

    Returns ``(allowed, target_deg)`` where ``allowed[q] = (ok0, ok1)`` for each
    quad touching a boundary edge.  The target starts at 20 degrees and is
    relaxed only when a boundary triangle (usually a leftover raw triangle that
    has no diagonal choice) physically cannot reach it.
    """
    raw_best = float("inf")
    for t in tris_in:
        for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if tuple(sorted((u, v))) in boundary_edges:
                a = next(x for x in t if x not in (u, v))
                raw_best = min(raw_best, _boundary_value(points, u, v, a, bnext[v]))
    # A quad only needs geometric help at its boundary edges, but every quad
    # must choose a diagonal that splits it into two positive triangles.
    tri_pos = {}
    for qi, q in enumerate(quads):
        pos = tuple(all(_tri_area_sign(points, *tri) > 0 for tri in _option_tris(q, opt))
                    for opt in (0, 1))
        if not any(pos):
            raise RuntimeError("hexagonal core quad has no non-inverted diagonal")
        tri_pos[qi] = pos
    if not math.isfinite(raw_best):
        # No raw boundary triangles: still honour the target floor.
        raw_best = 180.0
    targets = []
    cap = min(_GEOMETRY_TARGET_DEG, raw_best - 1e-6)
    t = cap
    while t >= 11.0:
        targets.append(t)
        t -= 1.0
    if not targets:
        targets = [10.0]
    for target in targets:
        allowed = {}
        ok_all = True
        for qi, q in enumerate(quads):
            bedges = [edge for edge in zip(q, np.roll(q, -1))
                      if tuple(sorted((int(edge[0]), int(edge[1])))) in boundary_edges]
            if not bedges:
                if tri_pos[qi] != (True, True):
                    allowed[qi] = tri_pos[qi]
                continue
            oks = []
            for opt in (0, 1):
                ts = _option_tris(q, opt)
                ok = tri_pos[qi][opt]
                if ok:
                    for u, v in bedges:
                        u, v = int(u), int(v)
                        third = None
                        for tri in ts:
                            third = _edge_in_tri(tri, u, v)
                            if third is not None:
                                break
                        if third is None or _boundary_value(points, u, v, third, bnext[v]) < target - 1e-6:
                            ok = False
                            break
                oks.append(ok)
            oks = tuple(oks)
            if oks != (True, True):
                allowed[qi] = oks
            if not any(oks):
                ok_all = False
        if ok_all:
            return allowed, min(_OPT_TARGET_DEG, target)
    # No global target worked for every boundary quad; keep only the options
    # that do satisfy at least the boundary-sj floor (if any), otherwise let the
    # center relaxation decide.
    floor = 11.6
    allowed = {}
    for qi, q in enumerate(quads):
        bedges = [edge for edge in zip(q, np.roll(q, -1))
                  if tuple(sorted((int(edge[0]), int(edge[1])))) in boundary_edges]
        oks = list(tri_pos[qi])
        if bedges:
            for opt in (0, 1):
                if not oks[opt]:
                    continue
                ts = _option_tris(q, opt)
                for u, v in bedges:
                    u, v = int(u), int(v)
                    third = next((z for tri in ts for z in [_edge_in_tri(tri, u, v)] if z is not None), None)
                    if third is None or _boundary_value(points, u, v, third, bnext[v]) < floor - 1e-6:
                        oks[opt] = False
                        break
        oks = tuple(oks)
        if not any(oks):
            oks = tri_pos[qi]
        if oks != (True, True):
            allowed[qi] = oks
    return allowed, floor


def _align_boundary_layers(points, quads, tris_in, bnext, boundary, preserve):
    """Put the primal core vertices next to the inner interface on normal strips.

    The core quads touching the inner boundary (the outer edge of the C-grid
    inflation layers) are only scaffolding for the dual polygons.  Their
    interior corners are discarded in the final mesh, so moving them onto a
    thin offset strip lets boundary triangles contain the required
    perpendicular direction; the dual-cell relaxation can then make the
    boundary cells upright instead of leaning over their base.
    """
    outer_verts = set()
    for edges in boundary.values():
        for a, b in edges:
            outer_verts.add(int(a))
            outer_verts.add(int(b))
    all_edges = [(int(u), int(v)) for u, v in bnext.items()]
    inner_edges = [(u, v) for u, v in all_edges
                   if u not in outer_verts and v not in outer_verts]
    prev = {int(v): int(u) for u, v in bnext.items()}
    bverts = set(bnext)
    edge_q = defaultdict(list)
    for qi, q in enumerate(quads):
        for u, v in zip(q, np.roll(q, -1)):
            edge_q[tuple(sorted((int(u), int(v))))].append(qi)
    b_edges = {tuple(sorted(e)) for e in all_edges}
    edge_count = []
    for q in quads:
        edge_count.append(sum(
            1 for u, v in zip(q, np.roll(q, -1))
            if tuple(sorted((int(u), int(v)))) in b_edges))
    align_edges = []
    for u, v in inner_edges:
        qis = edge_q.get(tuple(sorted((u, v))), [])
        if len(qis) == 1 and edge_count[qis[0]] == 1:
            align_edges.append((u, v))
    if not align_edges:
        return points
    align_verts = {v for e in align_edges for v in e}
    tang = {}
    tunit = {}
    for v in align_verts:
        p0, p1 = points[prev[v]], points[bnext[v]]
        t = p1 - p0
        n = float(np.linalg.norm(t))
        if n > 1e-12:
            t = t / n
        tunit[v] = t
        tang[v] = np.array([-t[1], t[0]])
    contrib = defaultdict(list)
    for u, v in align_edges:
        qis = edge_q.get(tuple(sorted((u, v))), [])
        if len(qis) != 1:
            continue
        q = [int(x) for x in quads[qis[0]]]
        base = float(np.linalg.norm(points[v] - points[u]))
        if base <= 1e-12:
            continue
        x1, y1, x2, y2 = (points[q[i]] for i in range(4))
        area = 0.5 * abs((x1[0] - x2[0]) * (y1[1] - y2[1])
                         - (x1[1] - x2[1]) * (y1[0] - y2[0]))
        # Height of the quad measured perpendicular to the boundary edge.
        h = area / base
        if h <= 1e-9:
            h = 0.35 * base
        # q is CCW [u, v, B, A]; B is the interior corner next to v, A next to u.
        apex_v = q[(q.index(v) - 1) % 4]
        if apex_v == u:
            apex_v = q[(q.index(v) + 1) % 4]
        nbr_u = [q[(q.index(u) - 1) % 4], q[(q.index(u) + 1) % 4]]
        apex_u = next((x for x in nbr_u if x != v), None)
        for node, bv in ((apex_u, u), (apex_v, v)):
            if node is None or node < preserve or node in bverts:
                continue
            target = (points[bv] + h * tang[bv]
                      + 0.15 * h * tunit[bv])
            contrib[node].append((bv, target))
    targets = {}
    for node, items in contrib.items():
        owners = {bv for bv, _ in items}
        if len(owners) != 1:
            continue
        targets[node] = np.mean([t for _, t in items], axis=0)
    qarr = np.asarray(quads, dtype=int) if quads else np.zeros((0, 4), dtype=int)
    tarr = np.asarray(tris_in, dtype=int) if tris_in else np.zeros((0, 3), dtype=int)

    def area(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) \
            - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])

    def valid(trial):
        if len(qarr):
            p = trial[qarr]
            ok0 = (area(p[:, 0], p[:, 1], p[:, 2]) > 0) & (area(p[:, 0], p[:, 2], p[:, 3]) > 0)
            ok1 = (area(p[:, 0], p[:, 1], p[:, 3]) > 0) & (area(p[:, 1], p[:, 2], p[:, 3]) > 0)
            if not bool((ok0 | ok1).all()):
                return False
        if len(tarr):
            p = trial[tarr]
            if not bool((area(p[:, 0], p[:, 1], p[:, 2]) > 0).all()):
                return False
        return True

    if targets:
        def feasible(alpha):
            trial = points.copy()
            for node, tg in targets.items():
                trial[node] = points[node] + alpha * (tg - points[node])
            return valid(trial), trial

        ok, trial = feasible(1.0)
        if ok:
            points[:] = trial
        else:
            lo, hi = 0.0, 1.0
            best = points.copy()
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                ok, trial = feasible(mid)
                if ok:
                    lo, best = mid, trial
                else:
                    hi = mid
            points[:] = best

    # A few interface edges are bordered by a raw core triangle instead of a
    # quad.  Rotate that triangle's apex into the forward-normal cone so those
    # remaining boundary cells can be upright too.
    edge_tri = defaultdict(list)
    for ti, t in enumerate(tris_in):
        t = [int(x) for x in t]
        for k in range(3):
            edge_tri[tuple(sorted((t[k], t[(k + 1) % 3])))].append((ti, t))
    tri_targets = {}
    for u, v in inner_edges:
        e = tuple(sorted((u, v)))
        if edge_q.get(e):
            continue
        lst = edge_tri.get(e, [])
        if len(lst) != 1:
            continue
        ti, tri = lst[0]
        apex = next((x for x in tri if x not in (u, v)), None)
        if apex is None or apex < preserve or apex in bverts or apex in targets:
            continue
        fwd = v if bnext.get(u) == v else u
        if fwd not in tang:
            continue
        base = float(np.linalg.norm(points[v] - points[u]))
        if base <= 1e-12:
            continue
        tang_dir = points[bnext[fwd]] - points[prev[fwd]]
        tang_dir = tang_dir / max(float(np.linalg.norm(tang_dir)), 1e-12)
        radius = max(float(np.linalg.norm(points[apex] - points[fwd])), 0.6 * base)
        direction = tang[fwd] + 0.35 * tang_dir
        direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
        tri_targets[apex] = points[fwd] + radius * direction

    for node, tg in tri_targets.items():
        lo, hi = 0.0, 1.0
        best = points.copy()
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            trial = points.copy()
            trial[node] = points[node] + mid * (tg - points[node])
            if valid(trial):
                lo, best = mid, trial
            else:
                hi = mid
        points[:] = best
    return points


def _wall_diagonal_plan(points, quads, boundary, bnext):
    """Orient every boundary cell upright with forward-apex diagonals.

    Each quad touching a boundary edge (outer domain wall or airfoil inflation
    interface) is split so the boundary triangle's interior vertex is the one
    nearer the edge's forward endpoint.  That puts the dual centre above the
    boundary node, so adjacent boundary cells share near-perpendicular sides
    instead of leaning over their base.  Quads at a hard corner keep the
    diagonal through the corner vertex.  Returns the forced diagonal choices.
    """
    wall_edges = {tuple(sorted((int(u), int(v)))) for u, v in bnext.items()}
    zone_verts = defaultdict(set)
    outer_verts = set()
    for name, edges in boundary.items():
        for a, b in edges:
            a, b = int(a), int(b)
            zone_verts[a].add(name)
            zone_verts[b].add(name)
            outer_verts.add(a)
            outer_verts.add(b)
    corners = {v for v, names in zone_verts.items() if len(names) > 1}
    edge_quads = defaultdict(list)
    for qi, q in enumerate(quads):
        for u, v in zip(q, np.roll(q, -1)):
            edge_quads[tuple(sorted((int(u), int(v))))].append(qi)
    edge_count = {}
    for qi, q in enumerate(quads):
        edge_count[qi] = sum(
            1 for u, v in zip(q, np.roll(q, -1))
            if tuple(sorted((int(u), int(v)))) in wall_edges)
    forced = {}
    for a, b in wall_edges:
        qis = edge_quads.get((a, b), [])
        if len(qis) != 1:
            continue
        qi = qis[0]
        if qi in forced:
            continue
        q = quads[qi]
        if edge_count[qi] >= 2:
            # Hard-corner quad: keep the shared corner vertex in both triangles
            # instead of making a triangle or a leaning corner cell.
            bedges = [e for e in (tuple(sorted((int(u), int(v))))
                                  for u, v in zip(q, np.roll(q, -1)))
                      if e in wall_edges]
            shared = [int(v) for v in q
                      if sum(v in e for e in bedges) >= 2]
            cvs = [v for v in shared if v in corners] or shared
            if len(cvs) == 1:
                forced[qi] = 0 if q.index(cvs[0]) % 2 == 0 else 1
            continue
        if bnext.get(a) == b:
            u, v = a, b
        elif bnext.get(b) == a:
            u, v = b, a
        else:
            continue
        if u in outer_verts and v in outer_verts:
            # Outer domain walls keep the furthest-along-edge apex that already
            # gives uniform upright wall pentagons.
            opp = [int(w) for w in q if int(w) not in (u, v)]
            apex = max(opp, key=lambda w: float(
                (points[w] - points[u]) @ (points[v] - points[u])))
        else:
            # Inner interface: cutting from the backward endpoint u to the
            # v-side quad neighbour gives a 5-sided cell facing the layer normal.
            pos_v = int(q.index(v))
            nbrs = [int(q[(pos_v - 1) % 4]), int(q[(pos_v + 1) % 4])]
            apex = next((w for w in nbrs if w != u), None)
        if apex is None:
            continue
        for opt in (0, 1):
            if any(_edge_in_tri(t, u, v) == apex for t in _option_tris(q, opt)):
                forced[qi] = opt
                break
    return forced


_FORCE_PENALTY = 1e6


def _solve_diagonals(points, quads, tris_in, bnext, allowed, forced=None):
    """Choose one diagonal per quad so interior triangle valences cluster at 6."""
    nq = len(quads)
    if nq == 0:
        return np.zeros(0, dtype=int)
    qnodes = defaultdict(list)
    tnodes = defaultdict(list)
    for qi, q in enumerate(quads):
        for v in q:
            qnodes[int(v)].append(qi)
    for ti, t in enumerate(tris_in):
        for v in t:
            tnodes[int(v)].append(ti)
    nodes = set(qnodes) | set(tnodes)
    bverts = set(int(v) for v in bnext)
    inter = sorted(nodes - bverts)
    bnd = sorted(nodes & bverts)
    base = {v: len(qnodes[v]) + len(tnodes[v]) for v in nodes}
    ni = len(inter)
    nb = len(bnd)
    nv = nq + 4 * ni
    A = lil_matrix((4 * ni + nb, nv), dtype=np.float64)
    lb = np.full(4 * ni + nb, -np.inf)
    ub = np.full(4 * ni + nb, np.inf)
    for i, v in enumerate(inter):
        const = 0
        for qi in qnodes[v]:
            q = quads[qi]
            pos = q.index(v)
            A[i, qi] = 1.0 if pos in (1, 3) else -1.0
            if pos in (0, 2):
                const += 1
        A[i, nq + 2 * i] = -1.0
        A[i, nq + 2 * i + 1] = 1.0
        rhs = 6 - base[v] - const
        lb[i] = ub[i] = rhs
        # Hard range keeps every interior polygon 4-8 sided.  The extra soft
        # bounds below penalise a degree-4 quad (and degree-8 octagon) far more
        # steeply than a degree-5/7 defect, so the solver prefers a pair of
        # pentagons/heptagons over one oversized quadrilateral plus wall heptagon.
    row = ni
    for i, v in enumerate(inter):
        const = 0
        for qi in qnodes[v]:
            q = quads[qi]
            pos = q.index(v)
            A[row, qi] = 1.0 if pos in (1, 3) else -1.0
            if pos in (0, 2):
                const += 1
        lb[row] = 4 - base[v] - const
        ub[row] = 8 - base[v] - const
        row += 1
    low_row = row
    for i, v in enumerate(inter):
        const = 0
        for qi in qnodes[v]:
            q = quads[qi]
            pos = q.index(v)
            A[row, qi] = -1.0 if pos in (1, 3) else 1.0
            if pos in (0, 2):
                const += 1
        A[row, nq + 2 * ni + i] = -1.0          # z >= 5 - degree
        ub[row] = base[v] + const - 5
        row += 1
    high_row = row
    for i, v in enumerate(inter):
        const = 0
        for qi in qnodes[v]:
            q = quads[qi]
            pos = q.index(v)
            A[row, qi] = 1.0 if pos in (1, 3) else -1.0
            if pos in (0, 2):
                const += 1
        A[row, nq + 3 * ni + i] = -1.0          # w >= degree - 7
        ub[row] = 7 - base[v] - const
        row += 1
    for v in bnd:
        const = 0
        for qi in qnodes[v]:
            q = quads[qi]
            pos = q.index(v)
            A[row, qi] = 1.0 if pos in (1, 3) else -1.0
            if pos in (0, 2):
                const += 1
        # Boundary vertex triangle degree = boundary cell sides - 2, so 2..6
        # gives valid 4..8 sided cells.  The soft degree-3 target below keeps
        # ordinary outer-wall vertices pentagonal; one boundary node shared by
        # three core quads can still need degree 4 (a hexagonal wall cell) when
        # no geometry-valid diagonal flip would remove it.
        lb[row] = 2 - base[v] - const
        ub[row] = 6 - base[v] - const
        row += 1
    lbv = np.zeros(nv)
    ubv = np.full(nv, np.inf)
    ubv[:nq] = 1.0
    for qi, oks in allowed.items():
        if oks == (True, False):
            ubv[qi] = 0.0
        elif oks == (False, True):
            lbv[qi] = 1.0
    c = np.zeros(nv)
    c[nq:nq + 2 * ni] = 1.0
    if ni:
        scales = np.ones(ni)
        for i, v in enumerate(inter):
            near = set()
            for qi in qnodes[v]:
                near.update(int(w) for w in quads[qi])
            for ti in tnodes[v]:
                near.update(int(w) for w in tris_in[ti])
            if near:
                d = points[list(near)] - points[v]
                scales[i] = float(np.max(np.einsum('ij,ij->i', d, d)))
        med = float(np.median(scales)) or 1.0
        weights = 1.0 + np.clip(scales / med, 0.0, 20.0)
        c[nq + 2 * np.arange(ni)] = weights
        c[nq + 2 * np.arange(ni) + 1] = weights
        big = scales > _DEGREE_BIG_FACTOR * med
        extra = np.where(big, _DEGREE_BIG_PENALTY * weights,
                         _DEGREE_SMALL_PENALTY * weights)
        c[nq + 2 * ni + np.arange(ni)] = extra
        c[nq + 3 * ni + np.arange(ni)] = extra
    # Try the original hard wall-plan pins first so every case that worked
    # before keeps its exact diagonal choice (the penalty path below can pick a
    # different equal-cost solution when it is scaled by a huge rank-1 term).
    hard_lbv, hard_ubv = lbv.copy(), ubv.copy()
    for qi, opt in (forced or {}).items():
        hard_lbv[qi] = hard_ubv[qi] = float(opt)
    res = milp(c=c, integrality=np.ones(nv), bounds=Bounds(hard_lbv, hard_ubv),
               constraints=LinearConstraint(csr_matrix(A), lb=lb, ub=ub),
               options={"time_limit": 45.0, "mip_rel_gap": 0.0})
    soft_c = None
    if res.x is None and forced:
        # A coarse C-grid wall (e.g. ~17 stations per surface) can have a
        # planned wall diagonal that makes an interior node's hard 4..8 range
        # infeasible.  Fall back to a high-weight preference, allowing the
        # minimum needed deviation instead of making the whole MILP infeasible.
        soft_c = c.copy()
        for qi, opt in forced.items():
            soft_c[qi] = -_FORCE_PENALTY if int(opt) == 1 else _FORCE_PENALTY
        res = milp(c=soft_c, integrality=np.ones(nv), bounds=Bounds(lbv, ubv),
                   constraints=LinearConstraint(csr_matrix(A), lb=lb, ub=ub),
                   options={"time_limit": 45.0, "mip_rel_gap": 0.0})
    if res.x is None:
        # Genuinely incompatible hard ranges (very coarse or degenerate raw
        # core): keep the polygon model alive and let the quality floor/sides
        # check judge the result instead of failing with an MILP error.
        # Rows ni..2*ni are the hard interior 4..8 range; rows 4*ni.. are the
        # boundary 2..6 range.  The degree-6 equalities and soft penalties stay.
        rlb, rub = lb.copy(), ub.copy()
        rlb[ni:2 * ni] = -np.inf
        rub[ni:2 * ni] = np.inf
        rlb[4 * ni:] = -np.inf
        rub[4 * ni:] = np.inf
        relaxed_c = soft_c if soft_c is not None else c
        res = milp(c=relaxed_c, integrality=np.ones(nv), bounds=Bounds(lbv, ubv),
                   constraints=LinearConstraint(csr_matrix(A), lb=rlb, ub=rub),
                   options={"time_limit": 45.0, "mip_rel_gap": 0.0})
    if res.x is None:
        raise RuntimeError("hexagonal core diagonal optimisation found no feasible solution")
    return np.round(res.x[:nq]).astype(int)


def _build_dual_topology(points, tris, bnext):
    """Polygon topology of the dual complex around every primal vertex.

    Interior vertices get one center per incident triangle (angular order from
    centroids, which are guaranteed inside their triangles).  Boundary vertices
    own the outgoing ring edge and walk their incident-triangle fan until the
    incoming boundary edge.  Vertex ids >= N are triangle centers ``N + ti``.
    """
    N = len(points)
    nt = len(tris)
    e2t = defaultdict(list)
    for ti, t in enumerate(tris):
        for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e2t[tuple(sorted((u, v)))].append((ti, u, v))
    bnd_directed = {e: ts[0][1:] for e, ts in e2t.items() if len(ts) == 1}
    bverts = set(v for e, (u, v) in bnd_directed.items() for v in (u, v))
    # Use the re-derived boundary map from the final triangulation so it is
    # consistent with the polygon fan walk.
    out_map = {u: v for (u, v) in bnd_directed.values()}
    if out_map.keys() != set(bnext.keys()) or any(out_map[k] != bnext[k] for k in out_map):
        # The triangulation must preserve the same boundary chain; a mismatch
        # means a quad had an inverted diagonal.
        raise RuntimeError("hexagonal core triangulation changed the boundary chain")
    tris_at = defaultdict(list)
    for ti, t in enumerate(tris):
        for v in t:
            tris_at[int(v)].append(ti)
    cen = np.array([(points[t[0]] + points[t[1]] + points[t[2]]) / 3.0 for t in tris])
    off = N
    polys = []
    interior_orders = {}
    boundary_orders = {}
    # Interior vertices.  Sort by the angle of triangle centroids, which are
    # inside their triangles, so the cyclic order matches the mesh fan.
    for v, inc in tris_at.items():
        if v in bverts:
            continue
        order = [ti for _, ti in sorted(
            (math.atan2(cen[ti, 1] - points[v, 1], cen[ti, 0] - points[v, 0]), ti)
            for ti in inc)]
        verts = [off + ti for ti in order]
        q = cen[order]
        reverse = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)) < 0
        if reverse:
            order.reverse()
        interior_orders[v] = order
        polys.append(tuple(off + ti for ti in order))
    for b in sorted(bverts):
        nxt = out_map[b]
        prev = None
        for u, v in bnd_directed.values():
            if v == b:
                prev = u
                break
        if prev is None:
            raise RuntimeError("hexagonal core boundary chain is not closed")
        # Find the triangle adjacent to the outgoing boundary edge.
        t0 = e2t[tuple(sorted((b, nxt)))][0][0]
        order = [t0]
        seen = {t0}
        cur = t0
        while True:
            moved = False
            for u in [int(x) for x in tris[cur] if int(x) != b]:
                key = tuple(sorted((b, u)))
                if key in bnd_directed:
                    continue
                for ti2, _, _ in e2t[key]:
                    if ti2 != cur and ti2 not in seen:
                        order.append(ti2)
                        seen.add(ti2)
                        cur = ti2
                        moved = True
                        break
                if moved:
                    break
            if not moved:
                break
        if len(order) != len(tris_at[b]):
            raise RuntimeError("hexagonal core boundary fan walk was incomplete")
        verts = [b, nxt] + [off + ti for ti in order]
        q = np.vstack((points[[b, nxt]], cen[order]))
        if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)) < 0:
            verts.reverse()
            order.reverse()
        boundary_orders[b] = (nxt, order, verts)
        polys.append(tuple(verts))
    # Rebuild interior polygons from the (possibly reversed) saved orders.
    polys = []
    for v, order in interior_orders.items():
        polys.append(tuple(off + ti for ti in order))
    for b in sorted(bverts):
        polys.append(tuple(boundary_orders[b][2]))
    return polys, interior_orders, boundary_orders, cen


def _relax_centers(points, tris, polys, target_deg, wall_specs=None,
                   inner_specs=False, center_init=None, free_centers=None,
                   logit_init=None, interior_specs=False):
    """Move triangle centers inside their triangles to make all cells convex.

    ``wall_specs`` maps polygon index -> boundary edge index lying on the outer
    domain walls; those wall cells target upright pentagons.  With
    ``inner_specs=True`` cells around the inner layer interface (detected from
    their preserved primal boundary edge) also target perpendicular sides.
    ``center_init``/``free_centers`` allow a second pass that only moves the
    triangle centers used by those inner cells, leaving outer wall cells fixed.
    """
    tris = np.asarray(tris, dtype=int)
    N = len(points)
    nt = len(tris)
    wall_specs = {} if wall_specs is None else wall_specs
    corner_a, corner_b, corner_c = [], [], []
    reg_wall, reg_target = [], []
    edge_u, edge_v, edge_cell, edge_ratio, edge_denom, edge_weight = [], [], [], [], [], []
    for pi, p in enumerate(polys):
        k = len(p)
        raw_spec = wall_specs.get(pi)
        spec_edges = None
        outer_cell = raw_spec is not None
        if outer_cell:
            spec_edges = ({int(raw_spec)} if isinstance(raw_spec, (int, np.integer))
                          else {int(x) for x in raw_spec})
        # Boundary cells inside the core (around the inflation-layer interface)
        # are the polygons with one edge between two preserved primal nodes.
        if inner_specs and spec_edges is None:
            primal_edges = [i for i in range(k)
                            if p[i] < N and p[(i + 1) % k] < N]
            if len(primal_edges) == 1:
                spec_edges = {primal_edges[0]}
        base_vertices = set()
        base_edge = None
        has_primal = any(int(v) < N for v in p)
        if spec_edges is not None:
            for e in spec_edges:
                base_vertices.add(e)
                base_vertices.add((e + 1) % k)
            if len(spec_edges) == 1:
                base_edge = next(iter(spec_edges))
        # Wall edge-length targets: house pentagon with vertical sides and 120
        # roof has roof sides L/sqrt(3); a corner quad aims for a square.
        base_len = 0.0
        if outer_cell and base_edge is not None:
            base_len = float(np.linalg.norm(
                points[int(p[(base_edge + 1) % k])] - points[int(p[base_edge])]))
        for i in range(k):
            corner_a.append(p[i - 1])
            corner_b.append(p[i])
            corner_c.append(p[(i + 1) % k])
            edge_u.append(int(p[i]))
            edge_v.append(int(p[(i + 1) % k]))
            edge_cell.append(pi)
            if spec_edges is None:
                if not has_primal and interior_specs and k >= 3:
                    reg_wall.append(_INTERIOR_ANGLE_WEIGHT)
                    reg_target.append(math.radians(180.0 * (k - 2) / k))
                    edge_ratio.append(1.0)
                    edge_denom.append(np.nan)
                    edge_weight.append(_INTERIOR_EDGE_WEIGHT)
                else:
                    reg_wall.append(0.0)
                    reg_target.append(0.0)
                    edge_ratio.append(1.0)
                    edge_denom.append(np.nan)
                    edge_weight.append(0.0)
                continue
            if outer_cell:
                wall_corner = i in base_vertices
                if k == 5:
                    # House pentagon: vertical sides on the wall, 120 deg roof.
                    interior = 90.0 if wall_corner else 120.0
                elif k == 4:
                    interior = 90.0
                else:
                    interior = 180.0 * (k - 2) / k
            else:
                # Perpendicular sides on the inflation-layer interface; the
                # remaining corners share the angle budget so the cell stays convex.
                if i in base_vertices:
                    interior = 90.0
                else:
                    nb = len(base_vertices)
                    interior = ((180.0 * (k - 2) - 90.0 * nb) / (k - nb)
                                if k > nb else 90.0)
            reg_wall.append(_WALL_REG_WEIGHT if outer_cell else 30.0)
            reg_target.append(math.radians(180.0 - interior))
            if outer_cell and base_edge is not None and base_len > 1e-12:
                if spec_edges is not None and i in spec_edges:
                    ratio = 1.0
                elif k == 5:
                    ratio = 1.0 / math.sqrt(3.0)
                elif k == 4:
                    ratio = 1.0
                else:
                    ratio = 1.0
                edge_ratio.append(ratio)
                edge_denom.append(base_len)
                edge_weight.append(_WALL_EDGE_WEIGHT if k == 5 else 0.0)
            else:
                # Keep interface cells driven by their perpendicular angles.
                edge_ratio.append(1.0)
                edge_denom.append(np.nan)
                edge_weight.append(0.0)
    corner_a = np.array(corner_a)
    corner_b = np.array(corner_b)
    corner_c = np.array(corner_c)
    reg_wall = np.array(reg_wall)
    reg_target = np.array(reg_target)
    edge_u = np.array(edge_u, dtype=int)
    edge_v = np.array(edge_v, dtype=int)
    edge_cell = np.array(edge_cell, dtype=int)
    edge_ratio = np.array(edge_ratio)
    edge_denom = np.array(edge_denom)
    edge_weight = np.array(edge_weight)
    npoly = len(polys)
    theta0 = math.radians(target_deg)
    P0 = points[tris[:, 0]]
    P1 = points[tris[:, 1]]
    P2 = points[tris[:, 2]]
    if free_centers is None:
        free_idx = np.arange(nt, dtype=int)
        freeze = None
    else:
        free_idx = np.array(sorted({int(i) for i in free_centers
                                    if 0 <= int(i) < nt}), dtype=int)
        freeze = np.ones(nt, dtype=bool)
        freeze[free_idx] = False
    nf = len(free_idx)
    init_centers = None if center_init is None else np.asarray(center_init, float)

    def coords_from_logits(logits, free_logits=None):
        full = np.zeros((nt, 2))
        if free_logits is not None:
            full[free_idx] = free_logits.reshape(nf, 2)
        w = np.exp(np.clip(full, -30.0, 30.0))
        s = w.sum(axis=1) + 1.0
        w0 = 1.0 / s
        w1 = w[:, 0] / s
        w2 = w[:, 1] / s
        centers = (w0[:, None] * P0 + w1[:, None] * P1 + w2[:, None] * P2)
        if init_centers is not None and freeze is not None:
            centers[freeze] = init_centers[freeze]
        return centers, full

    def objgrad(xflat):
        centers, logits = coords_from_logits(None, xflat)
        pts = np.vstack((points, centers))
        w = np.exp(np.clip(logits, -30.0, 30.0))
        s = w.sum(axis=1) + 1.0
        w0 = 1.0 / s
        w1 = w[:, 0] / s
        w2 = w[:, 1] / s
        PA = pts[corner_a]
        PB = pts[corner_b]
        PC = pts[corner_c]
        e1 = PB - PA
        e2 = PC - PB
        cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        dot = e1[:, 0] * e2[:, 0] + e1[:, 1] * e2[:, 1]
        r2 = dot * dot + cross * cross
        t = np.arctan2(cross, dot)
        q = np.where(t <= math.pi / 2, t, math.pi - t)
        deficit = np.maximum(0.0, theta0 - q)
        pen = deficit * deficit
        reg_err = t - reg_target
        reg = reg_wall * reg_err * reg_err
        gpts = np.zeros_like(pts)
        # Edge-length regularity (scale invariant for interior cells; relative
        # to the fixed wall base for wall cells).
        even = pts[edge_v] - pts[edge_u]
        el = np.hypot(even[:, 0], even[:, 1])
        esafe = el > 1e-12
        edge_loss = 0.0
        edge_terms = []
        gen_mask = (edge_weight > 0) & np.isnan(edge_denom)
        if np.any(gen_mask):
            gi = np.flatnonzero(gen_mask)
            gl = el[gi]
            gcells = edge_cell[gi]
            counts = np.bincount(gcells, minlength=npoly).astype(float)[gcells]
            sums = np.bincount(gcells, weights=gl, minlength=npoly)[gcells]
            mean = np.maximum(sums / np.maximum(counts, 1.0), 1e-12)
            ratio = gl / mean
            r = np.where(ratio < 0.78, ratio - 0.78,
                         np.where(ratio > 1.28, ratio - 1.28, 0.0))
            edge_loss += _INTERIOR_EDGE_WEIGHT * float(np.sum(r * r))
            sr = np.bincount(gcells, weights=r * gl, minlength=npoly)[gcells]
            coef = _INTERIOR_EDGE_WEIGHT * (
                2.0 * r / mean
                - 2.0 * sr / (np.maximum(counts, 1.0) * mean * mean))
            edge_terms.append((gi, coef))
        wall_mask = (edge_weight > 0) & np.isfinite(edge_denom)
        if np.any(wall_mask):
            wi = np.flatnonzero(wall_mask)
            wl = el[wi]
            den = edge_denom[wi]
            dev = wl / den - edge_ratio[wi]
            tol = 0.08
            r = np.where(dev < -tol, dev + tol,
                         np.where(dev > tol, dev - tol, 0.0))
            edge_loss += _WALL_EDGE_WEIGHT * float(np.sum(r * r))
            coef = 2.0 * _WALL_EDGE_WEIGHT * r / den
            edge_terms.append((wi, coef))
        loss = (_HINGE_WEIGHT * float(pen.sum()) + float(reg.sum())
                + edge_loss + 1e-8 * float(np.sum(logits[free_idx] * logits[free_idx])))
        dq = -2.0 * _HINGE_WEIGHT * deficit
        safe = r2 > 1e-30
        with np.errstate(invalid="ignore", divide="ignore"):
            fc = np.where(safe, dot / r2, 0.0)
            fs = np.where(safe, cross / r2, 0.0)
        dtde1 = np.stack((fc * e2[:, 1] - fs * e2[:, 0],
                          -fc * e2[:, 0] - fs * e2[:, 1]), axis=1)
        dtde2 = np.stack((-fc * e1[:, 1] - fs * e1[:, 0],
                          fc * e1[:, 0] - fs * e1[:, 1]), axis=1)
        sgn = np.where(t <= math.pi / 2, 1.0, -1.0)
        gdt = (dq * sgn + 2.0 * reg_wall * reg_err)[:, None]
        g1 = dtde1 * gdt
        g2 = dtde2 * gdt
        np.add.at(gpts, corner_a, -g1)
        np.add.at(gpts, corner_b, g1 - g2)
        np.add.at(gpts, corner_c, g2)
        for ei, coef in edge_terms:
            unit = even[ei] / np.maximum(el[ei], 1e-12)[:, None]
            np.add.at(gpts, edge_v[ei], coef[:, None] * unit)
            np.add.at(gpts, edge_u[ei], -coef[:, None] * unit)
        gc = gpts[N:]
        g0 = gc[:, 0] * P0[:, 0] + gc[:, 1] * P0[:, 1]
        g1c = gc[:, 0] * P1[:, 0] + gc[:, 1] * P1[:, 1]
        g2c = gc[:, 0] * P2[:, 0] + gc[:, 1] * P2[:, 1]
        ga = g0 * (-w0 * w1) + g1c * (w1 * (1 - w1)) + g2c * (-w2 * w1)
        gb = g0 * (-w0 * w2) + g1c * (-w1 * w2) + g2c * (w2 * (1 - w2))
        gx = np.stack((ga, gb), axis=1)
        if freeze is not None:
            gx[freeze] = 0.0
        else:
            gx += 2e-8 * logits
        return loss, gx[free_idx].ravel()

    if logit_init is not None:
        full_init = np.asarray(logit_init, float)
        x0 = full_init[free_idx].ravel() if nf else np.zeros(0)
    else:
        x0 = np.zeros(2 * nf)
    opts = {"maxiter": 450, "maxfun": 1000, "ftol": 1e-11, "gtol": 1e-8, "maxcor": 20}
    res = minimize(objgrad, x0, method="L-BFGS-B", jac=True, options=opts)
    centers, full_logits = coords_from_logits(None, res.x)
    return centers, res.fun, full_logits


def _min_corner_quality(points, poly):
    q = points[list(poly)]
    prev = np.roll(q, 1, axis=0) - q
    nxt = np.roll(q, -1, axis=0) - q
    cross = nxt[:, 0] * prev[:, 1] - nxt[:, 1] * prev[:, 0]
    dot = (prev * nxt).sum(axis=1)
    t = np.degrees(np.arctan2(cross, dot))
    val = np.where((t > 0) & (t < 180), np.minimum(t, 180.0 - t), -1.0)
    return float(val.min())


def hexagonize(points, quads, tris=None, boundary=None, preserve=0, *, repair_wall_junctions=False):
    """Build a hexagon-dominant dual polygon core.

    ``points`` is the combined C-grid node array; ``quads``/``tris`` are the
    core cells from the recombined gmsh core.  ``preserve`` is the number of
    leading rows in ``points`` that must keep their indices because the
    structured grid and wall zones already refer to them.

    Returns ``(new_points, polys, new_boundary)``.  Every core cell is a
    convex 4-8 sided polygon (interior hexagons are the large majority); the
    old core nodes that are only primal star centres are dropped.
    """
    points = np.asarray(points, dtype=float)[:, :2].copy()
    quads_in = [tuple(int(x) for x in q) for q in np.asarray(quads, dtype=int).reshape(-1, 4)]
    tris_in = [tuple(int(x) for x in t)
               for t in (np.zeros((0, 3), dtype=int) if tris is None
                         else np.asarray(tris, dtype=int).reshape(-1, 3))]
    boundary = {} if boundary is None else boundary
    preserve = int(preserve)
    quads = [_ccw(points, q) for q in quads_in]
    tris_in = [_ccw(points, t) for t in tris_in]
    if not quads and not tris_in:
        raise RuntimeError("hexagonal core generated no cells")
    # Boundary chains of the raw quad/tri core.
    edge_cells = defaultdict(list)
    for qi, q in enumerate(quads):
        for u, v in zip(q, np.roll(q, -1)):
            edge_cells[tuple(sorted((int(u), int(v))))].append(("q", int(u), int(v)))
    for ti, t in enumerate(tris_in):
        for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edge_cells[tuple(sorted((u, v)))].append(("t", u, v))
    boundary_edges = {}
    for e, lst in edge_cells.items():
        if len(lst) == 1:
            _, u, v = lst[0]
            boundary_edges[e] = (u, v)
    bnext = {}
    for e, (u, v) in boundary_edges.items():
        if u in bnext:
            raise RuntimeError("hexagonal core boundary has a branch node")
        bnext[u] = v
    if not bnext:
        raise RuntimeError("hexagonal core has no boundary chain")
    points = _align_boundary_layers(points, quads, tris_in, bnext, boundary, preserve)
    allowed, opt_target = _geometry_allowed(points, quads, tris_in, set(boundary_edges), bnext)
    forced = _wall_diagonal_plan(points, quads, boundary, bnext)
    xdiag = (_solve_diagonals(points, quads, tris_in, bnext, allowed, forced=forced)
             if quads else np.zeros(0, int))
    tris = []
    for qi, q in enumerate(quads):
        tris.extend(_option_tris(q, 0 if xdiag[qi] == 0 else 1))
    tris.extend(tris_in)
    tris = [tuple(int(x) for x in t) for t in tris]
    for t in tris:
        if _area2(points, t) <= 0:
            raise RuntimeError("hexagonal core produced an inverted triangle")
    outer_edges = {tuple(sorted((int(a), int(b)))) for edges in boundary.values() for a, b in edges}
    if repair_wall_junctions:
        from . import hexjunction

        points, tris = hexjunction.repair(points, tris, set(bnext),
                                          {v for edge in outer_edges for v in edge}, preserve)
    polys, interior_orders, boundary_orders, cen = _build_dual_topology(points, tris, bnext)
    # Identify the dual cells that own an outer domain-wall edge so the center
    # relaxation can regularise them into upright pentagons.
    wall_specs = {}
    for pi, poly in enumerate(polys):
        k = len(poly)
        for i in range(k):
            a, b = int(poly[i]), int(poly[(i + 1) % k])
            if tuple(sorted((a, b))) in outer_edges:
                wall_specs[pi] = i
                break
    gate_floor = math.degrees(math.asin(_MIN_GATE_SJ)) - 0.05

    def relax_candidate(specs, target):
        c, l, lg = _relax_centers(points, tris, polys, target, wall_specs=specs)
        p = np.vstack((points, c))
        w = min(_min_corner_quality(p, poly) for poly in polys)
        return c, p, w, l, lg

    centers, pts, worst, loss, logits = relax_candidate(wall_specs, opt_target)
    # Wall-shape regularisation can pinch a tiny corner in a very shallow gap;
    # fall back to the plain convex relaxation there rather than failing the mesh.
    if worst < gate_floor:
        centers2, pts2, worst2, loss2, logits2 = relax_candidate({}, opt_target)
        if worst2 > worst:
            centers, pts, worst, loss, logits = centers2, pts2, worst2, loss2, logits2
    # If the optimizer stopped with an unacceptable corner, give it one longer
    # L-BFGS pass on the same topology (rare; only when the hinge is nonzero).
    if worst < 15.0:
        specs2 = wall_specs if worst >= gate_floor else {}
        centers2, pts2, worst2, loss2, logits2 = relax_candidate(specs2, max(12.0, opt_target - 2.0))
        if worst2 > worst:
            centers, pts, worst, loss, logits = centers2, pts2, worst2, loss2, logits2
    if worst < gate_floor:
        raise RuntimeError(f"hexagonal core could not reach the polygon quality floor (worst corner {worst:.2f} deg)")
    n_primal = len(points)
    wall_centers = {int(v) - n_primal for pi in wall_specs for v in polys[pi]
                    if int(v) >= n_primal}
    inner_boundary_polys = []
    for pi, poly in enumerate(polys):
        if pi in wall_specs:
            continue
        k = len(poly)
        pe = [i for i in range(k)
              if int(poly[i]) < n_primal and int(poly[(i + 1) % k]) < n_primal]
        if len(pe) == 1:
            inner_boundary_polys.append(pi)
    inner_boundary_centers = {
        int(v) - n_primal for pi in inner_boundary_polys for v in polys[pi]
        if int(v) >= n_primal}
    interior_polys = [
        pi for pi, poly in enumerate(polys)
        if all(int(v) >= n_primal for v in poly)]
    interior_centers = {
        int(v) - n_primal for pi in interior_polys for v in polys[pi]
        if int(v) >= n_primal} - wall_centers - inner_boundary_centers
    if interior_centers:
        for target in (opt_target, max(12.0, opt_target - 2.0)):
            c2, l2, lg2 = _relax_centers(
                points, tris, polys, target, wall_specs={},
                center_init=centers, free_centers=interior_centers,
                logit_init=logits, interior_specs=True)
            p2 = np.vstack((points, c2))
            w2 = min(_min_corner_quality(p2, poly) for poly in polys)
            if w2 >= gate_floor:
                centers, pts, worst, loss, logits = c2, p2, w2, l2, lg2
                break
    # Second pass for the cells around the inner inflation-layer interface.
    # Freeze every center used by the outer wall cells so the already verified
    # outer row cannot move while the inner cells are made perpendicular.
    outer_fixed = set()
    for pi in wall_specs:
        for v in polys[pi]:
            if int(v) >= n_primal:
                outer_fixed.add(int(v) - n_primal)
    inner_polys = inner_boundary_polys
    if inner_polys:
        region = set(inner_polys)
        for _ in range(2):
            cset = {int(v) - n_primal for pi in region for v in polys[pi]
                    if int(v) >= n_primal}
            grown = set(region)
            for pi, poly in enumerate(polys):
                if pi in grown:
                    continue
                if any(int(v) >= n_primal and (int(v) - n_primal) in cset
                       for v in poly):
                    grown.add(pi)
            if len(grown) == len(region):
                break
            region = grown
        inner_centers = {int(v) - n_primal for pi in region for v in polys[pi]
                         if int(v) >= n_primal} - outer_fixed
        if inner_centers:
            targets = []
            for tg in (opt_target, max(12.0, opt_target - 2.0), 12.0):
                if tg not in targets:
                    targets.append(tg)
            for target in targets:
                c2, l2, lg2 = _relax_centers(
                    points, tris, polys, target, wall_specs={}, inner_specs=True,
                    center_init=centers, free_centers=inner_centers,
                    logit_init=logits)
                p2 = np.vstack((points, c2))
                w2 = min(_min_corner_quality(p2, poly) for poly in polys)
                if w2 >= gate_floor:
                    centers, pts, worst, loss, logits = c2, p2, w2, l2, lg2
                    break
    # Compact nodes: preserve the structured prefix; keep only boundary/core
    # nodes referenced by the final polygons, then append the centers.
    used = set()
    N = len(points)
    core_used = set()
    for p in polys:
        for idx in p:
            if idx < N:
                used.add(int(idx))
            # center ids are remapped separately below
    for edges in boundary.values():
        for a, b in edges:
            used.add(int(a))
            used.add(int(b))
    keep_prefix = set(range(min(preserve, N)))
    core_used = sorted(used - keep_prefix)
    oldmap = {i: i for i in keep_prefix}
    base = len(keep_prefix)
    for j, idx in enumerate(core_used):
        oldmap[idx] = base + j
    center_start = base + len(core_used)
    new_polys = []
    for p in polys:
        np_poly = []
        for idx in p:
            if idx < N:
                np_poly.append(oldmap[idx])
            else:
                np_poly.append(center_start + (idx - N))
        new_polys.append(tuple(np_poly))
    new_boundary = {}
    for name, edges in boundary.items():
        new_boundary[name] = [(oldmap[int(a)], oldmap[int(b)]) for a, b in edges]
    new_points = np.vstack((points[:base], points[core_used], centers))
    return new_points, new_polys, new_boundary
