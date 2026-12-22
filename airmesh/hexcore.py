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


def _wall_diagonal_plan(points, quads, boundary, bnext):
    """Orient outer-wall cells upright with forward-apex diagonals.

    Each quad touching a straight outer-domain wall edge is split so the
    boundary triangle's interior vertex is the one nearer the edge's forward
    endpoint.  That puts the dual centre above the wall node, so adjacent wall
    cells share near-vertical sides instead of leaning over their base.  Corner
    quads keep the diagonal through the corner (so the box corner stays a
    4-sided cell).  Returns the forced diagonal choices.
    """
    wall_edges = set()
    zone_verts = defaultdict(set)
    for name, edges in boundary.items():
        for a, b in edges:
            a, b = int(a), int(b)
            wall_edges.add(tuple(sorted((a, b))))
            zone_verts[a].add(name)
            zone_verts[b].add(name)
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
            # Box-corner quad: keep the corner vertex in both triangles (4-sided
            # corner cell) instead of making a triangle or a leaning corner.
            cvs = [int(v) for v in q if int(v) in corners]
            if len(cvs) == 1:
                forced[qi] = 0 if q.index(cvs[0]) % 2 == 0 else 1
            continue
        if bnext.get(a) == b:
            u, v = a, b
        elif bnext.get(b) == a:
            u, v = b, a
        else:
            continue
        d = points[v] - points[u]
        opp = [int(x) for x in q if int(x) not in (u, v)]
        if not opp:
            continue
        apex = max(opp, key=lambda x: float((points[x] - points[u]) @ d))
        for opt in (0, 1):
            if any(_edge_in_tri(t, u, v) == apex for t in _option_tris(q, opt)):
                forced[qi] = opt
                break
    return forced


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
    nv = nq + 2 * ni
    A = lil_matrix((2 * ni + nb, nv), dtype=np.float64)
    lb = np.zeros(2 * ni + nb)
    ub = np.zeros(2 * ni + nb)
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
        # Every interior polygon must stay 4-8 sided (degree 4..8); a degree-3
        # vertex would become a triangular polygon, which the gate rejects.
    # Fill the 4..8 range rows separately (the equality row above carries the
    # diagonal-deviation variables; this row has only the binary diagonals).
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
    for v in bnd:
        const = 0
        for qi in qnodes[v]:
            q = quads[qi]
            pos = q.index(v)
            A[row, qi] = 1.0 if pos in (1, 3) else -1.0
            if pos in (0, 2):
                const += 1
        # Boundary vertex triangle degree = boundary cell sides - 2, so
        # 2..6 gives valid 4..8 sided cells.  With the forced forward-apex wall
        # diagonals this yields upright pentagons on every non-corner wall cell
        # except one transition quad per wall (a parity consequence of the 4
        # corner quads).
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
    for qi, opt in (forced or {}).items():
        lbv[qi] = ubv[qi] = float(opt)
    c = np.zeros(nv)
    c[nq:] = 1.0
    res = milp(c=c, integrality=np.ones(nv), bounds=Bounds(lbv, ubv),
               constraints=LinearConstraint(csr_matrix(A), lb=lb, ub=ub),
               options={"time_limit": 30.0, "mip_rel_gap": 0.0})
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


def _relax_centers(points, tris, polys, target_deg, wall_specs=None):
    """Move triangle centers inside their triangles to make all cells convex.

    ``wall_specs`` maps polygon index -> the polygon edge index lying on the
    outer domain wall.  Those wall cells additionally target upright, uniform
    pentagons (90 degree base corners, 120 degree roof corners) so the boundary
    row does not lean, while every polygon keeps the convex corner floor.
    """
    tris = np.asarray(tris, dtype=int)
    N = len(points)
    nt = len(tris)
    wall_specs = {} if wall_specs is None else wall_specs
    corner_a, corner_b, corner_c = [], [], []
    reg_wall, reg_target = [], []
    for pi, p in enumerate(polys):
        k = len(p)
        spec = wall_specs.get(pi)
        for i in range(k):
            corner_a.append(p[i - 1])
            corner_b.append(p[i])
            corner_c.append(p[(i + 1) % k])
            if spec is None:
                reg_wall.append(0.0)
                reg_target.append(0.0)
            else:
                wall_corner = i in (spec, (spec + 1) % k)
                if k == 5:
                    # House pentagon: vertical sides on the wall, 120 deg roof.
                    interior = 90.0 if wall_corner else 120.0
                elif k == 4:
                    interior = 90.0
                else:
                    interior = 180.0 * (k - 2) / k
                reg_wall.append(_WALL_REG_WEIGHT)
                reg_target.append(math.radians(180.0 - interior))
    corner_a = np.array(corner_a)
    corner_b = np.array(corner_b)
    corner_c = np.array(corner_c)
    reg_wall = np.array(reg_wall)
    reg_target = np.array(reg_target)
    theta0 = math.radians(target_deg)
    P0 = points[tris[:, 0]]
    P1 = points[tris[:, 1]]
    P2 = points[tris[:, 2]]

    def coords_from_logits(logits):
        w = np.exp(np.clip(logits, -30.0, 30.0))
        s = w.sum(axis=1) + 1.0
        w0 = 1.0 / s
        w1 = w[:, 0] / s
        w2 = w[:, 1] / s
        return (w0[:, None] * P0 + w1[:, None] * P1 + w2[:, None] * P2)

    def objgrad(xflat):
        logits = xflat.reshape(nt, 2)
        w = np.exp(np.clip(logits, -30.0, 30.0))
        s = w.sum(axis=1) + 1.0
        w0 = 1.0 / s
        w1 = w[:, 0] / s
        w2 = w[:, 1] / s
        centers = w0[:, None] * P0 + w1[:, None] * P1 + w2[:, None] * P2
        pts = np.vstack((points, centers))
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
        loss = float(pen.sum()) + float(reg.sum()) + 1e-8 * float(np.sum(logits * logits))
        dq = -2.0 * deficit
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
        gpts = np.zeros_like(pts)
        np.add.at(gpts, corner_a, -g1)
        np.add.at(gpts, corner_b, g1 - g2)
        np.add.at(gpts, corner_c, g2)
        gc = gpts[N:]
        g0 = gc[:, 0] * P0[:, 0] + gc[:, 1] * P0[:, 1]
        g1c = gc[:, 0] * P1[:, 0] + gc[:, 1] * P1[:, 1]
        g2c = gc[:, 0] * P2[:, 0] + gc[:, 1] * P2[:, 1]
        ga = g0 * (-w0 * w1) + g1c * (w1 * (1 - w1)) + g2c * (-w2 * w1)
        gb = g0 * (-w0 * w2) + g1c * (-w1 * w2) + g2c * (w2 * (1 - w2))
        gx = np.stack((ga, gb), axis=1) + 2e-8 * logits
        return loss, gx.ravel()

    x0 = np.zeros(2 * nt)
    opts = {"maxiter": 450, "maxfun": 1000, "ftol": 1e-11, "gtol": 1e-8, "maxcor": 20}
    res = minimize(objgrad, x0, method="L-BFGS-B", jac=True, options=opts)
    centers = coords_from_logits(res.x.reshape(nt, 2))
    return centers, res.fun


def _min_corner_quality(points, poly):
    q = points[list(poly)]
    prev = np.roll(q, 1, axis=0) - q
    nxt = np.roll(q, -1, axis=0) - q
    cross = nxt[:, 0] * prev[:, 1] - nxt[:, 1] * prev[:, 0]
    dot = (prev * nxt).sum(axis=1)
    t = np.degrees(np.arctan2(cross, dot))
    val = np.where((t > 0) & (t < 180), np.minimum(t, 180.0 - t), -1.0)
    return float(val.min())


def hexagonize(points, quads, tris=None, boundary=None, preserve=0):
    """Build a hexagon-dominant dual polygon core.

    ``points`` is the combined C-grid node array; ``quads``/``tris`` are the
    core cells from the recombined gmsh core.  ``preserve`` is the number of
    leading rows in ``points`` that must keep their indices because the
    structured grid and wall zones already refer to them.

    Returns ``(new_points, polys, new_boundary)``.  Every core cell is a
    convex 4-8 sided polygon (interior hexagons are the large majority); the
    old core nodes that are only primal star centres are dropped.
    """
    points = np.asarray(points, dtype=float)[:, :2]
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
    polys, interior_orders, boundary_orders, cen = _build_dual_topology(points, tris, bnext)
    # Identify the dual cells that own an outer domain-wall edge so the center
    # relaxation can regularise them into upright pentagons.
    outer_edges = {tuple(sorted((int(a), int(b))))
                   for edges in boundary.values() for a, b in edges}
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
        c, l = _relax_centers(points, tris, polys, target, wall_specs=specs)
        p = np.vstack((points, c))
        w = min(_min_corner_quality(p, poly) for poly in polys)
        return c, p, w, l

    centers, pts, worst, loss = relax_candidate(wall_specs, opt_target)
    # Wall-shape regularisation can pinch a tiny corner in a very shallow gap;
    # fall back to the plain convex relaxation there rather than failing the mesh.
    if worst < gate_floor:
        centers2, pts2, worst2, loss2 = relax_candidate({}, opt_target)
        if worst2 > worst:
            centers, pts, worst, loss = centers2, pts2, worst2, loss2
    # If the optimizer stopped with an unacceptable corner, give it one longer
    # L-BFGS pass on the same topology (rare; only when the hinge is nonzero).
    if worst < 15.0:
        specs2 = wall_specs if worst >= gate_floor else {}
        centers2, pts2, worst2, loss2 = relax_candidate(specs2, max(12.0, opt_target - 2.0))
        if worst2 > worst:
            centers, pts, worst, loss = centers2, pts2, worst2, loss2
    if worst < gate_floor:
        raise RuntimeError(f"hexagonal core could not reach the polygon quality floor (worst corner {worst:.2f} deg)")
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
