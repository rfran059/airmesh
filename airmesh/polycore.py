"""Agglomerate a 2D triangular core into convex 4-8 sided polygons.

The input is a triangle mesh (``tris`` indexing ``xy``) whose boundary edges
are the edges incident to exactly one triangle.  Those boundary edges are kept
as whole polygon edges: no node is added and the core remains conforming with
the surrounding structured quad layers.

The agglomeration runs in three deterministic phases:

1. *Node-star seeds*: an independent set of interior nodes (not endpoints of
   any boundary edge) of valence ``min_sides..max_sides`` whose neighbour ring
   is a convex polygon with a fat minimum interior angle.  Each seed claims all
   its incident triangles.
2. *Greedy merging*: adjacent clusters (polygons or single triangles) are
   merged across an interior triangulation edge while the union stays a
   single convex polygon within ``min_sides..max_sides`` and above the minimum
   interior angle threshold.  The fattest candidate is merged first.
3. *Absorption*: any leftover single triangles are absorbed into an adjacent
   polygon when that stays convex and within ``max_sides``.

Every input triangle is covered exactly once.  A boundary edge appears in
exactly one polygon (or leftover triangle); an interior edge is either internal
to a polygon or shared by exactly two polygons/leftover triangles.

``polygonize`` returns ``(polys, leftover_tris)`` where ``polys`` is a list of
counter-clockwise vertex-id lists and ``leftover_tris`` is a list of
counter-clockwise triangle vertex-id tuples (node ids, not triangle indices)
that could not be absorbed.
"""

from __future__ import annotations

import heapq
import math
from typing import Iterable, Sequence

import numpy as np

# Quality thresholds in degrees.  A polygon must be strictly convex and free of
# near-straight vertices (an interior angle close to 180 degrees has a tiny
# corner sine and a near-zero scaled Jacobian), so both the smallest interior
# angle and the smallest exterior turn count against these thresholds.
SEED_MIN_ANGLE = 30.0
MERGE_MIN_ANGLE = 15.0
ABSORB_MIN_ANGLE = 15.0

_REL_TOL = 1e-12


def _edge(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _tri_edges(a: int, b: int, c: int) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    return (_edge(a, b), _edge(b, c), _edge(c, a))


def _is_ccw(xy: np.ndarray, a: int, b: int, c: int) -> bool:
    pa, pb, pc = xy[a], xy[b], xy[c]
    return (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) > 0.0


def _boundary_cycle(
    boundary: Iterable[tuple[int, int]], xy: np.ndarray
) -> tuple[tuple[int, ...], float] | None:
    """Turn a set of boundary edges into a single simple CCW cycle.

    Returns ``(verts, min_angle_deg)`` when the edges form one convex cycle,
    otherwise ``None``.  Degenerate (zero-area) and non-simple boundaries are
    rejected.
    """
    edges = list(boundary)
    if len(edges) < 3:
        return None
    adj: dict[int, list[int]] = {}
    for a, b in edges:
        if a == b:
            return None
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if len(adj) != len(edges):
        return None
    for lst in adj.values():
        if len(lst) != 2:
            return None

    start = min(adj)
    n = len(edges)
    verts = [start]
    prev = -1
    cur = start
    for _ in range(n - 1):
        n0, n1 = adj[cur]
        if prev == -1:
            nxt = min(n0, n1)
        elif n0 == prev:
            nxt = n1
        elif n1 == prev:
            nxt = n0
        else:  # pragma: no cover - degree 2 guarantees one matches
            return None
        if nxt == start:
            return None
        verts.append(nxt)
        prev, cur = cur, nxt
    if start not in adj[cur] or (adj[cur][0] != start and adj[cur][1] != start):
        return None
    if len(set(verts)) != n:
        return None
    # Check connectivity (a second disjoint cycle would still have equal
    # vertex and edge counts).
    if len(verts) != len(adj):
        return None

    pts = xy[verts]
    nxt_pts = np.roll(pts, -1, axis=0)
    area2 = float(np.sum(pts[:, 0] * nxt_pts[:, 1] - pts[:, 1] * nxt_pts[:, 0]))
    if area2 == 0.0:
        return None
    if area2 < 0.0:
        verts.reverse()
        area2 = -area2
    verts_t = tuple(verts)

    min_angle = _min_interior_angle(xy, verts_t)
    if min_angle is None:
        return None
    return verts_t, min_angle


def _min_interior_angle(xy: np.ndarray, verts: Sequence[int]) -> float | None:
    """Return the smallest interior angle in degrees, or None if not strictly convex."""
    n = len(verts)
    if n < 3:
        return None
    pts = xy[list(verts)]
    prev = np.roll(pts, 1, axis=0)
    nxt = np.roll(pts, -1, axis=0)
    e1 = pts - prev
    e2 = nxt - pts
    lens2 = np.maximum(np.sum(e1 * e1, axis=1), 1e-300)
    scale = float(np.max(lens2))
    tol = _REL_TOL * max(scale, 1e-300)
    crosses = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    if np.any(crosses <= tol):
        return None
    dots = e1[:, 0] * e2[:, 0] + e1[:, 1] * e2[:, 1]
    turning = np.degrees(np.arctan2(crosses, dots))  # in (0, 180) for left turns
    angles = 180.0 - turning
    # The corner sine is sin(interior) = sin(turning): a nearly straight vertex
    # (interior ~180, turning ~0) is as bad for the scaled Jacobian as a
    # needle (interior ~0).  Report the smaller of the two so a collinear
    # vertex can never slip through the min-angle threshold.
    return float(min(np.min(angles), np.min(turning)))


class _Cluster:
    __slots__ = ("cid", "tris", "boundary", "verts", "min_angle", "version", "active")

    def __init__(self, cid: int, tris: frozenset[int], boundary: frozenset[tuple[int, int]],
                 verts: tuple[int, ...] | None, min_angle: float):
        self.cid = cid
        self.tris = tris
        self.boundary = boundary
        self.verts = verts
        self.min_angle = min_angle
        self.version = 0
        self.active = True


def _merged_geometry(
    a: _Cluster, b: _Cluster, xy: np.ndarray, max_sides: int, min_sides: int, min_angle_req: float
) -> tuple[tuple[int, ...], frozenset[tuple[int, int]], frozenset[int], float] | None:
    shared = a.boundary & b.boundary
    if not shared:
        return None
    boundary = a.boundary ^ b.boundary
    if len(boundary) > max_sides or len(boundary) < min_sides:
        return None
    cyc = _boundary_cycle(boundary, xy)
    if cyc is None:
        return None
    verts, min_angle = cyc
    if len(verts) > max_sides or len(verts) < min_sides:
        return None
    if min_angle < min_angle_req:
        return None
    return verts, frozenset(boundary), a.tris | b.tris, min_angle


def polygonize(
    xy: np.ndarray,
    tris: Iterable[Sequence[int]],
    *,
    min_sides: int = 4,
    max_sides: int = 8,
) -> tuple[list[list[int]], list[tuple[int, int, int]]]:
    """Agglomerate triangles into convex polygons.

    Parameters
    ----------
    xy:
        ``(N, 2)`` array of node coordinates.
    tris:
        Iterable of triangle vertex-id triples.  Orientation is normalised to
        counter-clockwise; input is not mutated.
    min_sides, max_sides:
        Allowed polygon side counts (inclusive).  Must satisfy
        ``3 <= min_sides <= max_sides``.

    Returns
    -------
    (polys, leftover_tris):
        ``polys`` is a list of CCW polygons, each a list of node ids.  Each
        polygon has ``min_sides..max_sides`` distinct vertices.  ``leftover_tris``
        lists CCW triangle vertex-id triples not absorbed into a polygon.
    """
    if min_sides < 3 or max_sides < min_sides:
        raise ValueError(f"invalid side range: min_sides={min_sides}, max_sides={max_sides}")
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy must have shape (N, 2)")

    tri_list: list[tuple[int, int, int]] = []
    for t in tris:
        a, b, c = (int(t[0]), int(t[1]), int(t[2]))
        if a == b or b == c or a == c:
            raise ValueError(f"degenerate triangle with repeated node: {(a, b, c)}")
        if not _is_ccw(xy, a, b, c):
            a, b, c = a, c, b
        tri_list.append((a, b, c))

    n_tris = len(tri_list)
    if n_tris == 0:
        return [], []

    edge_tris: dict[tuple[int, int], list[int]] = {}
    tri_edges: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
    node_tris: dict[int, list[int]] = {}
    for ti, (a, b, c) in enumerate(tri_list):
        es = _tri_edges(a, b, c)
        tri_edges.append(es)
        for e in es:
            edge_tris.setdefault(e, []).append(ti)
        for v in (a, b, c):
            node_tris.setdefault(v, []).append(ti)

    for e, ts in edge_tris.items():
        if len(ts) > 2:
            raise ValueError(f"non-manifold edge {e}: incident to {len(ts)} triangles")

    boundary_edges = {e for e, ts in edge_tris.items() if len(ts) == 1}
    boundary_nodes: set[int] = set()
    for a, b in boundary_edges:
        boundary_nodes.add(a)
        boundary_nodes.add(b)

    # ---- Phase 1: node-star seeds ----------------------------------------
    claimed = [False] * n_tris
    blocked_nodes: set[int] = set()
    clusters: dict[int, _Cluster] = {}
    tri_cluster = [-1] * n_tris
    next_cid = 0

    seed_candidates: list[tuple[float, int, tuple[int, ...], frozenset[int], frozenset[tuple[int, int]]]] = []
    for v in sorted(node_tris):
        if v in boundary_nodes:
            continue
        incident = node_tris[v]
        valence = len(incident)
        if valence < min_sides or valence > max_sides:
            continue
        # Boundary of a node star: edges not incident to v (opposite edges).
        cnt: dict[tuple[int, int], int] = {}
        for ti in incident:
            a, b, c = tri_list[ti]
            for x, y in ((a, b), (b, c), (c, a)):
                if x == v or y == v:
                    continue
                e = _edge(x, y)
                cnt[e] = cnt.get(e, 0) + 1
        star_boundary = frozenset(e for e, k in cnt.items() if k == 1)
        # A pinched star would have an edge appearing twice as boundary.
        if len(star_boundary) != valence:
            continue
        cyc = _boundary_cycle(star_boundary, xy)
        if cyc is None:
            continue
        verts, min_angle = cyc
        if len(verts) != valence or min_angle < SEED_MIN_ANGLE:
            continue
        seed_candidates.append((-min_angle, v, verts, frozenset(incident), star_boundary))

    seed_candidates.sort(key=lambda item: (item[0], item[1]))
    for neg_angle, v, verts, incident, star_boundary in seed_candidates:
        if v in blocked_nodes:
            continue
        if any(claimed[ti] for ti in incident):
            continue
        cid = next_cid
        next_cid += 1
        cl = _Cluster(cid, incident, star_boundary, verts, -neg_angle)
        clusters[cid] = cl
        for ti in incident:
            claimed[ti] = True
            tri_cluster[ti] = cid
        # Independent set: block the seed and its node neighbours.
        blocked_nodes.add(v)
        for ti in incident:
            a, b, c = tri_list[ti]
            if a != v:
                blocked_nodes.add(a)
            if b != v:
                blocked_nodes.add(b)
            if c != v:
                blocked_nodes.add(c)

    # Remaining triangles start as single-triangle clusters.
    for ti in range(n_tris):
        if claimed[ti]:
            continue
        cid = next_cid
        next_cid += 1
        a, b, c = tri_list[ti]
        boundary = frozenset(_tri_edges(a, b, c))
        cl = _Cluster(cid, frozenset((ti,)), boundary, (a, b, c), 0.0)
        clusters[cid] = cl
        tri_cluster[ti] = cid

    # ---- Phase 2: greedy merging -----------------------------------------
    heap: list[tuple[float, int, int, int, int, int, tuple[int, ...], frozenset[tuple[int, int]], frozenset[int], float]] = []
    pair_pushed: set[tuple[int, int, int, int]] = set()

    def consider(ca: int, cb: int) -> None:
        if ca == cb:
            return
        cla = clusters[ca]
        clb = clusters[cb]
        if not (cla.active and clb.active):
            return
        if ca > cb:
            ca, cb = cb, ca
            cla, clb = clb, cla
        key = (ca, cb, cla.version, clb.version)
        if key in pair_pushed:
            return
        pair_pushed.add(key)
        geom = _merged_geometry(cla, clb, xy, max_sides, min_sides, MERGE_MIN_ANGLE)
        if geom is None:
            return
        verts, boundary, tris_set, min_angle = geom
        heapq.heappush(
            heap,
            (-min_angle, len(verts), ca, cb, cla.version, clb.version, verts, boundary, tris_set, min_angle),
        )

    def push_neighbours(cid: int) -> None:
        cl = clusters[cid]
        seen: set[int] = set()
        for e in cl.boundary:
            for ti in edge_tris[e]:
                other = tri_cluster[ti]
                if other != cid:
                    seen.add(other)
        for other in sorted(seen):
            consider(cid, other)

    for cid in sorted(clusters):
        push_neighbours(cid)

    def apply_merge(ca: int, cb: int, verts: tuple[int, ...], boundary: frozenset[tuple[int, int]],
                    tris_set: frozenset[int], min_angle: float) -> int:
        nonlocal next_cid
        cla = clusters[ca]
        clb = clusters[cb]
        cla.active = False
        clb.active = False
        cla.version += 1
        clb.version += 1
        cid = next_cid
        next_cid += 1
        cl = _Cluster(cid, tris_set, boundary, verts, min_angle)
        clusters[cid] = cl
        for ti in tris_set:
            tri_cluster[ti] = cid
        return cid

    while heap:
        neg_angle, _sides, ca, cb, va, vb, verts, boundary, tris_set, min_angle = heapq.heappop(heap)
        cla = clusters.get(ca)
        clb = clusters.get(cb)
        if cla is None or clb is None or not cla.active or not clb.active:
            continue
        if cla.version != va or clb.version != vb:
            continue
        # Re-validate the stored geometry against current clusters.
        geom = _merged_geometry(cla, clb, xy, max_sides, min_sides, MERGE_MIN_ANGLE)
        if geom is None:
            continue
        verts, boundary, tris_set, min_angle = geom
        cid = apply_merge(ca, cb, verts, boundary, tris_set, min_angle)
        push_neighbours(cid)

    # ---- Phase 3: absorb leftover single triangles ------------------------
    while True:
        singles = sorted(cid for cid, cl in clusters.items()
                         if cl.active and len(cl.tris) == 1)
        merged_any = False
        for cid in singles:
            cl = clusters.get(cid)
            if cl is None or not cl.active or len(cl.tris) != 1:
                continue
            # Candidate adjacent clusters, best merged angle first.
            best: tuple[float, int, tuple] | None = None
            neighbor_ids: set[int] = set()
            for e in cl.boundary:
                for ti in edge_tris[e]:
                    other = tri_cluster[ti]
                    if other != cid and clusters[other].active:
                        neighbor_ids.add(other)
            for other in sorted(neighbor_ids):
                geom = _merged_geometry(clusters[cid], clusters[other], xy, max_sides,
                                        min_sides, ABSORB_MIN_ANGLE)
                if geom is None:
                    continue
                key = (-geom[3], other)
                if best is None or key < (best[0], best[1]):
                    best = (-geom[3], other, geom)
            if best is not None:
                _, other, (verts, boundary, tris_set, min_angle) = best
                apply_merge(cid, other, verts, boundary, tris_set, min_angle)
                merged_any = True
        if not merged_any:
            break

    # ---- Collect results ---------------------------------------------------
    polys: list[tuple[tuple[int, ...], list[int]]] = []
    leftover: list[tuple[int, int, int]] = []
    for cl in clusters.values():
        if not cl.active:
            continue
        if len(cl.tris) == 1:
            (ti,) = tuple(cl.tris)
            leftover.append(tri_list[ti])
        else:
            assert cl.verts is not None
            polys.append((cl.verts, list(cl.verts)))

    polys.sort(key=lambda item: (min(item[0]), len(item[0]), item[0]))
    leftover.sort(key=lambda t: (min(t), t))
    return [p for _, p in polys], leftover
