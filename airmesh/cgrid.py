"""Structured C-strips, radial tail fans and nose guides in a shared Gmsh core."""
from __future__ import annotations

import dataclasses

import numpy as np

from . import hexcore, polycore, quality


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _norm(a):
    return np.linalg.norm(a, axis=-1)


def _wall_frame(contour):
    wall = np.asarray(contour, dtype=float).copy()
    if wall.ndim != 2 or wall.shape[1] != 2 or len(wall) < 9 or not np.isfinite(wall).all():
        raise ValueError('C-grid needs a finite TE-first airfoil contour')
    chord = float(_norm(wall - wall[0]).max())
    if chord <= 0 or _norm(wall[0] - wall[-1]) > 1e-8 * chord:
        raise ValueError('C-grid needs a sharp, closed trailing edge')
    wall[-1] = wall[0]
    area = _cross(wall[:-1] - wall[0], wall[1:] - wall[0]).sum()
    if abs(area) < 1e-9 * chord**2:
        raise ValueError('contour encloses no area (a flat or corrupt coordinate file); '
                         'check that the columns are x and y')
    if area < 0:
        wall = wall[::-1]
    tangent = np.diff(wall, axis=0)
    length = _norm(tangent)
    if np.any(length <= 1e-10 * chord):
        raise ValueError('C-grid wall contains repeated points or degenerate edges')
    tangent /= length[:, None]
    # A sharp cusp reverses the contour direction; a smooth leading edge does not.
    # Check the included angle without assuming the chord is parallel to global x.
    if np.dot(tangent[-1], tangent[0]) >= -0.5:
        raise ValueError('C-grid contour must start and end at a sharp trailing edge (included angle below 60 degrees)')
    normals = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    bisectors = normals[:-1] + normals[1:]
    if np.any(_norm(bisectors) < 1e-6):
        raise ValueError('C-grid wall doubles back at a contour point')
    outward = np.vstack((normals[0], bisectors / _norm(bisectors)[:, None], normals[-1]))
    # The bisector of the incoming surface tangents follows the cusp, not the global x axis.
    downstream = tangent[-1] - tangent[0]
    if _norm(downstream) < 1e-6:
        raise ValueError('C-grid could not determine a downstream direction at the trailing edge')
    return wall, outward, downstream / _norm(downstream), chord


def _quads_for_strip(ids):
    return np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]),
                    axis=-1).reshape(-1, 4)


def _edges(ids):
    return list(zip(ids[:-1], ids[1:]))


def _gap_stations(wall, outward, bands, p, target, chord):
    """Subdivide only the channel-facing edges; all original stations stay fixed."""
    from .channel_size import MARGIN_C

    if not bands:
        return wall, outward
    steps = p.dy1_mm * p.growth ** np.arange(p.layers)
    target = max(target, float(steps[-1]))
    depth = steps.sum()
    ring = wall + depth * outward
    mid = .5 * (ring[:-1] + ring[1:])
    normal = outward[:-1] + outward[1:]
    span = _norm(np.diff(ring, axis=0))
    selected = np.zeros(len(span), dtype=bool)
    for band in bands:
        x, y = mid.T
        lo = np.interp(x, band.x, band.low)
        hi = np.interp(x, band.x, band.high)
        offset = np.clip(y, lo, hi) - y
        pad = MARGIN_C * chord + target
        selected |= ((x >= band.x[0] - target) & (x <= band.x[-1] + target)
                     & (abs(offset) <= pad) & (offset * normal[:, 1] >= -1e-9))
    if not selected.any():
        return wall, outward
    # Grade tangential spacing over adjoining segments rather than introducing a step
    # at either end of a patch. Avoid moving the cusp or changing its fan angles.
    s = np.cumsum(span) - span / 2
    distance = np.full(len(s), np.inf)
    for i in np.flatnonzero(selected):
        distance = np.minimum(distance, abs(s - s[i]))
    count = np.maximum(1, np.ceil(span / (target + .55 * distance)).astype(int))
    if count.sum() - len(count) > 2048:
        raise ValueError('Channel target requires too many extra inflation stations; increase channel cell size')
    points, directions = [], []
    for i, n in enumerate(count):
        t = np.arange(n)[:, None] / n
        points.append(wall[i] + t * (wall[i + 1] - wall[i]))
        d = outward[i] + t * (outward[i + 1] - outward[i])
        d /= _norm(d)[:, None]
        d[0] = outward[i]
        directions.append(d)
    return np.vstack((*points, wall[-1])), np.vstack((*directions, outward[-1]))


def _structured(wall, outward, downstream, p, *, nose=None):
    steps = p.dy1_mm * p.growth ** np.arange(p.layers)
    heights = np.r_[0, np.cumsum(steps)]
    strip = wall[None, :, :] + heights[:, None, None] * outward[None, :, :]
    ids = np.arange(strip.shape[0] * strip.shape[1]).reshape(strip.shape[:2])
    # Placement samples the two surfaces with the same count and shares the LE point.
    nose = len(wall) // 2 if nose is None else nose
    # The nose guide runs straight upstream and horizontal, so it splits the whole core
    # into an upper and a lower half against the inlet wall. Following the leading-edge
    # normal instead produced a short, tilted stub that structured nothing.
    upstream = np.array([-1.0, 0.0])
    # The upper and lower wall endpoints coincide, but every off-wall node is distinct.
    ids[0, -1] = 0
    ids.flat[len(wall):] -= 1
    points = np.delete(strip.reshape(-1, 2), len(wall) - 1, axis=0)
    wall_quads = _quads_for_strip(ids)[:, ::-1]

    # Sweep from the lower stack to the upper stack through the downstream half-plane.
    normal = np.array([-downstream[1], downstream[0]])
    ends = outward[[-1, 0]]
    angles = np.linspace(*np.arctan2(ends @ normal, ends @ downstream), p.cgrid_wake_columns + 1)
    rays = np.cos(angles)[:, None] * downstream + np.sin(angles)[:, None] * normal
    rays[[0, -1]] = ends
    fan = wall[0] + heights[1:, None, None] * rays[None, :, :]
    # Bulge the middle of each paired sector on ring one to avoid nearly straight quad corners.
    bulge = 0.65 * (angles[1] - angles[0]) * heights[1]
    fan[0, 1:-1:2] += bulge * rays[1:-1:2]
    interior = fan[:, 1:-1].reshape(-1, 2)
    interior_ids = np.arange(len(points), len(points) + len(interior)).reshape(p.layers, -1)
    rings = np.column_stack((ids[1:, -1], interior_ids, ids[1:, 0]))
    first = rings[0]
    cap = np.column_stack((np.zeros(len(first)//2, int), first[:-2:2], first[1::2], first[2::2]))
    fan_quads = np.vstack((cap, _quads_for_strip(rings)[:, ::-1]))
    xy = np.vstack((points, interior))
    interface = np.r_[ids[-1], rings[-1, 1:-1]]
    quads = np.vstack((wall_quads, fan_quads))
    if (quality.quad_sj(xy, quads) <= 0).any():
        raise ValueError('C-grid layer or fan cells fold; reduce layer depth or inspect the wall coordinates')
    # The blocking boundary is not `interface`: it is the outer row (a closed walk over
    # both surfaces, starting and ending at the cusp) plus the fan arc. Return both, and
    # the column index of the leading edge, so a blocker can split at the right nodes.
    return (xy, quads, interface, _edges(ids[0]), len(fan_quads), ids[-1, nose], upstream,
            rings[-1, 1:-1], ids[-1].copy(), int(nose))


def _check_interface(polygon, chord):
    """Reject a crossing or touch before passing the hole to the core mesher."""
    vertices = (polygon - polygon[0]) / chord
    end = np.roll(vertices, -1, axis=0)
    lo, hi = np.minimum(vertices, end), np.maximum(vertices, end)
    tol = 1e-12
    for i, (a, b) in enumerate(zip(vertices, end)):
        start = i + 2
        stop = len(vertices) - (i == 0)  # skip adjacent edges, including wraparound
        maybe = np.flatnonzero(np.all((lo[start:stop] <= hi[i] + tol)
                                     & (hi[start:stop] >= lo[i] - tol), axis=1)) + start
        c, d = vertices[maybe], end[maybe]
        if len(maybe) and np.any((_cross(b-a, c-a) * _cross(b-a, d-a) <= tol**2)
                                & (_cross(d-c, a-c) * _cross(d-c, b-c) <= tol**2)):
            raise ValueError('C-grid outer layer intersects itself; reduce layer depth or check the contour')


def _ray_hit(origin, direction, poly):
    start = poly
    edge = np.roll(poly, -1, axis=0) - start
    delta = start - origin
    den = _cross(direction, edge)
    good = np.abs(den) > 1e-12
    distance = _cross(delta[good], edge[good]) / den[good]
    fraction = _cross(delta[good], direction) / den[good]
    hits = distance[(distance > 1e-8) & (fraction >= -1e-10) & (fraction <= 1 + 1e-10)]
    return float(hits.min()) if len(hits) else np.inf


def _add_guides(geo, xy, polygons, node_tags, specs, box, size):
    xmin, ymin, xmax, ymax = box
    frame = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
    guides, segments = [], []
    for index, direction in specs:
        origin = xy[index]
        limit = min(_ray_hit(origin, direction, poly) for poly in [frame, *polygons, *segments])
        if limit <= 1e-7 or not np.isfinite(limit):
            raise ValueError('C-grid wake guide has no clearance; separate the elements or enlarge the domain')
        # Run all the way to the far field: a guide that stops short leaves a ragged
        # transition and does nothing for the uniformity of the core. Keep at least
        # one far-field cell between its endpoint and the frame: a 2 % ray margin is
        # only 0.2 mm when a shallow top clips the ray, and that endpoint pinched to
        # the boundary made a SICN 0.015 sliver. A guide that cannot span the box
        # with that clearance is dropped like any other stub.
        clearance = max(0.02 * limit, size)
        reach = limit - clearance
        span = float(np.ptp(polygons[0][:, 0]))
        if reach <= 0.0 or reach < 0.15 * span:
            continue
        end = origin + reach * direction
        target = geo.addPoint(*map(float, end), 0, size)
        # Normals are graded by the size field along the curve. Forcing a uniform
        # transfinite count makes the first segment jump from a wall-sized cell to a
        # far-field one and inverts the core, so let the 1D mesher grade it.
        guides.append(geo.addLine(node_tags[index], target))
        segments.append(np.vstack((origin, end)))
    return guides


def _wake_guide_start(xy, arc, downstream, fraction):
    """Pick the outer-fan node whose ray is closest to a given fraction of the arc."""
    direction = np.array([-downstream[1], downstream[0]])
    rel = xy[arc] - xy[arc[len(arc) // 2]]
    angles = np.arctan2(rel @ direction, rel @ downstream)
    # Keep the fan of guides inside +-45 deg of the wake axis: lines closer to the wall
    # run almost tangent to their own block and get clipped into degenerate stubs.
    target = np.pi / 2 + (fraction - 0.5) * (np.pi / 2)
    return int(arc[int(np.argmin(np.abs(angles - target)))])


def _outer_valence_ok(points, quads, boundary):
    """True when every outer wall vertex has the regular raw-quad valence.

    Non-corner wall vertices must meet exactly two core quads and box corners one;
    a valence-3 wall vertex becomes a skewed hexagonal cell in the dual core.
    """
    from collections import Counter
    zones = {}
    for zone, edges in boundary.items():
        for a, b in edges:
            zones.setdefault(int(a), set()).add(zone)
            zones.setdefault(int(b), set()).add(zone)
    valence = Counter()
    for q in quads:
        for v in q:
            valence[int(v)] += 1
    for v, names in zones.items():
        expected = 1 if len(names) > 1 else 2
        if valence[v] != expected:
            return False
    return True


def _polygon_sides_valid(polys) -> bool:
    """True when every dual core cell is a 4..8 sided polygon."""
    return all(4 <= len(poly) <= 8 for poly in polys)


def _quad_core_share_ok(quads, tris) -> bool:
    """True when a quadrilateral core has quads and a meaningful quad share."""
    total = len(quads) + len(tris)
    return bool(len(quads) and total and
                len(quads) / total >= 1.0 - quality.TRI_SHARE_MAX)


def _core_mesh(xy, interfaces, noses, wake, box, p, rect_domain, configure_core,
               top_divisions=0, bottom_divisions=0, *, repair_wall_junctions=False,
               last_heights=None):
    import gmsh
    prefix_count = len(xy)
    if last_heights is None:
        last_heights = [p.dy1_mm * p.growth ** (p.layers - 1)] * len(interfaces)
    if len(last_heights) != len(interfaces):
        raise ValueError('C-grid needs one last-layer height per element interface')

    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setNumber('Mesh.MeshSizeMax', p.max_size_mm)
        gmsh.option.setNumber('Mesh.MeshSizeMin', p.min_size_mm)
        gmsh.model.add('cgrid-core')
        geo = gmsh.model.geo
        outer, outer_groups = rect_domain(geo, *box)
        geo.mesh.setSize([(0, tag) for tag in range(1, geo.getMaxTag(0) + 1)], p.max_size_mm)
        holes, curves, tags = [], [], {}
        polygons = [xy[interface] for interface in interfaces]
        core_min_target = float("inf")
        for interface, polygon, last_layer in zip(interfaces, polygons, last_heights):
            lengths = _norm(np.roll(polygon, -1, axis=0) - polygon)
            sizes = np.minimum(lengths, np.roll(lengths, 1))
            if p.core_far_mult:
                # The ring's edges stay fixed, but their lengths are not a lower
                # bound on core size. A bounded floor prevents tiny cells against
                # long, unsplittable edges while still allowing finer first cells.
                target = np.clip(last_layer * p.core_far_mult, .40 * sizes, 6. * sizes)
            else:
                target = np.maximum(sizes, np.minimum(2. * last_layer, 6. * sizes))
            target = np.minimum(target, p.max_size_mm)
            core_min_target = min(core_min_target, float(target.min()))
            ring = [geo.addPoint(float(x), float(y), 0, float(size))
                    for (x, y), size in zip(polygon, target)]
            tags.update(zip(interface, ring))
            sides = [geo.addLine(a, b) for a, b in _edges(ring + ring[:1])]
            holes.append(geo.addCurveLoop(sides))
            curves.extend(sides)
        guides = _add_guides(geo, xy, polygons, tags, [*noses, *wake], box, p.max_size_mm)
        surf = geo.addPlaneSurface([outer, *holes])
        geo.synchronize()
        for name, divisions in (('top', top_divisions), ('bottom', bottom_divisions)):
            if divisions:
                gmsh.model.mesh.setTransfiniteCurve(
                    outer_groups[name][0], int(divisions) + 1)
        for curve in curves:
            gmsh.model.mesh.setTransfiniteCurve(curve, 2)
        gmsh.model.mesh.embed(1, guides, 2, surf)
        fields = []
        if np.isfinite(core_min_target):
            # MeshSizeMin is a hard floor everywhere, including the thin transition
            # from a fixed, dy1-scale interface node to a far-field cell. A floor
            # above the smallest ring target forces slivers (20 mm against 0.088 mm
            # outer layer measured SICN 0.06 on a 2 c domain); the ring resolves
            # smaller cells no matter what, so never demand more than it prescribes.
            gmsh.option.setNumber('Mesh.MeshSizeMin',
                                  min(p.min_size_mm, core_min_target))
        if configure_core is not None:
            configure_core(gmsh, fields, box)
        if curves:
            # Grade the core size smoothly away from the fixed layer interface.
            # Point sizes alone leave gmsh's frontal advance free to drop a node
            # almost on the far-field edge when the box is shallow (SICN 0.015
            # measured with 0.1 c top clearance); a Distance/Threshold field
            # bounds the size near the ring and relaxes it to max_size far away.
            near = min(2.0 * min(last_heights), p.max_size_mm)
            dist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(dist, "CurvesList", curves)
            gmsh.model.mesh.field.setNumber(dist, "Sampling", 200)
            grade = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(grade, "InField", dist)
            gmsh.model.mesh.field.setNumber(grade, "SizeMin", near)
            gmsh.model.mesh.field.setNumber(grade, "SizeMax", p.max_size_mm)
            gmsh.model.mesh.field.setNumber(grade, "DistMin", 0.0)
            gmsh.model.mesh.field.setNumber(grade, "DistMax",
                                             max(4.0 * p.max_size_mm, 1.0))
            fields.append(grade)
        if fields:
            background = fields[0] if len(fields) == 1 else gmsh.model.mesh.field.add('Min')
            if len(fields) > 1:
                gmsh.model.mesh.field.setNumbers(background, 'FieldsList', fields)
            gmsh.model.mesh.field.setAsBackgroundMesh(background)
        # Algorithm 8 (Frontal-Delaunay for Quads) returns a triangle-only core around
        # these embedded rings (measured: 0 core quads), so triangulate and recombine.
        # Algorithm 8 keeps the best raw quad quality, but an occasional top-wall
        # node is shared by three core quads.  The hex dual turns that into a skewed
        # hexagonal wall cell and a pinched cluster of neighbours.  For the hex
        # topology, also try Algorithm 9 (Packing of Parallelograms), which keeps
        # every non-corner outer wall vertex at valence 2; it is preferred only when
        # its raw core has no outer valence-3 defect and still passes the gates.
        def dual(points, quads, tris, boundary):
            return hexcore.hexagonize(points, quads, tris, boundary, preserve=prefix_count,
                                      repair_wall_junctions=repair_wall_junctions)

        best, best_score = None, (-np.inf, -np.inf)
        hex_result = None
        hex_error = None
        hex_fallbacks = []
        if p.cgrid_core_algo:
            algorithms = (int(p.cgrid_core_algo),)
        elif p.topology == 'hexagonal':
            algorithms = (8, 9, 6)
        elif p.topology == 'quadrilateral':
            algorithms = (8, 6)          # 8 measured best: 99.99 % quads, core sj 0.64
        else:
            algorithms = (6, 5)
        for algorithm in algorithms:
            gmsh.option.setNumber('Mesh.Algorithm', algorithm)
            gmsh.model.mesh.generate(2)
            gmsh.model.mesh.optimize('Laplace2D', niter=8)
            if p.topology in ('quadrilateral', 'hexagonal'):
                gmsh.option.setNumber('Mesh.RecombinationAlgorithm', 3)   # blossom, full-quad
                gmsh.model.mesh.recombine()
            core = _join_core(gmsh, surf, xy, tags, curves, outer_groups, guides)
            points, quads, tris, core_boundary = core
            sj = float(quality.quad_sj(points, quads).min()) if len(quads) else 1.0
            sicn = core_sicn(points, tris) if len(tris) else 1.0
            clean_wall = _outer_valence_ok(points, quads, core_boundary)
            score = (int(clean_wall), min(sj, sicn), len(quads))
            if score > best_score:
                best, best_score = core, score
            accepted = (sicn >= quality.SICN_GATE and sj >= quality.SJ_FLOOR and
                        (p.topology != 'hexagonal' or clean_wall))
            if p.topology == 'quadrilateral':
                # A quad core must actually carry quads: a failed recombine that
                # falls back to triangles is not an acceptable core (the old
                # `len(quads) else 1.0` read a missing quad block as perfect).
                accepted = accepted and _quad_core_share_ok(quads, tris)
            if accepted:
                if p.topology != 'hexagonal':
                    break
                # The raw gates are not enough: the hex dual can still fail
                # its quality floor or diagonal MILP (e.g. a coarse 17-station
                # wall leaves tiny triangular pockets near the ring).  Try the
                # next core algorithm instead of failing the whole job.
                try:
                    candidate = dual(points, quads, tris, core_boundary)
                    if not _polygon_sides_valid(candidate[1]):
                        raise ValueError('hexagonal dual produced a polygon '
                                         'outside the 4..8 side range')
                    hex_result = candidate
                except (RuntimeError, ValueError) as exc:
                    hex_error = exc
                    gmsh.model.mesh.clear()
                    continue
                break
            if p.topology == 'hexagonal':
                # Keep raw cores that missed the preferred wall/gate test as
                # last-resort hex candidates; a coarse wall can still have a
                # perfectly valid dual even when clean_wall is false.
                hex_fallbacks.append((score, core))
            gmsh.model.mesh.clear()
        if best is None:
            raise RuntimeError('C-grid core generated no cells')
        if p.topology == 'quadrilateral' and not len(best[1]):
            raise RuntimeError('C-grid quadrilateral core generated no quads')
        points, quads, tris, boundary = best
        polys = []
        if p.topology == 'polyhedral' and len(tris):
            # 4-8 sided convex polygons: the triangular core is agglomerated without
            # touching any boundary edge, so the interface with the quad layers stays
            # conforming and no nodes are added.
            polys, leftover = polycore.polygonize(points, tris)
            tris = (np.asarray(leftover, dtype=int).reshape(-1, 3)
                    if len(leftover) else np.zeros((0, 3), dtype=int))
        elif p.topology == 'hexagonal':
            # The hex topology replaces the whole quad core with the dual cell
            # complex of its triangulation: boundary cells own the ring edges
            # (conforming, no ring node moves) and interior vertices become the
            # 4-8 sided core cells, mostly hexagons.  hex_result was already
            # produced inside the algorithm loop when a core passed the raw
            # gates; only the no-accepted-core fallback reruns on best here.
            if hex_result is not None:
                points, polys, boundary = hex_result
            else:
                for _score, (cand_points, cand_quads, cand_tris,
                             cand_boundary) in sorted(
                        hex_fallbacks, key=lambda item: item[0], reverse=True):
                    try:
                        candidate = dual(cand_points, cand_quads, cand_tris, cand_boundary)
                        if not _polygon_sides_valid(candidate[1]):
                            raise ValueError('hexagonal dual produced a polygon '
                                             'outside the 4..8 side range')
                        hex_result = candidate
                    except (RuntimeError, ValueError) as exc:
                        hex_error = exc
                        continue
                    points, polys, boundary = hex_result
                    break
                if hex_result is None:
                    if hex_error is not None and not repair_wall_junctions:
                        raise hex_error
                    # If every repaired candidate fails the polygon gates, use
                    # the untouched dual rather than introducing a point join.
                    points, polys, boundary = hexcore.hexagonize(
                        points, quads, tris, boundary, preserve=prefix_count)
            quads = np.zeros((0, 4), dtype=int)
            tris = np.zeros((0, 3), dtype=int)
        return points, quads, tris, polys, boundary, len(guides)
    finally:
        gmsh.finalize()


def _join_core(gmsh, surf, xy, tags, curves, outer_groups, guides):
    mesh = gmsh.model.mesh
    node_tags, coordinates, _ = mesh.getNodes()
    points = np.asarray(coordinates).reshape(-1, 3)[:, :2]
    join = {int(mesh.getNodes(0, tag)[0][0]): int(index) for index, tag in tags.items()}
    if len(join) != len(tags) or any(len(mesh.getElementsByType(1, c)[0]) != 1 for c in curves):
        raise RuntimeError('C-grid core did not preserve the exact interface discretisation')
    new_indices = [i for i, tag in enumerate(node_tags) if int(tag) not in join]
    join.update((int(node_tags[i]), len(xy) + j) for j, i in enumerate(new_indices))
    xy = np.vstack((xy, points[new_indices]))

    def connectivity(element_type, entity, width):
        nodes = mesh.getElementsByType(element_type, entity)[1]
        return np.fromiter((join[int(n)] for n in nodes), dtype=np.int64).reshape(-1, width)

    quads, tris = connectivity(3, surf, 4), connectivity(2, surf, 3)
    if not len(quads) and not len(tris):
        raise RuntimeError('C-grid core generated no cells')
    edges = {tuple(sorted(e)) for e in _cell_edges(quads, tris)}
    if any(tuple(sorted(e)) not in edges for g in guides for e in connectivity(1, g, 2)):
        raise RuntimeError('C-grid core did not preserve an embedded wake guide')
    boundary = {name: [tuple(edge) for curve in group for edge in connectivity(1, curve, 2)]
                for name, group in outer_groups.items()}
    return xy, quads, tris, boundary


def _contains(poly, point):
    x, y = point
    a, b = poly, np.roll(poly, -1, axis=0)
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    a, b = a[crosses], b[crosses]
    return bool(np.count_nonzero(x < a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])) % 2)


def _check_separation(polygons):
    for i, first in enumerate(polygons):
        for second in polygons[i+1:]:
            if (_contains(first, second[0]) or _contains(second, first[0])
                    or any(_ray_hit(a, b - a, second) <= 1 + 1e-10
                           for a, b in _edges(np.vstack((first, first[0]))))
                    or any(_ray_hit(a, b - a, first) <= 1 + 1e-10
                           for a, b in _edges(np.vstack((second, second[0]))))):
                raise ValueError('C-grid element layer/fan patches overlap; increase clearance or reduce layer depth')


def _ordered_chain(edges, xy, axis):
    """Node ids of a straight outer-core edge chain, sorted along ``axis``."""
    ids = sorted({int(v) for edge in edges for v in edge})
    if len(ids) < 2:
        raise RuntimeError('C-grid outer core boundary has fewer than two nodes')
    ids.sort(key=lambda i: float(xy[i, axis]))
    return np.asarray(ids, dtype=int)


def _outer_wall_layers(xy, quads, boundary, core_box, box, steps,
                       top_active, bottom_active):
    """Add structured inflation layers along active top/bottom domain walls.

    The core was meshed to ``core_box`` inset by the layer stack height.  Every
    core boundary node on that inset line is extruded outward in the same
    geometric steps as the airfoil stack, producing uniform quad columns with a
    wall edge at the original box.  The strips meet the core at its existing
    boundary nodes, so no interface is cut or re-meshed.
    """
    x0c, y0c, x1c, y1c = core_box
    x0, y0, x1, y1 = box
    cumulative = np.r_[0.0, np.cumsum(steps)]
    new_points, new_quads = [], []
    next_id = len(xy)

    def add_row(xs, y):
        nonlocal next_id
        ids = np.arange(next_id, next_id + len(xs), dtype=int)
        new_points.append(np.column_stack((xs, np.full(len(xs), float(y)))))
        next_id += len(xs)
        return ids

    def add_strip(name, outer_coord, growing_down):
        inner = _ordered_chain(boundary[name], xy, axis=0)
        xs = xy[inner, 0]
        if abs(xs[0] - x0c) > 1e-7 * max(1.0, abs(x1c - x0c)) or \
                abs(xs[-1] - x1c) > 1e-7 * max(1.0, abs(x1c - x0c)):
            raise RuntimeError('C-grid outer inflation strip does not span the domain')
        rows = [None] * (len(steps) + 1)
        rows[-1] = inner                       # inner row is the existing core edge
        for j in range(len(steps)):
            yj = outer_coord + (-cumulative[j] if growing_down else cumulative[j])
            rows[j] = add_row(xs, yj)
        # rows[0] is the wall row; rows[-1] is the existing core boundary.  Order
        # each quad counter-clockwise using whichever of its two rows is lower.
        for j in range(len(steps)):
            upper, lower = ((rows[j], rows[j + 1]) if growing_down
                            else (rows[j + 1], rows[j]))
            for i in range(len(inner) - 1):
                new_quads.append(((lower[i], lower[i + 1],
                                   upper[i + 1], upper[i])))
        wall = np.column_stack((rows[0][:-1], rows[0][1:]))
        side_left = np.column_stack(([rows[j][0] for j in range(len(steps))],
                                      [rows[j + 1][0] for j in range(len(steps))]))
        side_right = np.column_stack(([rows[j][-1] for j in range(len(steps))],
                                       [rows[j + 1][-1] for j in range(len(steps))]))
        return wall, side_left, side_right

    boundary = {name: list(edges) for name, edges in boundary.items()}
    metrics = {}
    if top_active:
        wall, left, right = add_strip('top', y1, True)
        boundary['top'] = [tuple(map(int, e)) for e in wall]
        boundary['inlet'] = list(boundary.get('inlet', [])) + [tuple(map(int, e)) for e in left]
        boundary['outlet'] = list(boundary.get('outlet', [])) + [tuple(map(int, e)) for e in right]
        metrics['outer_wall_bl_top_quads'] = int(len(wall) * len(steps))
    if bottom_active:
        wall, left, right = add_strip('bottom', y0, False)
        boundary['bottom'] = [tuple(map(int, e)) for e in wall]
        boundary['inlet'] = list(boundary.get('inlet', [])) + [tuple(map(int, e)) for e in left]
        boundary['outlet'] = list(boundary.get('outlet', [])) + [tuple(map(int, e)) for e in right]
        metrics['outer_wall_bl_bottom_quads'] = int(len(wall) * len(steps))
    if new_points:
        xy = np.vstack((xy, *new_points))
        quads = np.vstack((quads, np.asarray(new_quads, dtype=int)))
    metrics.update(outer_wall_bl_layers=int(len(steps)),
                   outer_wall_bl_height_mm=float(cumulative[-1]),
                   outer_wall_bl_quads=int(len(new_quads)))
    return xy, quads, boundary, metrics


def build_grid(contours, p, rect_domain, configure_core=None):
    """Stitch independent structured blocks to a single shared fluid core."""
    from . import channel_size

    span = np.ptp(contours[0][:, 0])
    walls = np.vstack(contours)
    xmin, ymin = walls.min(axis=0)
    xmax, ymax = walls.max(axis=0)
    box = (xmin - p.inlet_c * span, ymin - p.bottom_c * span,
           xmax + p.outlet_c * span, ymax + p.top_c * span)
    bands = channel_size.corridors(contours, box, p.channel_length_c) if p.channel_size_mm else []
    # Clamp the corridor target before sizing the wall-station budget: a stale
    # too-fine target used to blow the 2048-station cap in _gap_stations even
    # though add_fields would have clamped it ten lines later.
    channel_target = p.channel_size_mm
    if bands and channel_target:
        channel_target = channel_size.clamped_target(bands, channel_target, p.max_size_mm)
        if channel_target != p.channel_size_mm:
            p.channel_size_clamped_mm = channel_target

    def configure(gmsh, fields, bounds):
        if configure_core is not None:
            configure_core(gmsh, fields, bounds)
        fields.extend(channel_size.add_fields(gmsh, bands, p, span, target=channel_target))

    last_heights = [p.dy1_for(i) * p.growth ** (p.layers - 1)
                    for i in range(len(contours))]
    blocks, quad_blocks, interfaces, noses, wake = [], [], [], [], []
    wall_zones, wake_quads, offset, added = {}, 0, 0, 0
    cap_scores, layer_scores = [], []
    for i, contour in enumerate(contours, 1):
        # Each element's inflation stack is built here in python, so it is built at
        # that element's own first-layer height (the per-element sizing, or the
        # operator's per-element height in first-layer mode).
        pe = dataclasses.replace(p, dy1_mm=p.dy1_for(i - 1))
        wall, outward, downstream, chord = _wall_frame(contour)
        _check_interface(wall[:-1], chord)
        nose_col = None
        if bands and p.topology in ('quadrilateral', 'hexagonal', 'hex_penta'):
            le = wall[len(wall) // 2].copy()
            initial = len(wall)
            wall, outward = _gap_stations(wall, outward, bands, pe, channel_target, chord)
            added += len(wall) - initial
            nose_col = int(np.flatnonzero((wall == le).all(axis=1))[0])
        (xy, quads, interface, edges, fan_count, nose, heading,
         arc, _outer_row, _nose_col) = _structured(wall, outward, downstream, pe, nose=nose_col)
        scores = quality.quad_sj(xy, quads)
        cap_start, cap_end = len(quads) - fan_count, len(quads) - fan_count + p.cgrid_wake_columns // 2
        cap_scores.append(float(scores[cap_start:cap_end].min()))
        layer_scores.append(float(np.r_[scores[:cap_start], scores[cap_end:]].min()))
        _check_interface(xy[interface], chord)
        blocks.append(xy)
        quad_blocks.append(quads + offset)
        interfaces.append(interface + offset)
        noses.append((nose + offset, heading))
        # Wake guides run downstream from the outer fan arc to the outlet, so the core
        # behind the airfoil is split into ordered bands instead of one isotropic blob.
        for j in range(p.cgrid_wake_guides):
            start = _wake_guide_start(xy, arc, downstream, (j + 0.5) / p.cgrid_wake_guides)
            wake.append((start + offset, downstream))
        wall_zones[f'airfoil_{i}_wall'] = np.asarray(edges) + offset
        wake_quads += fan_count
        offset += len(xy)
    xy = np.vstack(blocks)
    x0, y0, x1, y1 = box
    frame = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    rings = [xy[interface] for interface in interfaces]

    def clear_to_frame(origin, direction):
        """Length of a guide that reaches the far field without touching another block.

        Clipping at a neighbouring ring looks harmless but lands mid-edge, which splits
        that ring's boundary edge and leaves an undeclared single-sided edge (the
        exported boundary set then no longer matches the mesh). Such a guide is dropped.
        """
        to_frame = _ray_hit(origin, direction, frame)
        to_block = min(_ray_hit(origin, direction, poly) for poly in rings)
        if not np.isfinite(to_frame) or to_block < to_frame - 1e-9:
            return None
        return to_frame

    band = getattr(p, 'boundary_mode', 'free_air')
    top_active = band == 'wind_tunnel'
    bottom_active = band in ('wind_tunnel', 'ground_effect')
    bl_steps = p.dy1_mm * p.growth ** np.arange(p.layers)
    bl_height = float(bl_steps.sum())
    core_box = (x0, y0 + (bl_height if bottom_active else 0.0),
                x1, y1 - (bl_height if top_active else 0.0))
    top_divisions = bottom_divisions = 0
    if top_active or bottom_active:
        if core_box[3] - core_box[1] <= 0.2 * (ymax - ymin):
            raise ValueError('C-grid wall inflation depth leaves no room for the core')

    # No structure lines: an embedded line does not make the core ordered, it only
    # splits a cell row (measured: the inlet-to-nose line changed nothing but the cell
    # count). Ordering the core needs real blocking, not a guide curve.
    noses = []
    wake = [(i, d) for i, d in wake if clear_to_frame(xy[i], d) is not None]
    if not np.isfinite(xy).all() or np.any(xy <= box[:2]) or np.any(xy >= box[2:]):
        raise ValueError('C-grid layer/fan patch touches the far field; increase domain clearance or reduce layer depth')
    _check_separation([xy[interface] for interface in interfaces])
    quality_core = p.topology == 'hex_penta'
    seed_params = dataclasses.replace(p, topology='hexagonal') if quality_core else p
    prefix_count = len(xy)
    xy, core_quads, tris, polys, boundary, kept_guides = _core_mesh(
        xy, interfaces, noses, wake, core_box, seed_params, rect_domain, configure,
        top_divisions=top_divisions, bottom_divisions=bottom_divisions,
        repair_wall_junctions=quality_core, last_heights=last_heights)
    shape_metrics = {}
    if quality_core:
        from . import hexpenta

        xy = hexpenta.polish(xy, polys, preserve=prefix_count)
        xy = hexpenta.regularise_walls(xy, polys, boundary, preserve=prefix_count)
        shape_metrics = hexpenta.aspect_summary(xy, polys)
    boundary.update(wall_zones)
    core_sj = float(quality.quad_sj(xy, core_quads).min()) if len(core_quads) else None
    bl_metrics = {}
    if top_active or bottom_active:
        xy, core_quads, boundary, bl_metrics = _outer_wall_layers(
            xy, core_quads, boundary, core_box, box, bl_steps, top_active, bottom_active)
    quads = np.vstack((*quad_blocks, core_quads))
    _check_connectivity(quads, tris, boundary, polys)
    metrics = {
        'cgrid_wake_quads': wake_quads, 'cgrid_core_quads': len(core_quads),
        'cgrid_core_polys': len(polys),
        'cgrid_gap_stations_added': added,
        'cgrid_cap_sj': min(cap_scores), 'cgrid_layer_sj': min(layer_scores),
        'cgrid_core_sj': core_sj,
        'cgrid_guides': kept_guides, 'cgrid_nose_guides': len(noses),
        'cgrid_wake_guides': kept_guides,
        **bl_metrics,
        **shape_metrics,
    }
    if p.channel_size_mm:
        metrics['channel_size_bands'] = int(getattr(p, 'channel_size_bands', len(bands)))
    if polys:
        metrics.update(quality.polygon_summary(xy, polys))
    return xy, quads, tris, polys, boundary, metrics


def core_sicn(xy, tris):
    # quality.tri_sicn is normalised so an equilateral triangle is 1.0.
    return float(quality.tri_sicn(xy, tris).min())


def _cell_edges(*groups):
    return np.vstack([np.stack((cells, np.roll(cells, -1, axis=1)), axis=-1).reshape(-1, 2)
                      for cells in groups])


def _polygon_edges(polys):
    if not len(polys):
        return np.zeros((0, 2), dtype=int)
    return np.vstack([np.stack((np.asarray(poly, dtype=int),
                                np.roll(np.asarray(poly, dtype=int), -1)), axis=-1)
                      for poly in polys])


def _check_connectivity(quads, tris, boundary, polys=()):
    edges = _cell_edges(quads, tris)
    if len(polys):
        # _polygon_edges already returns (M, 2) edge pairs; do not run it through
        # _cell_edges, which would turn each pair into both directed edges.
        edges = np.vstack((edges, _polygon_edges(polys)))
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    declared = np.sort(np.array([edge for group in boundary.values() for edge in group]), axis=1)
    declared = declared[np.lexsort((declared[:, 1], declared[:, 0]))]
    if np.any(counts > 2) or not np.array_equal(unique[counts == 1], declared):
        raise RuntimeError('C-grid has an unstitched or nonmanifold edge; no mesh was written')
