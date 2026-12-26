"""Boundary valence repair on the triangular seed of the Hex–Penta dual."""
from collections import defaultdict

import numpy as np


def _edge(a, b):
    return (min(a, b), max(a, b))


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _triangle_metrics(positions):
    first = positions[:, 1]-positions[:, 0]
    second = positions[:, 2]-positions[:, 0]
    area = _cross(first, second)
    squared = np.square(np.roll(positions, -1, axis=1)-positions).sum(axis=(1, 2))
    return area, area/np.maximum(squared, 1e-28)


def _place_spoke(points, old_faces, new_faces, wall, spoke, c, d):
    """Choose an interior spoke position where the flipped patch stays valid."""
    old = points[spoke]
    ray = old-points[wall]
    chord = points[d]-points[c]
    depth_wall = float(_cross(chord, points[wall]-points[c]))
    depth_spoke = float(_cross(chord, old-points[c]))
    trials = [old]
    if depth_wall > depth_spoke:
        crossing = depth_wall/(depth_wall-depth_spoke)
        if 0 < crossing <= 1.65:
            trials.extend(points[wall] + (max(1., crossing)+extra)*ray
                          for extra in (.1, .2, .3, .4))
    before = _triangle_metrics(points[np.asarray(old_faces)])[0].sum()
    ids = np.asarray(new_faces)
    positions = points[ids]
    change = (ids == spoke)
    best = None
    for pos in trials:
        positions[change] = pos
        areas, scores = _triangle_metrics(positions)
        score = float(scores.min())
        # Check the entire moved star, including unchanged connections. The
        # oriented-area sum must match the same fixed patch perimeter.
        if score <= .005 or not np.isclose(areas.sum(), before, rtol=1e-10, atol=1e-12):
            continue
        if best is None or score > best[0]:
            best = score, pos.copy()
    return best


def repair(points, triangles, boundary_vertices, outer_vertices, preserve):
    """Replace excess wall spokes by interior diagonals before dualization.

    A wall vertex with three incident triangles produces a pentagon. Each
    successful flip removes one wall spoke and adds an edge between two
    interior vertices, changing no other wall degree. The dual still has one
    junction per triangle (three incident polygons), unlike collapsing a dual
    roof edge. If no legal flip exists, retain the original fan at that site.
    """
    edges = defaultdict(set)
    incident = defaultdict(set)

    def register(i, t, add):
        for a, b in zip(t, t[1:]+t[:1]):
            if add:
                edges[_edge(a, b)].add(i)
                incident[a].add(i)
            else:
                edges[_edge(a, b)].remove(i)
                incident[a].remove(i)

    for i, t in enumerate(triangles):
        register(i, t, True)
    points, triangles = points.copy(), list(triangles)
    for b in sorted(outer_vertices):
        while len(incident[b]) > 3:
            neighbors = {v for i in incident[b] for v in triangles[i]}
            best = None
            for a in sorted(neighbors - boundary_vertices):
                shared = edges[_edge(a, b)]
                if a < preserve or len(shared) != 2 or len(incident[a]) <= 4:
                    continue
                i, j = sorted(shared)
                u, v = triangles[i], triangles[j]
                c = next(k for k in u if k not in (a, b))
                d = next(k for k in v if k not in (a, b))
                if (c in boundary_vertices or d in boundary_vertices or
                        edges.get(_edge(c, d)) or max(len(incident[c]), len(incident[d])) >= 8):
                    continue
                if _cross(points[c]-points[b], points[d]-points[b]) < 0:
                    c, d = d, c
                before = (u, v)
                after = ((a, d, c), (b, c, d))
                rest = tuple(triangles[k] for k in sorted(incident[a]-shared))
                fit = _place_spoke(points, before+rest, after+rest, b, a, c, d)
                if fit and (best is None or fit[0] > best[0]):
                    best = fit[0], fit[1], a, i, j, before, after
            if best is None:
                break
            _, position, a, i, j, before, after = best
            points[a] = position
            for k, face in zip((i, j), before):
                register(k, face, False)
            for k, face in zip((i, j), after):
                triangles[k] = face
                register(k, face, True)
    return points, triangles
