"""Native Fluent ASCII output for 2D quadrilateral, triangular and polygonal cells."""
from pathlib import Path

import numpy as np

# Fluent cell element types (the file's per-cell type list): 1 = triangle,
# 3 = quadrilateral, 7 = polygon (Fluent 2026 R1 2D polyhedral cells; the faces
# of a polygon cell are still ordinary 2-node linear faces).
_TRI, _QUAD, _POLY = 1, 3, 7

from .presets import (BC_CODES as _BC, BOUNDARY_MODES, MODE_BC as _MODE_BC,
                      normalize_mode)

_STANDARD_BOUNDARY_ZONES = ('inlet', 'outlet', 'top', 'bottom')


def _is_wall_zone(zone: str) -> bool:
    return zone.startswith('airfoil') and zone.endswith('_wall')


def _validate_boundary_zones(boundary) -> None:
    """Reject unknown zone names before any file is written."""
    accepted = ', '.join((*_STANDARD_BOUNDARY_ZONES, 'airfoil_<N>_wall'))
    for zone in boundary:
        if zone in _STANDARD_BOUNDARY_ZONES or _is_wall_zone(zone):
            continue
        raise ValueError(
            f"Fluent export: unknown boundary zone {zone!r}; accepted names are "
            f"{accepted}")


def _type(zone, boundary_mode='free_air'):
    """Fluent BC pair for a zone name; every ``airfoil_N_wall`` is a wall."""
    if _is_wall_zone(zone):
        return 3, 'wall'
    if zone in ('top', 'bottom'):
        return _MODE_BC[boundary_mode][zone]
    if zone not in _BC:
        raise ValueError(
            f"Fluent export: unknown boundary zone {zone!r}; accepted names are "
            + ', '.join((*_STANDARD_BOUNDARY_ZONES, 'airfoil_<N>_wall')))
    return _BC[zone]


def write(path: Path, xy_mm, quads, boundary, tris=(), boundary_mode='free_air',
          polys=()) -> Path:
    """Write zone-labelled faces and cell adjacency, scaling mm to metres.

    Cells are counterclockwise and may be quads, triangles or convex polygons:
    a recombined hybrid core is mostly quads but not all of them, and refusing
    those meshes made the Fluent button fail with an "edge missing from the
    boundary zones" error that pointed at the exporter rather than at the
    topology. ``polys`` is a sequence of node-index tuples (3..8 vertices); a
    polygon cell is written with Fluent element type 7 and its faces are the
    same 2-node linear faces the quad and triangle cells use, so the face code
    below is shared by every cell kind. Fluent places c0 to the left of each
    directed 2D face; the cell across it is c1 (zero at an exterior face).

    All element types go into **one** mixed fluid section (element type 0 plus a
    per-cell type list), as Ansys documents for a zone containing more than one
    element type; two separate cell zones for the same fluid region were invalid.

    ``boundary_mode`` selects the top/bottom Fluent zone types: free_air
    (symmetry/symmetry, the historical default), ground_effect (symmetry top,
    wall bottom; set that wall moving at U in Fluent for a rolling road), or
    wind_tunnel (no-slip walls top/bottom).
    """
    path = Path(path)
    boundary_mode = normalize_mode(boundary_mode)
    _validate_boundary_zones(boundary)
    xy = np.asarray(xy_mm, dtype=float)
    quads = np.asarray(quads, dtype=int).reshape(-1, 4)
    tris = np.asarray(tris, dtype=int).reshape(-1, 3)
    polys = [tuple(int(i) for i in poly) for poly in polys]
    nodes = len(xy)
    cells = ([tuple(map(int, cell)) for cell in quads]
             + [tuple(map(int, cell)) for cell in tris] + polys)
    poly_start = len(quads) + len(tris)

    # --- connectivity and orientation, before any file is written -------------
    edge_occurrences: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for cell_id, cell in enumerate(cells, 1):
        if any(i < 0 or i >= nodes for i in cell):
            raise ValueError(f"Fluent export: cell {cell_id} references a node "
                             f"outside 0..{nodes - 1}")
        if len(set(cell)) != len(cell):
            raise ValueError(f"Fluent export: cell {cell_id} repeats a node")
        if cell_id > poly_start and not 3 <= len(cell) <= 8:
            raise ValueError(f"Fluent export: polygon cell {cell_id} has {len(cell)} "
                             "vertices, expected 3..8")
        p = xy[list(cell)]
        area2 = float(np.sum(p[:, 0] * np.roll(p[:, 1], -1)
                             - np.roll(p[:, 0], -1) * p[:, 1]))
        if not area2 > 0.0:
            raise ValueError(f"Fluent export: cell {cell_id} is not counter-clockwise "
                             "(negative or zero signed area)")
        for index, start in enumerate(cell):
            stop = cell[(index + 1) % len(cell)]
            key = (min(start, stop), max(start, stop))
            edge_occurrences.setdefault(key, []).append((start, stop, cell_id))
    for key, occurrences in edge_occurrences.items():
        if len(occurrences) > 2:
            p0 = xy[key[0]]
            raise ValueError(f"Fluent export: edge {key} is shared by "
                             f"{len(occurrences)} cells (non-manifold), near "
                             f"{np.round(p0, 2).tolist()} mm")

    # --- pair cell faces into interior faces ----------------------------------
    faces = {name: [] for name in boundary}
    faces.setdefault('interior', [])
    for occurrences in edge_occurrences.values():
        if len(occurrences) == 2:
            (i1, j1, c1), (i2, j2, c2) = occurrences
            if (i1, j1) != (j2, i2):
                raise ValueError('Fluent export found a face with inconsistent cell orientation')
            faces['interior'].append((i1 + 1, j1 + 1, c1, c2))

    # --- every declared boundary edge must be a real, singly-owned cell face ---
    declared: dict[tuple[int, int], str] = {}
    for zone, edges in boundary.items():
        for a, b in edges:
            a, b = int(a), int(b)
            if not (0 <= a < nodes and 0 <= b < nodes):
                raise ValueError(f"Fluent export: boundary edge ({a}, {b}) references a "
                                 f"node outside 0..{nodes - 1}")
            key = (min(a, b), max(a, b))
            if key in declared:
                raise ValueError(f"Fluent export: boundary edge {key} is declared twice")
            declared[key] = zone
            occurrences = edge_occurrences.get(key)
            if occurrences is None:
                raise ValueError('Fluent export found an invalid or duplicated boundary face')
            if len(occurrences) != 1:
                raise ValueError(f"Fluent export: boundary edge {key} is an interior "
                                 "(two-cell) face")
            i, j, c0 = occurrences[0]
            faces[zone].append((i + 1, j + 1, c0, 0))

    # --- no cell face may be left unowned -------------------------------------
    missing = [key for key in edge_occurrences if key not in declared
               and len(edge_occurrences[key]) == 1]
    if missing:
        sample = missing[0]
        p0 = xy[sample[0]]
        raise ValueError(f'Fluent export found {len(missing)} edge(s) missing from the boundary '
                         f'zones, first near {np.round(p0, 2).tolist()} mm')

    quads_n, tris_n, polys_n = len(quads), len(tris), len(polys)
    cell_count = quads_n + tris_n + polys_n
    face_count = sum(map(len, faces.values()))
    text = ['(0 "airmesh: 2D quads/triangles/polygons, coordinates in metres")', '(2 2)',
            f'(10 (0 1 {nodes:x} 0 2))', f'(12 (0 1 {cell_count:x} 0))',
            f'(13 (0 1 {face_count:x} 0))', f'(10 (1 1 {nodes:x} 1 2)(']
    text.extend(f'{x:.14g} {y:.14g}' for x, y in xy / 1000)
    text.append('))')
    if cell_count:
        # One mixed fluid zone: element type 0 followed by one type code per cell
        # (1 = triangle, 3 = quadrilateral, 7 = polygon).
        text.append(f'(12 (2 1 {cell_count:x} 1 0)(')
        text.extend(str(_QUAD if k < quads_n else _TRI if k < quads_n + tris_n else _POLY)
                    for k in range(cell_count))
        text.append('))')
    zone_records = ['(45 (2 fluid fluid)())']
    first = 1
    for tag, (zone, values) in enumerate(faces.items(), 3):
        if not values:
            continue
        bc, kind = _type(zone, boundary_mode)
        last = first + len(values) - 1
        text.append(f'(13 ({tag:x} {first:x} {last:x} {bc:x} 2)(')
        text.extend(f'{a:x} {b:x} {c0:x} {c1:x}' for a, b, c0, c1 in values)
        text.append('))')
        zone_records.append(f'(45 ({tag} {kind} {zone})())')
        first = last + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join((*text, *zone_records)) + '\n', encoding='ascii')
    return path
