"""Native Fluent ASCII output for the structured 2D all-quad mesh."""
from pathlib import Path

import numpy as np

# Fluent cell element types: 1 = triangle, 3 = quadrilateral (the file's last field).
_TRI, _QUAD = 1, 3

# (numeric face BC type, Fluent zone type string)
_BC = {'interior': (2, 'interior'), 'inlet': (10, 'velocity-inlet'),
       'outlet': (5, 'pressure-outlet'), 'top': (7, 'symmetry'),
       'bottom': (7, 'symmetry')}


def _type(zone):
    """Fluent BC pair for a zone name; every ``airfoil_N_wall`` is a wall."""
    if zone.startswith('airfoil') and zone.endswith('_wall'):
        return 3, 'wall'
    return _BC[zone]


def write(path: Path, xy_mm, quads, boundary, tris=()) -> Path:
    """Write zone-labelled faces and cell adjacency, scaling mm to metres.

    Cells are counterclockwise and may be quads or triangles: a recombined hybrid core is
    mostly quads but not all of them, and refusing those meshes made the Fluent button fail
    with an "edge missing from the boundary zones" error that pointed at the exporter rather
    than at the topology. Fluent places c0 to the left of each directed 2D face; the cell
    across it is c1 (zero at an exterior face).

    Both element types go into **one** mixed fluid section (element type 0 plus a
    per-cell type list), as Ansys documents for a zone containing more than one
    element type; two separate cell zones for the same fluid region were invalid.
    """
    xy = np.asarray(xy_mm, dtype=float)
    quads = np.asarray(quads, dtype=int).reshape(-1, 4)
    tris = np.asarray(tris, dtype=int).reshape(-1, 3)
    nodes = len(xy)
    cells = [tuple(map(int, cell)) for cell in quads] + [tuple(map(int, cell)) for cell in tris]

    # --- connectivity and orientation, before any file is written -------------
    edge_occurrences: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for cell_id, cell in enumerate(cells, 1):
        if any(i < 0 or i >= nodes for i in cell):
            raise ValueError(f"Fluent export: cell {cell_id} references a node "
                             f"outside 0..{nodes - 1}")
        if len(set(cell)) != len(cell):
            raise ValueError(f"Fluent export: cell {cell_id} repeats a node")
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

    quads_n, tris_n = len(quads), len(tris)
    cell_count = quads_n + tris_n
    face_count = sum(map(len, faces.values()))
    text = ['(0 "airmesh: 2D quads/triangles, coordinates in metres")', '(2 2)',
            f'(10 (0 1 {nodes:x} 0 2))', f'(12 (0 1 {cell_count:x} 0))',
            f'(13 (0 1 {face_count:x} 0))', f'(10 (1 1 {nodes:x} 1 2)(']
    text.extend(f'{x:.14g} {y:.14g}' for x, y in xy / 1000)
    text.append('))')
    if cell_count:
        # One mixed fluid zone: element type 0 followed by one type code per cell
        # (1 = triangle, 3 = quadrilateral).
        text.append(f'(12 (2 1 {cell_count:x} 1 0)(')
        text.extend(str(_QUAD if k < quads_n else _TRI) for k in range(cell_count))
        text.append('))')
    zone_records = ['(45 (2 fluid fluid)())']
    first = 1
    for tag, (zone, values) in enumerate(faces.items(), 3):
        if not values:
            continue
        bc, kind = _type(zone)
        last = first + len(values) - 1
        text.append(f'(13 ({tag:x} {first:x} {last:x} {bc:x} 2)(')
        text.extend(f'{a:x} {b:x} {c0:x} {c1:x}' for a, b, c0, c1 in values)
        text.append('))')
        zone_records.append(f'(45 ({tag} {kind} {zone})())')
        first = last + 1
    path.write_text('\n'.join((*text, *zone_records)) + '\n', encoding='ascii')
    return path
