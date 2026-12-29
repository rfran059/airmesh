"""Fluent MSH 2.2 / Gmsh MSH 4.2 (polytopes) ASCII: write a mesh with named zones,
read one back, verify it.

The gmsh path uses :func:`write_from_gmsh` (physical groups -> zone names).  The
structured topology builds its grid analytically and uses :func:`write_msh22`
directly, so both deliver the same Fluent-facing contract:

``inlet`` · ``outlet`` · ``top`` · ``bottom`` · ``airfoil_N_wall`` · ``fluid``

A polygonal core (convex 3-8 sided cells) needs MSH 4.2 because MSH 2.2 has no
element type for polygons: :func:`write_msh42` builds a discrete Gmsh 5.0 model
with quad/tri element blocks plus a ``$Polytopes`` block (element type 34).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MSH_VERSION = "2.2"
MSH42_VERSION = "4.2"
CELL_ZONE = "fluid"
FAR_ZONES = ("inlet", "outlet", "top", "bottom")


# --------------------------------------------------------------------------
# write
# --------------------------------------------------------------------------
def _validate_mesh(xy: np.ndarray, quads: np.ndarray, tris: np.ndarray,
                   polys, boundary: dict, label: str) -> None:
    """Shared structural validation for both MSH writers.

    Checks every cell/boundary node index is in range, cells do not repeat a
    node, and polygon vertex counts are 3..8.  ``label`` prefixes the error
    (e.g. ``MSH 4.2``) so existing format-specific messages stay stable.
    """
    n_nodes = len(xy)
    all_cells = [list(cell) for cell in quads] + [list(cell) for cell in tris] \
        + [list(poly) for poly in polys]
    for cell in all_cells:
        if any(int(i) < 0 or int(i) >= n_nodes for i in cell):
            raise ValueError(f"{label} export: cell {cell} references a node "
                             f"outside 0..{n_nodes - 1}")
        if len(set(int(i) for i in cell)) != len(cell):
            raise ValueError(f"{label} export: cell {cell} repeats a node")
    for poly in polys:
        if not 3 <= len(poly) <= 8:
            raise ValueError(f"{label} export: polygon has {len(poly)} vertices, "
                             "expected 3..8")
    for name, edges in boundary.items():
        for a, b in edges:
            if not (0 <= int(a) < n_nodes and 0 <= int(b) < n_nodes):
                raise ValueError(f"{label} export: boundary edge ({a}, {b}) of zone "
                                 f"{name!r} references a node outside 0..{n_nodes - 1}")


def write_msh22(path: str | Path, xy: np.ndarray, quads=None, tris=None,
                boundary: dict[str, list[tuple[int, int]]] | None = None,
                cell_zone: str = CELL_ZONE) -> Path:
    """Write an all-quad / quad+tri 2D mesh as MSH 2.2 ASCII.

    ``boundary`` maps a zone name to a list of ``(node_i, node_j)`` edges; the
    cells go into one zone called ``cell_zone``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xy = np.asarray(xy, dtype=float)[:, :2]
    quads = (np.zeros((0, 4), dtype=int) if quads is None
             else np.asarray(quads, dtype=int).reshape(-1, 4))
    tris = (np.zeros((0, 3), dtype=int) if tris is None
            else np.asarray(tris, dtype=int).reshape(-1, 3))
    boundary = boundary or {}
    _validate_mesh(xy, quads, tris, (), boundary, "MSH 2.2")

    names = list(boundary)
    tags = {n: i + 1 for i, n in enumerate(names)}
    cell_tag = len(names) + 1

    lines = ["$MeshFormat", f"{MSH_VERSION} 0 8", "$EndMeshFormat"]
    if names or cell_zone:
        lines.append("$PhysicalNames")
        lines.append(str(len(names) + 1))
        for n in names:
            lines.append(f'1 {tags[n]} "{n}"')
        lines.append(f'2 {cell_tag} "{cell_zone}"')
        lines.append("$EndPhysicalNames")

    lines.append("$Nodes")
    lines.append(str(len(xy)))
    lines += [f"{i + 1} {x:.10g} {y:.10g} 0" for i, (x, y) in enumerate(xy)]
    lines.append("$EndNodes")

    lines.append("$Elements")
    body: list[str] = []
    eid = 1
    for n in names:
        for a, b in boundary[n]:
            body.append(f"{eid} 1 2 {tags[n]} {tags[n]} {a + 1} {b + 1}")
            eid += 1
    for q in quads:
        body.append(f"{eid} 3 2 {cell_tag} {cell_tag} " + " ".join(str(int(i) + 1) for i in q))
        eid += 1
    for t in tris:
        body.append(f"{eid} 2 2 {cell_tag} {cell_tag} " + " ".join(str(int(i) + 1) for i in t))
        eid += 1
    lines.append(str(len(body)))
    lines += body
    lines.append("$EndElements")

    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def _model_name(gmsh) -> str:
    """A model name that does not collide with one already open in the session."""
    base = "airmesh_polytopes"
    existing = set(gmsh.model.list())
    name, k = base, 1
    while name in existing:
        name = f"{base}_{k}"
        k += 1
    return name


def write_msh42(path: str | Path, xy: np.ndarray, quads=None, tris=None, polys=None,
                boundary: dict[str, list[tuple[int, int]]] | None = None,
                cell_zone: str = CELL_ZONE) -> Path:
    """Write a quad / triangle / convex-polygon 2D mesh as Gmsh MSH 4.2 ASCII.

    ``polys`` is a list of node-index tuples (CCW, 3..8 vertices); they become
    Gmsh 5.0 polygon elements (type 34) through ``addPolygons``, so the mesh
    carries a ``$Polytopes`` block and reopens in Gmsh with ``getPolygons``.
    Quads (type 3) and triangles (type 2) stay regular element blocks.  Every
    boundary zone gets its own discrete 1D entity holding its line elements
    (type 1); the cells go into one discrete 2D surface named ``cell_zone``; the
    physical groups carry the zone names.

    Safe in either Gmsh state: if Gmsh is not initialized it is initialized and
    finalized here; if it already is, a fresh model is added, left open as the
    current model, and the file-writing options are restored afterwards.
    """
    import gmsh

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xy = np.asarray(xy, dtype=float)[:, :2]
    n_nodes = len(xy)
    quads = (np.zeros((0, 4), dtype=int) if quads is None
             else np.asarray(quads, dtype=int).reshape(-1, 4))
    tris = (np.zeros((0, 3), dtype=int) if tris is None
            else np.asarray(tris, dtype=int).reshape(-1, 3))
    polys = [] if polys is None else [tuple(int(i) for i in poly) for poly in polys]
    boundary = boundary or {}
    _validate_mesh(xy, quads, tris, polys, boundary, "MSH 4.2")

    names = [name for name, edges in boundary.items() if len(edges)]
    zone_tags = {name: i + 1 for i, name in enumerate(names)}
    cell_tag = len(names) + 1

    node_tags = np.arange(1, n_nodes + 1, dtype=np.int64)
    coords = np.column_stack([xy, np.zeros(n_nodes)]).ravel()
    # Element tags are global in a Gmsh mesh: a 1D element tag and a cell tag
    # that collide make the 4.2 reader drop the cell block. Number the boundary
    # lines first, then the cells, in one sequence.
    next_tag = 1

    owned = not gmsh.isInitialized()
    saved: dict[str, float] = {}
    if owned:
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
    else:
        for key in ("Mesh.MshFileVersion", "Mesh.Binary", "Mesh.SaveAll"):
            saved[key] = gmsh.option.getNumber(key)
    try:
        gmsh.model.add(_model_name(gmsh))

        # One discrete 1D entity per boundary zone, holding its line elements.
        for name in names:
            edges = [(int(a), int(b)) for a, b in boundary[name]]
            curve = gmsh.model.addDiscreteEntity(1)
            used = sorted({i for edge in edges for i in edge})
            used_coords = np.array([coords[3 * i: 3 * i + 3] for i in used]).ravel()
            gmsh.model.mesh.addNodes(1, curve, [int(node_tags[i]) for i in used],
                                     used_coords.tolist())
            node_flat = [int(node_tags[v]) for edge in edges for v in edge]
            line_tags = list(range(next_tag, next_tag + len(edges)))
            next_tag += len(edges)
            gmsh.model.mesh.addElementsByType(curve, 1, line_tags, node_flat)
            gmsh.model.addPhysicalGroup(1, [curve], zone_tags[name], name)

        # One discrete 2D surface: quads/tris via addElements, polygons via addPolygons.
        surface = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, surface, node_tags.tolist(), coords.tolist())
        element_types: list[int] = []
        element_tags: list[list[int]] = []
        element_nodes: list[list[int]] = []
        for etype, cells in ((3, quads), (2, tris)):
            if len(cells):
                tags = list(range(next_tag, next_tag + len(cells)))
                element_types.append(etype)
                element_tags.append(tags)
                element_nodes.append((np.asarray(cells, dtype=np.int64) + 1).ravel().tolist())
                next_tag += len(cells)
        if element_types:
            gmsh.model.mesh.addElements(2, surface, element_types, element_tags,
                                        element_nodes)
        if polys:
            poly_tags = list(range(next_tag, next_tag + len(polys)))
            poly_nodes = [int(node_tags[i]) for poly in polys for i in poly]
            gmsh.model.mesh.addPolygons(surface, poly_tags, poly_nodes,
                                        [len(poly) for poly in polys])
        gmsh.model.addPhysicalGroup(2, [surface], cell_tag, cell_zone)

        gmsh.option.setNumber("Mesh.MshFileVersion", float(MSH42_VERSION))
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.option.setNumber("Mesh.SaveAll", 0)
        gmsh.write(str(path))
    finally:
        if owned:
            gmsh.finalize()
        else:
            for key, value in saved.items():
                gmsh.option.setNumber(key, value)
    return path


def write_from_gmsh(gmsh, path: str | Path, version: str = MSH_VERSION) -> Path:
    """Write the mesh currently in the gmsh session (physical groups = zones)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gmsh.option.setNumber("Mesh.MshFileVersion", float(version))
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.option.setNumber("Mesh.SaveAll", 0)
    gmsh.write(str(path))
    return path


# --------------------------------------------------------------------------
# read / verify
# --------------------------------------------------------------------------
def read_msh22(path: str | Path) -> dict:
    """Parse MSH 2.2 ASCII: node count, cell counts and elements per zone.

    Physical groups are keyed by ``(dim, tag)``: a 1D boundary tag and a 2D cell
    tag share one tag space, so a name lookup by tag alone counted a boundary
    line into the fluid zone (and a cell tag into a wall).
    """
    text = Path(path).read_text(encoding="ascii", errors="replace").splitlines()
    zone_names: dict[tuple[int, int], str] = {}
    cells = {1: 0, 2: 0, 3: 0}
    per_zone: dict[str, int] = {}
    zone_dims: dict[str, set[int]] = {}
    boundary: dict[str, int] = {}
    n_nodes = 0
    i = 0
    element_type_dim = {1: 1, 2: 2, 3: 2, 15: 0}
    while i < len(text):
        row = text[i].strip()
        if row == "$PhysicalNames":
            n = int(text[i + 1])
            for line in text[i + 2: i + 2 + n]:
                dim, tag, name = line.split(maxsplit=2)
                zone_names[(int(dim), int(tag))] = name.strip().strip('"')
            i += 2 + n
            continue
        if row == "$Nodes":
            n_nodes = int(text[i + 1])
        elif row == "$Elements":
            n = int(text[i + 1])
            for line in text[i + 2: i + 2 + n]:
                parts = line.split()
                etype = int(parts[1])
                ntags = int(parts[2])
                ptag = int(parts[3]) if ntags else 0
                dim = element_type_dim.get(etype, 2)
                cells[etype] = cells.get(etype, 0) + 1
                name = zone_names.get((dim, ptag), f"tag{ptag}")
                per_zone[name] = per_zone.get(name, 0) + 1
                zone_dims.setdefault(name, set()).add(dim)
                if etype == 1:                       # a line element is a boundary
                    boundary[name] = boundary.get(name, 0) + 1
            i += 2 + n
            continue
        i += 1
    return {"nodes": n_nodes, "quads": cells.get(3, 0), "triangles": cells.get(2, 0),
            "polygons": 0, "lines": cells.get(1, 0), "zones": per_zone,
            "zone_dims": zone_dims, "boundary": boundary,
            "zone_names": list(zone_names.values())}


def _entities42(text: list[str], start: int) -> dict[tuple[int, int], list[int]]:
    """``(dim, entity_tag) -> physical group tags`` from an MSH 4.2 ``$Entities``.

    ``start`` is the index of the ``$Entities`` line; the counts line follows it,
    then one line per point, curve, surface and volume.
    """
    counts = [int(v) for v in text[start + 1].split()]
    row = start + 2
    entities: dict[tuple[int, int], list[int]] = {}
    for dim, count in enumerate(counts[:4]):
        for _ in range(count):
            tokens = text[row].split()
            row += 1
            tag = int(tokens[0])
            # points carry tag x y z nphys ...; higher dims add a 6-value bbox.
            offset = 4 if dim == 0 else 7
            nphys = int(tokens[offset])
            phys = [int(v) for v in tokens[offset + 1: offset + 1 + nphys]]
            entities[(dim, tag)] = phys
    return entities


def read_msh42(path: str | Path) -> dict:
    """Parse MSH 4.2 ASCII: nodes, cells (quads/tris/polygons), lines and zones.

    Polygons (element type 34) live in the ``$Polytopes`` block, whose block
    header is ``entityDim entityTag elementType numElements``; the element and
    sub-simplex payload lines follow and are only counted, not decoded.  The
    returned keys mirror :func:`read_msh22` (plus ``polygons`` and the same
    per-zone records computed from the entity -> physical-group map).
    """
    text = Path(path).read_text(encoding="ascii", errors="replace").splitlines()
    zone_names: dict[tuple[int, int], str] = {}
    entities: dict[tuple[int, int], list[int]] = {}
    cells: dict[int, int] = {}
    per_zone: dict[str, int] = {}
    zone_dims: dict[str, set[int]] = {}
    boundary: dict[str, int] = {}
    n_nodes = 0
    i = 0
    while i < len(text):
        row = text[i].strip()
        if row == "$PhysicalNames":
            n = int(text[i + 1])
            for line in text[i + 2: i + 2 + n]:
                dim, tag, name = line.split(maxsplit=2)
                zone_names[(int(dim), int(tag))] = name.strip().strip('"')
            i += 2 + n
            continue
        if row == "$Entities":
            entities = _entities42(text, i)
            while i < len(text) and text[i].strip() != "$EndEntities":
                i += 1
            continue
        if row == "$Nodes":
            # Header: numEntityBlocks numNodes minTag maxTag, where numNodes counts
            # the entries across all entity blocks; a node shared by blocks is
            # written once per block, so count unique tags.
            tokens = text[i + 1].split()
            n_blocks = int(tokens[0]) if tokens else 0
            j = i + 2
            tags: set[int] = set()
            for _ in range(n_blocks):
                block = text[j].split()
                block_nodes = int(block[3])
                j += 1
                for line in text[j: j + block_nodes]:
                    tags.add(int(line.split()[0]))
                j += 2 * block_nodes          # one tag line + one "x y z" line per node
            n_nodes = len(tags)
            while j < len(text) and text[j].strip() != "$EndNodes":
                j += 1
            i = j + 1
            continue

        def record(dim: int, tag: int, etype: int, count: int) -> None:
            cells[etype] = cells.get(etype, 0) + count
            for ptag in entities.get((dim, tag)) or [tag]:
                name = zone_names.get((dim, ptag), f"tag{ptag}")
                per_zone[name] = per_zone.get(name, 0) + count
                zone_dims.setdefault(name, set()).add(dim)
                if etype == 1:                   # a line element is a boundary
                    boundary[name] = boundary.get(name, 0) + count

        if row == "$Elements":
            n_blocks = int(text[i + 1].split()[0])
            j = i + 2
            for _ in range(n_blocks):
                dim, tag, etype, count = (int(v) for v in text[j].split()[:4])
                j += 1 + count            # one line per element in ASCII
                record(dim, tag, etype, count)
            while j < len(text) and text[j].strip() != "$EndElements":
                j += 1
            i = j + 1
            continue
        if row == "$Polytopes":
            # header: numEntityBlocks numPolytopes minTag maxTag
            j = i + 2
            while j < len(text) and text[j].strip() != "$EndPolytopes":
                tokens = text[j].split()
                if len(tokens) == 4 and tokens[2] == "34":
                    record(int(tokens[0]), int(tokens[1]), 34, int(tokens[3]))
                j += 1
            i = j + 1
            continue
        i += 1
    return {"nodes": n_nodes, "quads": cells.get(3, 0), "triangles": cells.get(2, 0),
            "polygons": cells.get(34, 0), "lines": cells.get(1, 0),
            "zones": per_zone, "zone_dims": zone_dims, "boundary": boundary,
            "zone_names": list(zone_names.values())}


def msh_format_version(path: str | Path) -> str:
    """The version token of the file's ``$MeshFormat`` header (e.g. ``"2.2"``)."""
    text = Path(path).read_text(encoding="ascii", errors="replace").splitlines()
    for i, row in enumerate(text):
        if row.strip() == "$MeshFormat":
            tokens = text[i + 1].split() if i + 1 < len(text) else []
            return tokens[0] if tokens else ""
        if row.strip().startswith("$"):
            break
    return ""


def read_msh(path: str | Path) -> dict:
    """Read an MSH file, dispatching on its ``$MeshFormat`` version (2.2 / 4.2)."""
    version = msh_format_version(path)
    if version.startswith("4."):
        return read_msh42(path)
    return read_msh22(path)


def verify(path: str | Path, expect=FAR_ZONES + ("fluid",)) -> dict:
    """Check every expected zone exists, carries elements and has the right dim."""
    info = read_msh(path)
    expected_dim = {"fluid": 2}
    missing = []
    for z in expect:
        dim = expected_dim.get(z, 1)              # far-field / wall zones are 1D
        if info["zones"].get(z, 0) == 0 or dim not in info["zone_dims"].get(z, set()):
            missing.append(z)
    return {"ok": not missing, "missing": missing, **info}

