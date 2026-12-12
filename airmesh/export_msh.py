"""Fluent MSH 2.2 ASCII: write a mesh with named zones, read one back, verify it.

The gmsh path uses :func:`write_from_gmsh` (physical groups -> zone names).  The
structured topology builds its grid analytically and uses :func:`write_msh22`
directly, so both deliver the same Fluent-facing contract:

``inlet`` · ``outlet`` · ``top`` · ``bottom`` · ``airfoil_N_wall`` · ``fluid``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MSH_VERSION = "2.2"
CELL_ZONE = "fluid"
FAR_ZONES = ("inlet", "outlet", "top", "bottom")


# --------------------------------------------------------------------------
# write
# --------------------------------------------------------------------------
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
    quads = np.zeros((0, 4), dtype=int) if quads is None else np.asarray(quads, dtype=int)
    tris = np.zeros((0, 3), dtype=int) if tris is None else np.asarray(tris, dtype=int)
    boundary = boundary or {}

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
            "lines": cells.get(1, 0), "zones": per_zone, "zone_dims": zone_dims,
            "boundary": boundary,
            "zone_names": list(zone_names.values())}


def verify(path: str | Path, expect=FAR_ZONES + ("fluid",)) -> dict:
    """Check every expected zone exists, carries elements and has the right dim."""
    info = read_msh22(path)
    expected_dim = {"fluid": 2}
    missing = []
    for z in expect:
        dim = expected_dim.get(z, 1)              # far-field / wall zones are 1D
        if info["zones"].get(z, 0) == 0 or dim not in info["zone_dims"].get(z, set()):
            missing.append(z)
    return {"ok": not missing, "missing": missing, **info}


def boundary_counts(path: str | Path) -> dict:
    """Elements per 1D boundary zone — the acceptance check for named zones."""
    info = read_msh22(path)
    return {name: count for name, count in info["zones"].items()
            if 1 in info["zone_dims"].get(name, set())}
