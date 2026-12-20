"""Convert an existing airmesh .msh into Fluent's native 2D format, on demand.

Runs in its own process because ``gmsh.initialize()`` installs a SIGINT handler and
is only legal on the main thread. The mesh is read back from the exported file, so
the conversion never re-meshes and never needs the original coordinates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def read_msh(msh: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, list]]:
    """(xy_mm, quads, tris, {zone: [(a, b), ...]}) from an airmesh MSH 2.2 file."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.merge(str(msh))
        gmsh.model.mesh.createTopology()
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        tags = np.asarray(tags, dtype=int)
        xy = np.asarray(xyz, dtype=float).reshape(-1, 3)[:, :2]
        row = {int(tag): i for i, tag in enumerate(tags)}

        quads, tris = [], []
        for dim, tag in gmsh.model.getEntities(2):
            types, _, nodes = gmsh.model.mesh.getElements(dim, tag)
            for kind, block in zip(types, nodes):
                if kind == 3:
                    quads.append(np.array([row[int(v)] for v in np.asarray(block).ravel()],
                                          dtype=int).reshape(-1, 4))
                elif kind == 2:
                    tris.append(np.array([row[int(v)] for v in np.asarray(block).ravel()],
                                         dtype=int).reshape(-1, 3))
        if not quads and not tris:
            raise ValueError("no cells in this mesh")

        boundary: dict[str, list] = {}
        for name in [n for n in _physical_names(gmsh) if n]:
            for dim, tag in gmsh.model.getEntitiesForPhysicalName(name):
                if dim != 1:
                    continue
                _, _, nodes = gmsh.model.mesh.getElements(dim, tag)
                edges = np.array([row[int(v)] for v in np.asarray(nodes[0] if nodes else []).ravel()],
                                 dtype=int).reshape(-1, 2)
                boundary.setdefault(name, []).extend(map(tuple, edges.tolist()))
        return (xy, np.vstack(quads) if quads else np.empty((0, 4), int),
                np.vstack(tris) if tris else np.empty((0, 3), int), boundary)
    finally:
        gmsh.finalize()


def _physical_names(gmsh) -> list[str]:
    """Every named physical group, in either dimension."""
    groups = gmsh.model.getPhysicalGroups(-1)
    return [gmsh.model.getPhysicalName(dim, tag) for dim, tag in groups]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="convert an airmesh .msh to Fluent 2D")
    ap.add_argument("--msh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boundary-mode", choices=("free_air", "ground_effect", "wind_tunnel"),
                    default="free_air",
                    help="top/bottom boundary preset for the Fluent export")
    args = ap.parse_args(argv)

    from . import export_fluent

    xy, quads, tris, boundary = read_msh(args.msh)
    written = export_fluent.write(Path(args.out), xy, quads, boundary, tris,
                                  boundary_mode=args.boundary_mode)
    print(f"wrote {written} ({len(quads)} quads + {len(tris)} triangles, "
          f"{len(boundary)} zones)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
