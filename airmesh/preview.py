"""PNG rendering of generated meshes: full overview and a zoomed wall crop.

The crop is the point of the preview: it shows the boundary-layer stack, the
growth towards the core and the recombined cells where they meet.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

BG = "#0f1115"
FG = "#c9d1d9"
WALL = "#ff7b72"
CORE = "#58a6ff"


def _read(msh_path: str | Path):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(msh_path))
        types, tags, nodes = gmsh.model.mesh.getElements(2)
        conns, kinds = [], []
        for et, nd in zip(types, nodes):
            arr = np.asarray(nd, dtype=int)
            if et == 3:
                conns.append(arr.reshape(-1, 4))
                kinds.append(np.full(len(arr) // 4, 3))
            elif et == 2:
                conns.append(arr.reshape(-1, 3))
                kinds.append(np.full(len(arr) // 3, 2))
        ntags, xyz, _ = gmsh.model.mesh.getNodes()
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)[:, :2]
        # connectivity arrays hold NODE TAGS, not array positions: map tags -> rows
        lookup = np.full(int(max(ntags)) + 1 if len(ntags) else 1, -1, dtype=np.int64)
        lookup[np.asarray(ntags, dtype=np.int64)] = np.arange(len(ntags))
        pos_conns = [lookup[c] for c in conns]
        for c in pos_conns:
            if (c < 0).any():
                raise ValueError("mesh connectivity references unknown nodes")
        # Gmsh 5.0 MSH 4.2 polygon cells: type 34 blocks carry no per-cell node
        # count in getElements, so read each 2D surface with getPolygons.
        for _dim, tag in gmsh.model.getEntities(2):
            _ptags, pnodes, pcounts = gmsh.model.mesh.getPolygons(tag)
            counts = np.asarray(pcounts, dtype=np.int64)
            if not len(counts):
                continue
            nodes = np.asarray(pnodes, dtype=np.int64)
            cells = []
            for chunk in np.split(nodes, np.cumsum(counts)[:-1]):
                c = lookup[chunk]
                if (c < 0).any():
                    raise ValueError("mesh connectivity references unknown nodes")
                cells.append(c)
            pos_conns.append(cells)
            kinds.append(np.full(len(cells), 34))
        index = {int(t): i for i, t in enumerate(ntags)}

        walls = []
        wall_edges = []
        for dim, tag in gmsh.model.getPhysicalGroups(1):
            name = gmsh.model.getPhysicalName(dim, tag)
            if "wall" not in name:
                continue
            for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
                ent_nodes, _, _ = gmsh.model.mesh.getNodes(1, ent, includeBoundary=True)
                idx = [index[int(t)] for t in ent_nodes if int(t) in index]
                if idx:
                    walls.append(xyz[idx])
                # the meshed 1D boundary: many short segments, so a crop window
                # always contains wall to draw (contour nodes can be 5 mm apart)
                etypes, _, enodes = gmsh.model.mesh.getElements(1, ent)
                for et, nd in zip(etypes, enodes):
                    if et != 1:                       # 1 = 2-node line
                        continue
                    pairs = np.asarray(nd, dtype=np.int64).reshape(-1, 2)
                    wall_edges.append(xyz[lookup[pairs]])
        edges = np.concatenate(wall_edges) if wall_edges else np.empty((0, 2, 2))
        return pos_conns, kinds, xyz, walls, edges
    finally:
        gmsh.finalize()


def _edges(conn: np.ndarray, kind: int, xyz: np.ndarray) -> np.ndarray:
    if kind == 3:
        p = xyz[conn]
        return np.stack([p[:, [0, 1]], p[:, [1, 2]], p[:, [2, 3]], p[:, [3, 0]]], axis=1)
    p = xyz[conn]
    return np.stack([p[:, [0, 1]], p[:, [1, 2]], p[:, [2, 0]]], axis=1)


def _polygon_edges(conn: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Consecutive boundary edges around one polygon cell, closing the loop."""
    p = xyz[conn]
    return np.stack([p, np.roll(p, -1, axis=0)], axis=1)


def _centroids(conns, kinds, xyz: np.ndarray) -> np.ndarray:
    parts = []
    for conn, kind in zip(conns, kinds):
        if int(kind[0]) == 34:
            parts.append(np.array([xyz[c].mean(axis=0) for c in conn]))
        else:
            parts.append(xyz[conn].mean(axis=1))
    return np.vstack(parts) if parts else xyz[:1]


def _style(ax, title: str = "") -> None:
    fig = ax.figure
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.tick_params(colors=FG, labelsize=7)
    ax.set_aspect("equal")
    ax.set_title(title, color=FG, fontsize=8, loc="left")


def _draw_window(ax, conns, kinds, xyz, wall_edges, *, x_station, wall_y, half, height, title,
                 fluid_below: bool = False, symmetric: bool = False):
    """Draw the cells inside one window, wall anchored low in the frame."""
    x0, x1 = x_station - half, x_station + half
    # anchor the wall so the *fluid* side fills the frame (a lower-surface station
    # otherwise shows mostly the empty interior of the airfoil)
    if symmetric:                      # trailing edge: tip in the middle of the frame
        y0, y1 = wall_y - 0.5 * height, wall_y + 0.5 * height
    elif fluid_below:
        y0, y1 = wall_y - 0.78 * height, wall_y + 0.22 * height
    else:
        y0, y1 = wall_y - 0.22 * height, wall_y + 0.78 * height

    segs = []
    for conn, kind in zip(conns, kinds):
        k = int(kind[0])
        if k == 34:
            for cell in conn:
                cell_xyz = xyz[cell]
                lo = cell_xyz.min(axis=0)
                hi = cell_xyz.max(axis=0)
                if ((lo[0] < x1) & (hi[0] > x0)
                        & (lo[1] < y1) & (hi[1] > y0)):
                    segs.append(_polygon_edges(cell, xyz))
            continue
        p = xyz[conn]
        lo = p.min(axis=1)
        hi = p.max(axis=1)
        # intersection, not containment: a large core cell crossing the frame is drawn
        inside = ((lo[:, 0] < x1) & (hi[:, 0] > x0)
                  & (lo[:, 1] < y1) & (hi[:, 1] > y0))
        if inside.any():
            # _edges returns (n,4,2) for quads and (n,3,2) for tris: flatten first
            segs.append(_edges(conn[inside], k, xyz).reshape(-1, 2, 2))
    if segs:
        edges = np.concatenate(segs)
        ax.add_collection(LineCollection(edges, colors="#cfe3ff", linewidths=0.7, zorder=1))
    if len(wall_edges):
        seg = wall_edges
        keep = ((seg[:, :, 0].max(axis=1) > x0) & (seg[:, :, 0].min(axis=1) < x1)
                & (seg[:, :, 1].max(axis=1) > y0) & (seg[:, :, 1].min(axis=1) < y1))
        if keep.any():
            ax.add_collection(LineCollection(seg[keep], colors=WALL, linewidths=3.0, zorder=3))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("x [mm]", color=FG, fontsize=7)
    ax.set_ylabel("y [mm]", color=FG, fontsize=7)
    _style(ax, title)
    # _style asks for equal aspect; on a wide axes matplotlib would then widen the
    # y-range to match it and push the wall out of frame. The window is the contract.
    ax.set_aspect("auto")


def crop_png(msh_path: str | Path, out_png: str | Path, *, station: float = 0.25,
             window_c: float = 0.06, chord_mm: float = 240.5, le_x: float = 0.0,
             py_center: float | None = None, dy1_mm: float | None = None,
             total_mm: float | None = None, te: tuple[float, float] | None = None,
             size_px=(1200, 560)) -> Path:
    """Two-panel wall crop: the first cell rows, and the stack growing into the core.

    One window cannot show both: dy1 is typically 1/100th of the inflation stack, so
    a frame that resolves the first layer shows no growth and vice versa.
    """
    conns, kinds, xyz, walls, wall_edges = _read(msh_path)
    if not conns:
        raise ValueError("mesh has no 2D elements")

    x_station = le_x + station * chord_mm
    # at the trailing edge, frame the tip itself: both surfaces meet there, so a
    # one-sided anchor would show the airfoil interior on one of them
    te_mode = station >= 0.995
    if te_mode and te is not None:
        x_station, wall_y = te
    elif py_center is None and te_mode:
        tip = np.vstack([w[np.abs(w[:, 0] - (le_x + chord_mm)) < 0.01 * chord_mm] for w in walls]) \
            if walls else np.empty((0, 2))
        wall_y = float(tip[:, 1].mean()) if len(tip) else float(xyz[:, 1].mean())
    elif py_center is None:
        cands = []
        for w in walls:
            d = np.abs(w[:, 0] - x_station)
            if len(d) and d.min() < 0.02 * chord_mm:
                cands.append(w[int(np.argmin(d))])
        if cands:                     # the wall node nearest the station, on either surface
            wall_y = float(min(cands, key=lambda c: abs(float(c[0]) - x_station))[1])
        else:
            wall_y = float(xyz[:, 1].mean())
    else:
        wall_y = float(py_center)

    wide = window_c * chord_mm
    # Both panels follow the zoom slider: the left one keeps ~10 layers when that fits,
    # otherwise it shrinks with the window. A fixed tight window is what made every zoom
    # below ~6 % a no-op before.
    tight = min(2.5 * total_mm, 0.4 * wide) if total_mm else (0.30 * wide)
    tight = float(np.clip(tight, 0.0015 * chord_mm, wide))

    # Which side of the wall has fluid? Count cell centroids (quads AND triangles —
    # a tri-core mesh has no quads outside the layers) inside each candidate frame.
    cen = _centroids(conns, kinds, xyz) if conns else xyz[:1]
    near = cen[(np.abs(cen[:, 0] - x_station) < wide) & (np.abs(cen[:, 1] - wall_y) < wide)]
    up = int(((near[:, 1] - wall_y) > 0).sum())
    down = int(((near[:, 1] - wall_y) < 0).sum())
    fluid_below = down > up

    fig, axes = plt.subplots(1, 2, figsize=(size_px[0] / 100, size_px[1] / 100), dpi=100)
    _draw_window(axes[0], conns, kinds, xyz, wall_edges, x_station=x_station, wall_y=wall_y,
                 half=tight * 0.5, height=tight, fluid_below=fluid_below, symmetric=te_mode,
                 title=f"first rows · {tight:.3f} mm window")
    _draw_window(axes[1], conns, kinds, xyz, wall_edges, x_station=x_station, wall_y=wall_y,
                 half=wide * 0.5, height=wide, fluid_below=fluid_below, symmetric=te_mode,
                 title=f"stack + core · {wide:.2f} mm window")
    fig.suptitle(f"wall @ {station * 100:.0f}% chord", color=FG, fontsize=9, x=0.01, ha="left")
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.94))
    out_png = Path(out_png)
    fig.savefig(out_png, facecolor=BG)
    plt.close(fig)
    return out_png


def overview_png(msh_path: str | Path, out_png: str | Path, *,
                 size_px=(1000, 620)) -> Path:
    """Whole-domain view: cells plus walls, for orientation."""
    conns, kinds, xyz, walls, wall_edges = _read(msh_path)
    fig, ax = plt.subplots(figsize=(size_px[0] / 100, size_px[1] / 100), dpi=100)
    step = max(1, int(sum(len(c) for c in conns) / 60000))
    poly_segs = []
    for conn, kind in zip(conns, kinds):
        k = int(kind[0])
        if k == 34:
            for cell in conn[::step]:
                poly_segs.append(_polygon_edges(cell, xyz))
            continue
        e = _edges(conn[::step], k, xyz)
        ax.add_collection(LineCollection(e.reshape(-1, 2, 2), colors=CORE,
                                         linewidths=0.3, alpha=0.55))
    if poly_segs:
        ax.add_collection(LineCollection(np.concatenate(poly_segs), colors=CORE,
                                         linewidths=0.3, alpha=0.55))
    if len(wall_edges):
        ax.add_collection(LineCollection(wall_edges, colors=WALL, linewidths=1.1))
    ax.set_xlim(float(xyz[:, 0].min()), float(xyz[:, 0].max()))
    ax.set_ylim(float(xyz[:, 1].min()), float(xyz[:, 1].max()))
    ax.set_xlabel("x [mm]", color=FG, fontsize=7)
    ax.set_ylabel("y [mm]", color=FG, fontsize=7)
    _style(ax, "domain overview")
    fig.tight_layout(pad=0.4)
    out_png = Path(out_png)
    fig.savefig(out_png, facecolor=BG)
    plt.close(fig)
    return out_png
