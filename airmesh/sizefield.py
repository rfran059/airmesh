"""Background-size map.

Renders the size field the mesher is about to use, without meshing: the coarse
core, the inflation ramp and (optionally) the wake band. Its job is to make
"why is there a 30 mm cell next to my 0.16 mm stack" visible before a run.

The map is an approximation of gmsh's field composition, not a substitute for
it: gmsh blends fields with Min and grows sizes through Delaunay transitions
that this grid cannot reproduce. Treat it as a sanity check on *placement*.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BG = "#0d1117"
FG = "#d7dee7"
MUTED = "#8b98a8"


def _dist_to(points: np.ndarray, contours: list[np.ndarray], chunk: int = 20000) -> np.ndarray:
    """Distance from every grid point to the nearest contour node."""
    allc = np.vstack(contours)
    out = np.empty(len(points))
    for i in range(0, len(points), chunk):
        blk = points[i:i + chunk, None, :] - allc[None, :, :]
        out[i:i + chunk] = np.sqrt((blk ** 2).sum(axis=2)).min(axis=1)
    return out


def size_map(elements: list[np.ndarray], *, max_size_mm: float, dy1_mm: float,
             layers: int, growth: float, core_far_mult: float = 2.0,
             wake: bool = False, wake_width_c: float = 0.25,
             wake_length_c: float = 3.0, wake_ratio: float = 0.25,
             inlet_c: float = 2.0, outlet_c: float = 4.0,
             top_c: float = 2.0, bottom_c: float = 2.0,
             n: int = 420, channel_size_mm: float = 0.,
             channel_length_c: float = 1.) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    """Return (X, Y, size, extent) on an n x n grid over the domain."""
    return _map(elements, max_size_mm, dy1_mm, layers, growth, core_far_mult, wake,
                wake_width_c, wake_length_c, wake_ratio, inlet_c, outlet_c, top_c, bottom_c,
                n, channel_size_mm=channel_size_mm, channel_length_c=channel_length_c)


def _map(elements, max_size_mm, dy1_mm, layers, growth, core_far_mult, wake,
         wake_width_c, wake_length_c, wake_ratio, inlet_c, outlet_c, top_c, bottom_c, n,
         channel_size_mm=0., channel_length_c=1.):
    """Return (X, Y, size, extent) on an n x n grid over the domain."""
    allp = np.vstack(elements)
    xmin, ymin = allp.min(axis=0)
    xmax, ymax = allp.max(axis=0)
    chord = float(xmax - xmin) or 1.0
    x0, x1 = xmin - inlet_c * chord, xmax + outlet_c * chord
    y0, y1 = ymin - bottom_c * chord, ymax + top_c * chord

    gx = np.linspace(x0, x1, n)
    gy = np.linspace(y0, y1, n)
    X, Y = np.meshgrid(gx, gy)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    d = _dist_to(pts, elements).reshape(X.shape)

    total_bl = dy1_mm * (growth ** layers - 1) / (growth - 1)
    last_layer = dy1_mm * growth ** (layers - 1)
    far = max_size_mm
    if core_far_mult and core_far_mult > 0:
        far = min(max_size_mm, last_layer * core_far_mult)

    # inside the stack: geometric ramp; outside: the size the core resumes at
    t = np.clip(d / max(total_bl, 1e-9), 0.0, 1.0)
    size = dy1_mm * growth ** (t * (layers - 1))
    size = np.where(d > total_bl, np.minimum(max_size_mm, far), size)
    # gmsh lets the core grow back to max_size away from the wall
    blend = np.clip((d - total_bl) / max(core_far_mult * total_bl, 1e-9), 0.0, 1.0)
    size = size + (max_size_mm - size) * blend * (d > total_bl)

    if wake:
        for e in elements:
            te = 0.5 * (e[0] + e[-1])
            # closed TE => e[-1] - e[0] is zero; use LE->TE like the mesher does
            le = e[int(np.argmin(e[:, 0]))]
            dv = te - le
            nrm = float(np.hypot(dv[0], dv[1])) or 1.0
            ca, sa = dv / nrm
            u = (X - te[0]) * ca + (Y - te[1]) * sa
            v = -(X - te[0]) * sa + (Y - te[1]) * ca
            w = wake_width_c * chord * (1.0 + 0.10 * np.clip(u / chord, 0, None))
            band = (u > 0) & (u < wake_length_c * chord) & (np.abs(v) < w)
            size = np.where(band, np.minimum(size, max_size_mm * wake_ratio), size)

    if channel_size_mm and len(elements) > 1:
        from . import channel_size
        box = (x0, y0, x1, y1)
        bands = list(channel_size.corridors(elements, box, channel_length_c))
        inside = np.zeros(X.shape, bool)
        for band in bands:
            for xa, xb, lo, hi in zip(band.x, band.x[1:], band.low, band.high):
                inside |= (xa <= X) & (X <= xb) & (np.minimum(lo, hi) <= Y) & (Y <= np.maximum(lo, hi))
        if inside.any():
            # A hard cut at the corridor edge makes the first core cells after the exit an
            # order coarser than the corridor itself. Let the target grow away from the band
            # at the mesh growth rate: s = target * g**(d/s), solved by fixed-point iteration.
            from scipy import ndimage
            step = max(float(growth), 1.05)
            h = (float(gy[1] - gy[0]), float(gx[1] - gx[0]))
            dist = ndimage.distance_transform_edt(~inside, sampling=h)
            ramp = np.full(X.shape, float(channel_size_mm))
            for _ in range(14):
                ramp = channel_size_mm * step ** np.clip(dist / np.maximum(ramp, 1e-9), 0., 80.)
            size = np.minimum(size, ramp)

    return X, Y, size, (x0, x1, y0, y1)


def render(png_path: str | Path, elements: list[np.ndarray], **kw) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    px = kw.pop("size_px", (1120, 470))
    X, Y, size, ext = size_map(elements, **kw)

    fig, axes = plt.subplots(1, 2, figsize=(px[0] / 100, px[1] / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    norm = LogNorm(vmin=max(size.min(), 1e-4), vmax=size.max())

    # right panel: tight on the stack, where the sizing decisions actually bite
    allp = np.vstack(elements)
    xmin, ymin = allp.min(axis=0)
    xmax, ymax = allp.max(axis=0)
    pad = 0.6 * max(xmax - xmin, ymax - ymin)
    zoom = (xmin - pad, xmax + pad, ymin - pad, ymax + pad)

    for ax, (title, lim) in zip(axes, (("full domain", ext), ("stack region", zoom))):
        ax.set_facecolor(BG)
        im = ax.imshow(size, origin="lower", extent=ext, cmap="viridis", norm=norm,
                       interpolation="nearest", aspect="equal")
        for e in elements:
            ax.plot(e[:, 0], e[:, 1], color="#ff7b72", lw=1.2)
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_xlabel("x [mm]", color=MUTED)
        ax.set_ylabel("y [mm]", color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_title(title, color=FG, fontsize=10, loc="left")
        for s in ax.spines.values():
            s.set_color("#26313d")

    cb = fig.colorbar(im, ax=axes, pad=0.012, fraction=0.03)
    cb.set_label("element size [mm] · dark = fine", color=MUTED)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    fig.suptitle("size field (approximate) · coarse core, stack and wake",
                 color=FG, fontsize=11, x=0.01, ha="left")
    fig.savefig(png_path, facecolor=BG)
    plt.close(fig)
    return Path(png_path)
