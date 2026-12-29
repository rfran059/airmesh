"""Coordinate-only placement preview as responsive SVG.

Draws exactly what :mod:`airmesh.placement` will hand the mesher — chord scaling,
AoA, offsets, relative stacking, global stack AoA — plus the far-field box from
the same bounds rule as :func:`airmesh.mesher.build`, without gmsh and without
building a mesh. Pure string/number generation: no pyplot, no temp files, safe to
call from FastAPI's threadpool.

An optional *outline* contour is placed independently from the origin. It is
drawn dashed and is never passed into placement, the domain calculation,
collision checks or meshing.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from . import io_airfoil as io

_RENDER_IDS = itertools.count(1)

BG = "var(--place-bg,#0d1117)"
PANEL = "var(--place-panel,#111820)"
FG = "var(--place-fg,#d7dee7)"
MUTED = "var(--place-muted,#8b98a8)"
GRID = "var(--place-grid,#26313d)"
DOMAIN = "var(--place-domain,#6e7681)"
ORIGIN = "var(--place-origin,#8b949e)"
OUTLINE = "var(--place-outline,#ff7bd5)"
ELEMENT_COLORS = tuple(f"var(--place-el{i},{color})" for i, color in enumerate(
    ("#58a6ff", "#3fb950", "#e3b341", "#bc8cff", "#ff9f43"), 1))


def _mean_camber(foil: io.Airfoil) -> np.ndarray:
    """Interpolate both sides at common chord stations, in the input frame."""
    first, second = foil.full_split()
    le = foil.le
    chord = foil.te_mid - le
    length = float(np.linalg.norm(chord))
    along = chord / length
    normal = np.array([-along[1], along[0]])
    stations = np.linspace(0, length, 201)
    def interpolate(side):
        xy = side - le
        x, y = xy @ along, xy @ normal
        order = np.argsort(x, kind="stable")
        return np.interp(stations, x[order], y[order])
    mid = (interpolate(first) + interpolate(second)) / 2
    points = le + stations[:, None] * along + mid[:, None] * normal
    points[0], points[-1] = le, le + chord
    return points


def outline_points(path: str | Path, *, chord_mm: float | None = None,
                   dx_mm: float = 0.0, dy_mm: float = 0.0,
                   aoa_deg: float = 0.0, mirror: bool | str | None = "auto",
                   camber: bool = False) -> np.ndarray:
    """Place the visual-only outline in global mm, independent of the stack.

    The contour is put with its leading edge at the origin, then scaled to
    ``chord_mm``, rotated about that origin and translated. Defaults (no chord,
    zero offsets/AoA) keep the outline at the origin in unit chord, which is
    exactly "same origin" in the UI.

    ``mirror`` follows the same rule as the meshed elements: ``"auto"`` flips a
    section drawn camber-up so the reference reads the same way the wing is
    actually mounted, ``True`` always flips, ``None``/``False`` keeps the file's
    own orientation. Without this the outline sat upright beside an inverted wing.
    """
    outline, line = reference_geometry(path, chord_mm=chord_mm, dx_mm=dx_mm,
                                       dy_mm=dy_mm, aoa_deg=aoa_deg, mirror=mirror)
    return line if camber else outline


def reference_geometry(path: str | Path, *, chord_mm: float | None = None,
                       dx_mm: float = 0, dy_mm: float = 0, aoa_deg: float = 0,
                       mirror: bool | str | None = "auto") -> tuple[np.ndarray, np.ndarray]:
    """Place the reference outline and its mean camber in the same frame."""
    from .placement import camber_sign, normalise_mirror

    foil = io.load(path)
    mirror = normalise_mirror(mirror)
    flip = mirror is True or (mirror == "auto" and camber_sign(foil) > 0)
    foil = foil.normalized()
    if chord_mm:
        foil = foil.scaled_to(float(chord_mm))
    a = np.deg2rad(aoa_deg)
    c, s = np.cos(a), np.sin(a)
    transform = np.diag([1, -1 if flip else 1]) @ np.array([[c, s], [-s, c]])
    offset = np.array([dx_mm, dy_mm])
    return foil.coords @ transform + offset, _mean_camber(foil) @ transform + offset


def domain_box(elements: list[np.ndarray], mesh: dict | None = None
               ) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of the far field, using the mesher's own rule."""
    mesh = mesh or {}
    main_chord = float(np.ptp(elements[0][:, 0])) or 1.0
    allp = np.vstack(elements)
    xmin, ymin = allp.min(axis=0)
    xmax, ymax = allp.max(axis=0)
    return (float(xmin - float(mesh.get("inlet_c", 2.0)) * main_chord),
            float(ymin - float(mesh.get("bottom_c", 2.0)) * main_chord),
            float(xmax + float(mesh.get("outlet_c", 4.0)) * main_chord),
            float(ymax + float(mesh.get("top_c", 2.0)) * main_chord))


def _ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / max(target, 1)
    mag = 10.0 ** np.floor(np.log10(raw))
    step = min((m * mag for m in (1, 2, 5, 10)), key=lambda s: abs(s - raw))
    first = np.ceil(lo / step) * step
    return [float(v) for v in np.arange(first, hi + step * 1e-6, step)]


def _label(v: float) -> str:
    return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"


def _panel(panel_id: str, ox: float, oy: float, w: float, h: float,
           lim: tuple[float, float, float, float],
           title: str, fs: float = 8.0) -> tuple[str, object, object]:
    """One framed axes group; returns (markup, project_x, project_y) in local coords.

    ``fs`` is the base text size in viewBox units (ticks/labels); the title
    scales with it. Narrow stacked renders pass a larger fs so glyphs stay
    legible after the CSS downscale to panel width.
    """
    x0, x1, y0, y1 = lim
    pad = 38.0
    span_x = max(x1 - x0, 1e-9)
    span_y = max(y1 - y0, 1e-9)
    s = min((w - 2 * pad) / span_x, (h - 2 * pad) / span_y)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def px(x: float) -> float:
        return pad + 0.5 * (w - 2 * pad) + (x - cx) * s

    def py(y: float) -> float:
        return pad + 0.5 * (h - 2 * pad) - (y - cy) * s

    out = [f'<g transform="translate({ox:.1f},{oy:.1f})">',
           f'<rect x="0" y="0" width="{w:.1f}" height="{h:.1f}" rx="6" '
           f'fill="{PANEL}" stroke="{GRID}"/>',
           f'<text x="12" y="18" fill="{FG}" font-size="{fs * 1.31:.1f}">{title}</text>']
    for v in _ticks(x0, x1):
        tx = px(v)
        out.append(f'<line x1="{tx:.1f}" y1="{h - pad:.1f}" x2="{tx:.1f}" '
                   f'y2="{h - pad + 4:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{tx:.1f}" y="{h - pad + 16:.1f}" fill="{MUTED}" '
                   f'font-size="{fs:.1f}" text-anchor="middle">{_label(v)}</text>')
    for v in _ticks(y0, y1):
        ty = py(v)
        out.append(f'<line x1="{pad - 4:.1f}" y1="{ty:.1f}" x2="{pad:.1f}" '
                   f'y2="{ty:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{pad - 7:.1f}" y="{ty + 3:.1f}" fill="{MUTED}" '
                   f'font-size="{fs:.1f}" text-anchor="end">{_label(v)}</text>')
    out.append(f'<text x="{w - 8:.1f}" y="{h - 6:.1f}" fill="{MUTED}" '
               f'font-size="{fs:.1f}" text-anchor="end">x [mm]</text>')
    out.append(f'<text x="12" y="32" fill="{MUTED}" font-size="{fs:.1f}">y [mm]</text>')
    out.append(f'<clipPath id="{panel_id}_clip"><rect x="{pad:.1f}" y="26" '
               f'width="{w - 2 * pad:.1f}" height="{h - pad - 30:.1f}"/></clipPath>')
    out.append(f'<g clip-path="url(#{panel_id}_clip)">')
    out.append(f'<line x1="{pad:.1f}" y1="{py(0):.1f}" x2="{w - pad:.1f}" '
               f'y2="{py(0):.1f}" stroke="{ORIGIN}" stroke-opacity="0.28"/>')
    out.append(f'<line x1="{px(0):.1f}" y1="26" x2="{px(0):.1f}" '
               f'y2="{h - pad:.1f}" stroke="{ORIGIN}" stroke-opacity="0.28"/>')
    out.extend(("</g>", "</g>"))
    return "\n".join(out), px, py


def _polyline(pts: np.ndarray, px, py, color: str, dash: str = "",
              sw: float = 1.4) -> str:
    pairs = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in pts)
    style = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<polyline points="{pairs}" fill="none" stroke="{color}" '
            f'stroke-width="{sw}" stroke-linejoin="round"{style}/>')


def svg(elements: list[np.ndarray], *, mesh: dict | None = None,
        outline: np.ndarray | None = None, width: int = 1120,
        height: int = 500, stacked: bool = False) -> tuple[str, dict]:
    """Return (svg_markup, meta). Responsive: viewBox + width=100%.

    ``stacked`` draws the two panels one above the other at panel width with
    larger type — the client selects it when the preview column is narrow,
    where side-by-side panels would shrink axis text below legibility.
    """
    shapes_from = list(elements)
    if outline is not None and len(outline):
        shapes_from = shapes_from + [np.asarray(outline, dtype=float)]
    if not shapes_from:
        raise ValueError("no elements to preview")
    if elements:
        box = domain_box(elements, mesh)      # (x0, y0, x1, y1)
    else:
        # Outline-only: the section is its own body, so the same far-field rule
        # applies with the outline's chord standing in for the main chord.
        ref = np.asarray(outline, dtype=float)
        box = domain_box([ref], mesh)
    # axes limits are (x0, x1, y0, y1): reorder explicitly. Treating the box as
    # (x0, x1, y0, y1) squeezed the full-domain panel and hid the contours.
    full = (box[0], box[2], box[1], box[3])

    allp = np.vstack(shapes_from)
    xmin, ymin = allp.min(axis=0)
    xmax, ymax = allp.max(axis=0)
    width_mm = max(float(xmax - xmin), 1.0)
    pad_x = .09 * width_mm
    pad_y = max(.09 * width_mm, .18 * float(ymax - ymin))
    zoom = (float(xmin - pad_x), float(xmax + pad_x), float(ymin - pad_y), float(ymax + pad_y))

    gap, left, right, top, bottom = 14.0, 8.0, 8.0, 26.0, 8.0
    if stacked:
        # One panel per row at full width; taller canvas, larger type.
        width = 760
        ph = 420.0
        height = int(top + 2 * ph + gap + bottom)
        pw = width - left - right
        p2_ox = left
        p2_oy = top + ph + gap
        fs = 11.0
        el_fs = 12.5
        head_fs = 15.0
    else:
        pw = (width - left - right - gap) / 2.0
        ph = height - top - bottom
        p2_ox = left + pw + gap
        p2_oy = top
        fs = 8.0
        el_fs = 9.0
        head_fs = 11.5

    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="100%" role="img" aria-label="placement preview">'
            f'<rect width="{width}" height="{height}" fill="{BG}"/>'
            f'<text x="{left}" y="16" fill="{FG}" font-size="{head_fs}">'
            f'placement preview · coordinates only, no mesh</text>')

    # Every render gets its own clip-path ids: a page can hold several previews
    # (reattached fragments, side-by-side comparisons), and duplicate SVG ids
    # make each clip resolve to whichever <clipPath> the browser saw first.
    token = next(_RENDER_IDS)
    full_id = f"p_full_{token}"
    zoom_id = f"p_zoom_{token}"
    p1, px1, py1 = _panel(full_id, left, top, pw, ph, full,
                          "full domain · axes in mm", fs=fs)
    p2, px2, py2 = _panel(zoom_id, p2_ox, p2_oy, pw, ph, zoom,
                          "stack region", fs=fs)

    # far-field rectangle, clipped to the full-domain panel's plot area
    x_a, x_b = sorted((px1(full[0]), px1(full[1])))
    y_a, y_b = sorted((py1(full[2]), py1(full[3])))
    shapes = [f'<rect x="{x_a:.1f}" y="{y_a:.1f}" width="{x_b - x_a:.1f}" '
              f'height="{y_b - y_a:.1f}" fill="none" stroke="{DOMAIN}" '
              f'stroke-dasharray="6 4"/>']
    for i, pts in enumerate(elements):
        color = ELEMENT_COLORS[i % len(ELEMENT_COLORS)]
        lead = pts[int(np.argmin(pts[:, 0]))]
        shapes.append(f'<g class="mesh-el" data-el="{i}">')
        shapes.append(_polyline(pts, px1, py1, color, sw=1.5))
        shapes.append(f'<circle cx="{px1(lead[0]):.1f}" cy="{py1(lead[1]):.1f}" '
                      f'r="2.6" fill="{color}"/>')
        shapes.append(f'<text x="{px1(lead[0]) + 5:.1f}" y="{py1(lead[1]) - 5:.1f}" '
                      f'fill="{color}" font-size="{el_fs}">E{i + 1}</text>')
        shapes.append("</g>")
    if outline is not None and len(outline):
        lead = outline[int(np.argmin(outline[:, 0]))]
        shapes.append('<g class="outline-el">')
        shapes.append(_polyline(outline, px1, py1, OUTLINE, dash="4 3", sw=1.2))
        shapes.append(f'<text x="{px1(lead[0]) + 5:.1f}" y="{py1(lead[1]) + 11:.1f}" '
                      f'fill="{OUTLINE}" font-size="{el_fs - 0.5:.1f}">outline (visual only)</text>')
        shapes.append("</g>")
    marker = f'<g clip-path="url(#{full_id}_clip)">'
    p1 = p1.replace(marker, marker + "\n" + "\n".join(shapes), 1)

    zshapes = []
    for i, pts in enumerate(elements):
        color = ELEMENT_COLORS[i % len(ELEMENT_COLORS)]
        lead = pts[int(np.argmin(pts[:, 0]))]
        zshapes.append(_polyline(pts, px2, py2, color, sw=1.5))
        zshapes.append(f'<circle cx="{px2(lead[0]):.1f}" cy="{py2(lead[1]):.1f}" '
                       f'r="2.6" fill="{color}"/>')
        zshapes.append(f'<text x="{px2(lead[0]) + 5:.1f}" y="{py2(lead[1]) - 5:.1f}" '
                       f'fill="{color}" font-size="{el_fs}">E{i + 1}</text>')
    if outline is not None and len(outline):
        zshapes.append(_polyline(outline, px2, py2, OUTLINE, dash="4 3", sw=1.2))
    marker2 = f'<g clip-path="url(#{zoom_id}_clip)">'
    p2 = p2.replace(marker2, marker2 + "\n" + "\n".join(zshapes), 1)

    meta = {
        "elements": len(elements),
        "outline": bool(outline is not None and len(outline)),
        "domain_mm": [round(box[0], 2), round(box[1], 2),
                      round(box[2], 2), round(box[3], 2)],
        "elements_meta": [
            {"chord_mm": round(float(np.ptp(p[:, 0])), 2),
             "x_mm": [round(float(p[:, 0].min()), 2), round(float(p[:, 0].max()), 2)],
             "y_mm": [round(float(p[:, 1].min()), 2), round(float(p[:, 1].max()), 2)]}
            for p in elements],
    }
    return head + p1 + p2 + "</svg>", meta
