"""Mesh quality metrics and the hard gates.

The project gate is the **signed scaled Jacobian** (``sj``) of a quad, minimised
over its four corners, with a target of ``sj >= 0.6``.  Triangles are scored
with the scaled inverted condition number (``SICN``, 1.0 for an equilateral)
instead, and polygons (the polyhedral core) with the same corner-sine form as
``sj``: the smallest ``cross(next, prev) / (|next| |prev|)`` over all vertices,
which is ``sin(min interior angle)`` and stays positive only while the polygon
is convex and counter-clockwise.

Gate policy per topology (also reported verbatim in the UI and README):

``triangular``     C-grid layers and fan rings: layer/cap ``sj`` gates, plus the
                   triangular core's SICN and (when a recombined guide is
                   present) the core quad floor.
``quadrilateral``  the same layers, fan rings and recombined-core quad floor.
``polyhedral``     the same layers and fan rings, plus the polygonal core:
                   convex, ``min sj >= 0.20`` (about 11.5 degrees) and every
                   core polygon has 4 to 8 sides.
``hexagonal``      the same layer/fan and polygon gates as ``polyhedral``; the
                   core is the hexagon-dominant dual of the recombined quad core.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .topology import canonical as _canonical

SJ_GATE = 0.6           # spec target for quad cells
SJ_SHARE = 0.98         # share of quads that must reach SJ_GATE
SICN_GATE = 0.20        # tri cells (SICN: 1.0 = equilateral)
SJ_FLOOR = 0.20         # quad topology: worst-cell floor after BL termination at the TE
# Cusp cells of a radial fan span 4pi/sectors at the tip; 0.15 keeps 30+ sectors usable.
TIP_SJ_GATE = 0.15
TRI_SHARE_MAX = 0.002   # <=0.2% triangles tolerated in a quad mesh (BL termination)
ASPECT_WARN = 1000.0    # first-layer aspect ratio warning threshold (y+=1 cells are ~200)
POLY_MIN_SIDES = 4
POLY_MAX_SIDES = 8


@dataclass
class Gate:
    """One quality gate: a measured value against a limit."""

    name: str
    value: float | None
    limit: float
    ok: bool
    detail: str = ""

    def as_dict(self) -> dict:
        value = None
        if self.value is not None:
            try:
                f = float(self.value)
            except (TypeError, ValueError):
                f = float("nan")
            # NaN/inf are not valid JSON and cannot be compared to a limit; a
            # non-finite measurement is reported as "no value" (its gate already
            # fails on the numeric side).
            value = round(f, 4) if np.isfinite(f) else None
        try:
            lim = float(self.limit)
            limit = lim if np.isfinite(lim) else None
        except (TypeError, ValueError):
            limit = None
        return {"name": self.name, "value": value,
                "limit": limit, "ok": bool(self.ok), "detail": self.detail}


@dataclass
class QualityReport:
    metrics: dict
    gates: list[Gate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(g.ok for g in self.gates)

    def as_dict(self) -> dict:
        return {"passed": self.passed, "metrics": _rounded(self.metrics),
                "gates": [g.as_dict() for g in self.gates], "warnings": self.warnings}


def _rounded(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = None if not np.isfinite(v) else round(float(v), 4)
        else:
            out[k] = v
    return out


def _finite_or_none(value) -> float | None:
    """Numeric value or None: non-numeric and non-finite both mean 'no value'."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


# --------------------------------------------------------------------------
# element metrics
# --------------------------------------------------------------------------
def quad_sj(xy: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Signed scaled Jacobian, minimum over the four corners of each quad.

    ``1`` = unit square, ``0`` = degenerate, negative = inverted.  Corners must
    be ordered counter-clockwise.
    """
    if len(quads) == 0:
        return np.zeros(0)
    p = np.asarray(xy, dtype=float)[np.asarray(quads, dtype=int)]      # (n,4,2)
    prev = np.roll(p, 1, axis=1) - p                                   # to previous corner
    nxt = np.roll(p, -1, axis=1) - p                                   # to next corner
    cross = nxt[..., 0] * prev[..., 1] - nxt[..., 1] * prev[..., 0]
    den = np.linalg.norm(prev, axis=-1) * np.linalg.norm(nxt, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sj = np.where(den > 0, cross / den, -1.0)
    return sj.min(axis=1)


def tri_sicn(xy: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Signed scaled inverted condition number, 1.0 for an equilateral."""
    if len(tris) == 0:
        return np.zeros(0)
    p = np.asarray(xy, dtype=float)[np.asarray(tris, dtype=int)]
    a = p[:, 1] - p[:, 0]
    b = p[:, 2] - p[:, 1]
    c = p[:, 0] - p[:, 2]
    area2 = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])              # 2 * area
    sign = np.sign(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    den = (a * a).sum(1) + (b * b).sum(1) + (c * c).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        # Normalised so an equilateral triangle scores exactly 1.0:
        # 4*sqrt(3)*area / sum(edge^2) == 2*sqrt(3)*(2*area) / sum(edge^2).
        # (The old form divided by 2 twice and capped an equilateral at 0.5.)
        sicn = np.where(den > 0, 2.0 * np.sqrt(3.0) * area2 / den, 0.0)
    return sign * np.clip(sicn, 0.0, 1.0)


def quad_aspect(xy: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Longest edge over shortest edge of each quad."""
    if len(quads) == 0:
        return np.zeros(0)
    p = np.asarray(xy, dtype=float)[np.asarray(quads, dtype=int)]
    e = np.linalg.norm(np.roll(p, -1, axis=1) - p, axis=-1)            # (n,4) edge lengths
    lo = np.maximum(e.min(axis=1), 1e-300)
    return e.max(axis=1) / lo


def quad_min_angle(xy, quads) -> np.ndarray:
    """Smallest interior angle of each quad, in degrees."""
    quads = np.asarray(quads, dtype=int)
    if len(quads) == 0:
        return np.zeros(0)
    p = np.asarray(xy, dtype=float)[quads]
    out = []
    for i in range(4):
        v1 = p[:, i] - p[:, (i + 1) % 4]
        v2 = p[:, (i + 2) % 4] - p[:, (i + 1) % 4]
        n1 = np.linalg.norm(v1, axis=1)
        n2 = np.linalg.norm(v2, axis=1)
        den = n1 * n2
        with np.errstate(invalid="ignore", divide="ignore"):
            # A zero-length edge defines no angle at that corner: 0 degrees (a
            # degenerate corner), not the 90 degrees that 0/eps used to give.
            safe = np.where(den > 0, den, 1.0)
            cs = np.where(den > 0, (v1 * v2).sum(1) / safe, 0.0)
            ang = np.where(den > 0, np.degrees(np.arccos(np.clip(cs, -1.0, 1.0))), 0.0)
        out.append(ang)
    return np.stack(out, axis=1).min(axis=1)


# --------------------------------------------------------------------------
# polygon metrics
# --------------------------------------------------------------------------
def _poly_arrays(xy, polys):
    """List of (points, n) per polygon, in float arrays."""
    xy = np.asarray(xy, dtype=float)
    return [xy[np.asarray(poly, dtype=int)] for poly in polys]


def polygon_sj(xy, polys) -> np.ndarray:
    """Smallest corner sine of each polygon (positive iff convex CCW).

    ``sin(interior angle)`` at every vertex: 1.0 for a right angle, positive for
    every convex corner, 0 or negative when the polygon is degenerate, reflex or
    clockwise.  The minimum over vertices is the polygon's scaled Jacobian.
    """
    out = np.zeros(len(polys), dtype=float)
    for k, p in enumerate(_poly_arrays(xy, polys)):
        prev = np.roll(p, 1, axis=0) - p
        nxt = np.roll(p, -1, axis=0) - p
        cross = nxt[:, 0] * prev[:, 1] - nxt[:, 1] * prev[:, 0]
        den = np.linalg.norm(prev, axis=1) * np.linalg.norm(nxt, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            vals = np.where(den > 0, cross / den, -1.0)
        out[k] = float(vals.min()) if len(vals) else -1.0
    return out


def polygon_min_angle(xy, polys) -> np.ndarray:
    """Smallest interior angle of each polygon, in degrees."""
    out = np.zeros(len(polys), dtype=float)
    for k, p in enumerate(_poly_arrays(xy, polys)):
        if len(p) == 0:
            out[k] = 0.0
            continue
        prev = np.roll(p, 1, axis=0) - p
        nxt = np.roll(p, -1, axis=0) - p
        den = np.linalg.norm(prev, axis=1) * np.linalg.norm(nxt, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            safe = np.where(den > 0, den, 1.0)
            cs = np.where(den > 0, (prev * nxt).sum(1) / safe, 0.0)
            ang = np.where(den > 0, np.degrees(np.arccos(np.clip(cs, -1.0, 1.0))), 0.0)
        out[k] = float(ang.min())
    return out


def polygon_summary(xy, polys) -> dict:
    """Core-polygon summary under the cgrid_* names used in metrics/blocks."""
    if not len(polys):
        return {}
    sj = polygon_sj(xy, polys)
    ang = polygon_min_angle(xy, polys)
    sides = np.array([len(p) for p in polys], dtype=int)
    # Non-finite scores (NaN from a duplicated node, etc.) are not JSON-safe
    # and must not slip past a min() that ignores them: count them and score
    # them as a failing value.
    sj_bad = ~np.isfinite(sj)
    ang_bad = ~np.isfinite(ang)
    sj_clean = np.where(sj_bad, -1.0, sj)
    ang_clean = np.where(ang_bad, 0.0, ang)
    return {
        "cgrid_core_poly_sj": float(sj_clean.min()) if len(sj_clean) else None,
        "cgrid_core_poly_min_angle": float(ang_clean.min()) if len(ang_clean) else None,
        "cgrid_core_poly_sides_min": int(sides.min()),
        "cgrid_core_poly_sides_max": int(sides.max()),
        "cgrid_core_poly_outside": int(((sides < POLY_MIN_SIDES) | (sides > POLY_MAX_SIDES)).sum()),
        "cgrid_core_poly_nonfinite": int(sj_bad.sum() + ang_bad.sum()),
    }


def metrics(xy, quads, tris=None, polys=None) -> dict:
    """All quality numbers for one mesh, from its node/element arrays."""
    quads = np.zeros((0, 4), dtype=int) if quads is None else np.asarray(quads, dtype=int)
    tris = np.zeros((0, 3), dtype=int) if tris is None else np.asarray(tris, dtype=int)
    polys = list(polys or [])
    sj = quad_sj(xy, quads)
    # SICN is defined per cell; score quads by their two triangulations so a
    # pure-quad mesh still reports a value.  Real triangles are scored
    # separately: the split-quad value is a diagnostic, not a cell score, and
    # gating on it would report a triangle quality the mesh does not have.
    split = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3) if len(quads) else np.zeros((0, 3), int)
    sc_tri = tri_sicn(xy, tris)
    sc_split = tri_sicn(xy, split)
    sc = np.concatenate([sc_tri, sc_split])
    psj = polygon_sj(xy, polys) if polys else np.zeros(0)
    pside = np.array([len(p) for p in polys], dtype=int) if polys else np.zeros(0, int)
    pangle = polygon_min_angle(xy, polys) if polys else np.zeros(0)
    # Count every inverted cell once, and treat a non-finite score (NaN from a
    # degenerate/duplicated node) as a failure rather than letting the comparison
    # drop it.
    bad_quads = int((~np.isfinite(sj) | (sj <= 0)).sum())
    bad_tris = int((~np.isfinite(sc_tri) | (sc_tri <= 0)).sum())
    bad_polys = int((~np.isfinite(psj) | (psj <= 0)).sum())
    inv = bad_quads + bad_tris + bad_polys
    below = int((sj < SJ_GATE).sum())
    poly_hist = ({int(k): int((pside == k).sum()) for k in sorted(set(int(s) for s in pside))}
                 if len(pside) else {})
    m = {
        "nodes": int(len(xy)),
        "quads": int(len(quads)),
        "tris": int(len(tris)),
        "polys": int(len(polys)),
        "cells": int(len(quads) + len(tris) + len(polys)),
        "min_sj": float(sj.min()) if len(sj) else None,
        "mean_sj": float(sj.mean()) if len(sj) else None,
        "p01_sj": float(np.percentile(sj, 1)) if len(sj) else None,
        "min_sicn": float(sc.min()) if len(sc) else None,
        "min_tri_sicn": float(sc_tri.min()) if len(sc_tri) else None,
        "quads_below_sj_gate": below,
        "sj_share_ok": float(1.0 - below / len(sj)) if len(sj) else None,
        "inverted": inv,
        "aspect_max": float(quad_aspect(xy, quads).max()) if len(quads) else None,
        # The scaled Jacobian stays positive on a bow-tie-free but very thin or
        # re-entrant quad, so the gates can pass a mesh that still looks twisted at the
        # cusps. Report the worst interior angle and how many quads are below 15 deg,
        # which is the number that matches what the eye sees.
        "min_angle_deg": None,
        "quads_below_15deg": 0,
        "min_poly_sj": float(psj.min()) if len(psj) else None,
        "poly_min_angle_deg": float(pangle.min()) if len(pangle) else None,
        "polys_below_15deg": int((pangle < 15.0).sum()) if len(pangle) else 0,
        "poly_sides_min": int(pside.min()) if len(pside) else None,
        "poly_sides_max": int(pside.max()) if len(pside) else None,
        "poly_sides_hist": ({str(k): v for k, v in poly_hist.items()}
                            if len(pside) else None),
        "polys_outside_4_8": int(((pside < POLY_MIN_SIDES) | (pside > POLY_MAX_SIDES)).sum()),
        # Geometric cell-type census: polygon sides 4-8 fold into quad..octa;
        # true triangles are separate.  The UI shows this after every mesh.
        "cell_types": {
            "tri": int(len(tris)),
            "quad": int(len(quads) + poly_hist.get(4, 0)),
            "penta": int(poly_hist.get(5, 0)),
            "hex": int(poly_hist.get(6, 0)),
            "septa": int(poly_hist.get(7, 0)),
            "octa": int(poly_hist.get(8, 0)),
        },
    }
    if len(quads):
        ang = quad_min_angle(xy, quads)
        m["min_angle_deg"] = float(ang.min())
        m["quads_below_15deg"] = int((ang < 15.0).sum())
    # --- distribution, not just the worst number (item 15) -------------------
    edges = (0.0, 0.1, 0.3, 0.6, 0.85, 2.0)
    counts, _ = np.histogram(np.clip(sj, 0.0, 1.999), bins=edges) if len(sj) else ([0] * 5, None)
    m["sj_hist"] = [int(c) for c in counts]
    m["sj_edges"] = list(edges)
    if len(sj):
        bad = int(np.argmin(sj))
        quad = quads[bad]
        cx = float(xy[quad, 0].mean())
        cy = float(xy[quad, 1].mean())
        m["worst_cell"] = {"x": cx, "y": cy, "sj": float(sj[bad])}
    else:
        m["worst_cell"] = None
    return m


def _split_polygons(nodes, counts, index) -> list[np.ndarray]:
    nodes = [int(v) for v in np.asarray(nodes).ravel()]
    counts = [int(v) for v in np.asarray(counts).ravel()]
    missing = [v for v in nodes if v not in index]
    if missing:
        raise ValueError(
            f"gmsh model has {len(missing)} polygon node tag(s) absent from getNodes() "
            f"(first: {missing[0]}); cannot score the mesh without every node")
    out, pos = [], 0
    for n in counts:
        out.append(np.array([index[v] for v in nodes[pos:pos + n]], dtype=int))
        pos += n
    return out


def from_gmsh(gmsh, dim: int = 2) -> dict:
    """Metrics straight out of an open gmsh model."""
    types, tag_blocks, nodes = gmsh.model.mesh.getElements(dim)
    ntags, coords, _ = gmsh.model.mesh.getNodes()
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)[:, :2]
    index = {int(t): i for i, t in enumerate(ntags)}
    quad_blocks: list[np.ndarray] = []
    tri_blocks: list[np.ndarray] = []
    polys: list[np.ndarray] = []
    poly_tags: list[int] = []
    nodes_per = {3: 4, 2: 3}           # gmsh element type -> nodes per cell
    for block, (et, nd) in enumerate(zip(types, nodes)):
        et = int(et)
        if et == 34:
            continue                      # read with getPolygons below (variable node counts)
        # Fail closed: a node tag that getNodes() never returned means the report
        # would silently score a subset of the mesh (or an empty one) and report a
        # passing grade for cells it never saw.  Refuse the whole model instead.
        missing = [int(t) for t in nd if int(t) not in index]
        if missing:
            raise ValueError(
                f"gmsh model has {len(missing)} node tag(s) for element type {et} "
                f"absent from getNodes() (first: {missing[0]}); cannot score the "
                "mesh without every node — refusing to report a partial quality")
        idx = np.array([index[int(t)] for t in nd], dtype=int)
        if et not in nodes_per:
            if len(nd):
                # Unsupported 2D element block (e.g. quadratic types 8/9/10): scoring
                # only the supported subset and reporting a consistent total for it
                # would certify a mesh never fully measured. Refuse, fail closed.
                raise ValueError(
                    f"gmsh model contains element block of unsupported type {et} "
                    f"at dim={dim}; refusing a partial quality report")
            continue
        per = nodes_per[et]
        if len(nd) % per:
            raise ValueError(
                f"gmsh element block {block} (type {et}) has {len(nd)} node tag(s), "
                f"not a multiple of {per} nodes per cell")
        cells = len(nd) // per
        # The element-tag block must describe the same cells: a mismatch means
        # the node block and the tag list came from different entities and the
        # score would not belong to the tags/cells we report.
        if (tag_blocks is not None and block < len(tag_blocks)
                and tag_blocks[block] is not None):
            tags = np.asarray(tag_blocks[block]).ravel()
            if len(tags) != cells:
                raise ValueError(
                    f"gmsh element block {block} (type {et}) reports {len(tags)} "
                    f"element tag(s) for {cells} cell(s); refusing a mismatched "
                    "quality report")
        # getElements returns one block per entity: many surfaces means many
        # type-3 blocks.  Accumulate every block instead of overwriting.
        if et == 3:
            quad_blocks.append(idx.reshape(-1, 4))
        else:
            tri_blocks.append(idx.reshape(-1, 3))
    quads = (np.vstack(quad_blocks) if quad_blocks
             else np.zeros((0, 4), dtype=int))
    tris = (np.vstack(tri_blocks) if tri_blocks
            else np.zeros((0, 3), dtype=int))
    if dim == 2 and any(int(et) == 34 for et in types):
        ptag, pnodes, pcounts = gmsh.model.mesh.getPolygons(-1)
        polys = _split_polygons(pnodes, pcounts, index)
        poly_tags = [int(t) for t in np.asarray(ptag).ravel()]
        if len(poly_tags) != len(polys):
            raise ValueError(
                f"gmsh polygon block reports {len(poly_tags)} tag(s) for "
                f"{len(polys)} polygon(s); refusing a mismatched quality report")
    m = metrics(coords, quads, tris, polys)
    if polys:
        m["polygon_tags"] = poly_tags
    return m


# --------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------
def evaluate(m: dict, topology: str) -> QualityReport:
    """Apply the gate policy for ``topology`` to a metrics dict."""
    # Unknown / removed topology names are a caller error: canonical() raises so
    # a typo cannot silently fall through to the generic quad gates.
    mode = _canonical(topology)
    gates: list[Gate] = []
    warn: list[str] = []
    cells = int(m.get("quads") or 0) + int(m.get("tris") or 0) + int(m.get("polys") or 0)
    # An empty mesh has no inverted cells (vacuously) but must not pass: there is
    # nothing to certify.
    gates.append(Gate("mesh has cells", float(cells), 1.0, cells > 0,
                      "" if cells else "no elements were scored"))
    inv = int(m.get("inverted") or 0)
    gates.append(Gate("no inverted cells", float(inv), 0.0, inv == 0,
                      "" if inv == 0 else f"{inv} cells with sj/SICN <= 0"))

    quads = int(m.get("quads") or 0)
    if quads:
        sj_min = m.get("min_sj")
        share = m.get("sj_share_ok")
        below = int(m.get("quads_below_sj_gate") or 0)
        if mode in ("triangular", "quadrilateral", "polyhedral", "hexagonal", "hex_penta"):
            layer_sj = m.get("cgrid_layer_sj")
            cap_sj = m.get("cgrid_cap_sj")
            layer_val = _finite_or_none(layer_sj)
            cap_val = _finite_or_none(cap_sj)
            layer_ok = layer_val is not None and layer_val >= SJ_GATE
            cap_ok = cap_val is not None and cap_val >= TIP_SJ_GATE
            gates.append(Gate("layer and fan-ring min sj", layer_sj, SJ_GATE, layer_ok,
                              "" if layer_sj is not None else
                              "cgrid layer metric missing — cannot certify the layers"))
            gates.append(Gate("fan-tip min sj", cap_sj, TIP_SJ_GATE, cap_ok,
                              "Each cusp cell spans 4pi/sectors; fewer sectors give fatter, better tip cells."
                              + ("" if cap_sj is not None else
                                 " Fan-ring metric missing — cannot certify the tip.")))
            if mode in ("polyhedral", "hexagonal", "hex_penta"):
                core = m.get("cgrid_core_poly_sj")
                gates.append(Gate("core polygon min sj", core, SJ_FLOOR,
                                  core is not None and core >= SJ_FLOOR - 1e-9,
                                  "corner sine = sin(min interior angle); convex polygons stay positive"))
                outside = int(m.get("cgrid_core_poly_outside", m.get("polys_outside_4_8", 0)) or 0)
                gates.append(Gate("core polygons have 4-8 sides", float(outside), 0.0, outside == 0,
                                  "" if outside == 0 else f"{outside} polygon(s) outside 4-8 sides"))
                polys = int(m.get("polys") or 0)
                if polys:
                    below_p = int(m.get("polys_below_15deg") or 0)
                    if below_p:
                        warn.append(f"{below_p} core polygon(s) below 15 degrees "
                                    f"(worst {m.get('poly_min_angle_deg')})")
            else:
                core_sj = m.get("cgrid_core_sj")
                if core_sj is not None:
                    gates.append(Gate("core quad min sj", core_sj, SJ_FLOOR,
                                      core_sj >= SJ_FLOOR - 1e-9))
        else:
            gates.append(Gate(f"sj >= {SJ_GATE} for {SJ_SHARE:.0%} of quads",
                              share, SJ_SHARE, share is not None and share >= SJ_SHARE,
                              f"{below} of {quads} quads below {SJ_GATE}"))
            gates.append(Gate("worst quad (sj floor)", sj_min, SJ_FLOOR,
                              sj_min is not None and sj_min >= SJ_FLOOR,
                              "recombined cores are graded on share + floor, see quality.py"))
            if below:
                warn.append(f"{below} quad(s) below sj {SJ_GATE} "
                            f"(worst {sj_min:.3f}) — recombined core, not a defect")

    if m.get("tris"):
        tris = int(m["tris"])
        cells_t = max(tris + int(m.get("quads") or 0) + int(m.get("polys") or 0), 1)
        share = tris / cells_t
        if share <= TRI_SHARE_MAX:
            # A handful of triangles where the BL terminates at a sharp cusp is
            # normal in every quad-dominant topology: the cusp forces dy1-scale
            # slivers whose SICN grades low no matter what. Exempt by share, not
            # by requested topology name. The worst value is still reported.
            worst = (m.get("min_core_sicn") if mode in ("triangular", "quadrilateral", "polyhedral", "hexagonal", "hex_penta")
                     else m.get("min_tri_sicn", m.get("min_sicn")))
            warn.append(f"{tris} triangle(s) ({share:.3%} of cells) exempt from the SICN gate "
                        f"by share — worst triangle SICN {worst if worst is None else round(float(worst), 3)}; "
                        f"assumed BL-termination slivers, not verified by location")
        else:
            sc = (m.get("min_core_sicn") if mode in ("triangular", "quadrilateral", "polyhedral", "hexagonal", "hex_penta")
                  else m.get("min_tri_sicn", m.get("min_sicn")))
            gates.append(Gate("min SICN (tri)", sc, SICN_GATE,
                              sc is not None and sc >= SICN_GATE,
                              f"{tris} triangles ({share:.2%} of cells)"))

    aspect = m.get("aspect_max")
    if aspect is not None and aspect > ASPECT_WARN:
        warn.append(f"aspect ratio {aspect:.0f}:1 exceeds {ASPECT_WARN:.0f}:1 — "
                    "raise the layer count or the first-layer height")

    return QualityReport(metrics=m, gates=gates, warnings=warn)
