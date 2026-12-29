"""Gmsh model construction, meshing and MSH export.

Topologies
----------
``triangular``    : C-grid geometry layers + Frontal-Delaunay triangular core
``quadrilateral`` : C-grid geometry layers + recombined quad-dominant core
``polyhedral``    : C-grid geometry layers + 4-8 sided polygonal core
                    (Gmsh 5.0 polygon elements, MSH 4.2)
``hexagonal``     : C-grid geometry layers + hexagon-dominant dual polygon core
                    of the recombined quad core (MSH 4.2 polygons)

Every topology builds the wall strips and tail fans as geometry
(:mod:`airmesh.cgrid`); there is no gmsh BoundaryLayer field path any more.

Zones written to the MSH are Fluent-safe: ``inlet``, ``outlet``, ``top``,
``bottom``, ``airfoil_N_wall``, ``fluid``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import cgrid, cgrid_aspect, channel_size, export_fluent, export_msh, quality, topology, wake

TOPOLOGIES = topology.TOPOLOGIES
DOMAINS = ("rect",)
MSH_VERSIONS = ("2.2", "4.2")


@dataclass
class MeshParams:
    topology: str = "quadrilateral"
    # boundary layer
    dy1_mm: float = 0.01
    growth: float = 1.2
    layers: int = 18
    # global sizes
    max_size_mm: float = 40.0
    min_size_mm: float = 0.05
    # contour construction: "points" = the placed polyline (spline outlines are
    # turned into dense points by placement); kept as a parameter so a crafted
    # payload cannot select an unsupported wall type.
    curve_mode: str = "points"
    # C-grid core controls
    cgrid_wake_columns: int = 16      # angular fan sectors (legacy parameter name)
    # Per-element first-layer height (mm), in upstream-to-downstream order. Each
    # element sizes its own stack from its own chord Reynolds number; None keeps
    # one dy1 for the whole stack (legacy behaviour).
    element_dy1_mm: tuple[float, ...] | None = None
    cgrid_wake_guides: int = 0        # embedded wake guide lines (0 or 1)
    cgrid_core_algo: int = 0          # 0 = auto; gmsh Mesh.Algorithm override
    # 0 = off. >0 caps every core quad's longest/shortest edge at that ratio by moving
    # core nodes only (inflation, te fan and box stay pinned). Expensive: minutes on a
    # 50k-cell mesh.
    aspect_cap: float = 0.0
    # wake refinement (prescribed sizes behind the TE)
    wake: bool = False
    wake_length_c: float = 2.0        # downstream extent, in main chords
    wake_start_c: float = 0.0         # band start relative to TE, main chords (+ aft, - ahead)
    wake_width_c: float = 0.25        # legacy half-width at the TE, in main chords
    wake_width_start_c: float | None = None   # half-width at band start, main chords
    wake_width_end_c: float | None = None     # half-width at band end, main chords
    wake_ratio: float = 0.25          # box size as a fraction of max_size
    wake_thickness_c: float = 0.3     # transition band around the box, in main chords
    wake_shift_deg: float = 0.0       # rotate the wake direction off the chord by this angle
    # First core size at a geometry-layer interface; 0 uses automatic ring sizing.
    core_far_mult: float = 0.0
    channel_size_mm: float = 0.0      # local target near the nose; 0 = off
    channel_length_c: float = 1.0     # reach past the forward TE, in main chords
    # domain
    domain: str = "rect"
    inlet_c: float = 2.0
    outlet_c: float = 4.0
    top_c: float = 2.0
    bottom_c: float = 2.0
    # "free_air": slip/symmetry top and bottom (no wall layers).
    # "ground_effect": no-slip moving floor, symmetry top (layers on bottom only).
    # "wind_tunnel": no-slip ceiling and floor (layers on both).
    boundary_mode: str = "free_air"
    msh_version: str | None = None

    def wake_widths_c(self) -> tuple[float, float]:
        """(start, end) half-widths of the wake band in main chords."""
        return wake.resolve_widths(
            self.wake_length_c, self.wake_width_c,
            self.wake_width_start_c, self.wake_width_end_c)

    def dy1_for(self, index: int) -> float:
        """First-layer height of element ``index`` (0-based)."""
        if self.element_dy1_mm and index < len(self.element_dy1_mm):
            return float(self.element_dy1_mm[index])
        return float(self.dy1_mm)

    def normalised(self) -> "MeshParams":
        """Canonical topology name and the MSH version it writes.

        Direct callers may construct ``MeshParams(topology="polyhedral")`` with
        no explicit version (``msh_version is None``) and get MSH 4.2 filled in;
        an explicitly supplied mismatched token is rejected before coercion so
        a saved payload cannot be silently rewritten to a different format.
        """
        mode = topology.canonical(self.topology)
        version = "4.2" if mode in ("polyhedral", "hexagonal", "hex_penta") else "2.2"
        if self.msh_version is not None:
            if self.msh_version not in MSH_VERSIONS:
                raise ValueError("msh_version must be '2.2' or '4.2' (it is interpolated "
                                 "into generated case scripts, so it must be an allowlisted token)")
            if self.msh_version != version:
                raise ValueError(
                    f"{mode} writes MSH {version}; got msh_version {self.msh_version!r}")
            if mode == self.topology:
                return self
        return dataclasses.replace(self, topology=mode, msh_version=version)

    def validate(self) -> None:
        try:
            mode = topology.canonical(self.topology)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if self.domain not in DOMAINS:
            raise ValueError(f"domain must be one of {DOMAINS}")
        if self.boundary_mode not in ("free_air", "ground_effect", "wind_tunnel"):
            raise ValueError("boundary_mode must be 'free_air', 'ground_effect' or 'wind_tunnel'")
        expected_msh = "4.2" if mode in ("polyhedral", "hexagonal", "hex_penta") else "2.2"
        if self.msh_version is not None:
            if self.msh_version not in MSH_VERSIONS:
                raise ValueError("msh_version must be '2.2' or '4.2' (it is interpolated "
                                 "into generated case scripts, so it must be an allowlisted token)")
            if self.msh_version != expected_msh:
                raise ValueError(
                    f"{mode} writes MSH {expected_msh}; got msh_version {self.msh_version!r}")
        if not np.isfinite(self.wake_thickness_c) or self.wake_thickness_c <= 0:
            raise ValueError("wake thickness must be finite and positive")
        if not np.isfinite(self.wake_ratio) or not 0 < self.wake_ratio <= 1:
            raise ValueError("Wake cell size ratio must be finite and in (0, 1]")
        if self.dy1_mm <= 0 or self.layers < 1:
            raise ValueError("dy1_mm and layers must be positive")
        if not np.isfinite(self.dy1_mm) or not np.isfinite(self.max_size_mm):
            raise ValueError("dy1_mm and max_size_mm must be finite numbers")
        if self.element_dy1_mm is not None:
            if any(not np.isfinite(v) or v <= 0 for v in self.element_dy1_mm):
                raise ValueError("per-element first-layer heights must be positive")
            if self.element_dy1_mm and max(self.element_dy1_mm) >= self.max_size_mm:
                raise ValueError("max_size_mm must exceed every first-layer height")
        if not 1.0 < self.growth <= 3.0:
            raise ValueError("growth must be in (1, 3]")
        if self.max_size_mm <= self.dy1_mm:
            raise ValueError("max_size_mm must exceed dy1_mm")
        if (not np.isfinite(self.core_far_mult) or self.core_far_mult < 0):
            raise ValueError("Core start size must be zero (auto) or a positive multiplier")
        if (not np.isfinite(self.channel_size_mm) or self.channel_size_mm < 0
                or (self.channel_size_mm and not self.min_size_mm <= self.channel_size_mm <= self.max_size_mm)):
            raise ValueError("Channel cell size must be zero (off) or between min size and max size (inclusive)")
        if not np.isfinite(self.channel_length_c) or not 0 < self.channel_length_c <= 4:
            raise ValueError("Channel reach must be positive and at most 4 main chords")
        if self.curve_mode not in ("points", "spline"):
            raise ValueError("curve_mode must be 'points' or 'spline'")
        if self.wake:
            wake.validate(self.wake_length_c, self.wake_start_c, self.wake_width_c,
                          self.wake_width_start_c, self.wake_width_end_c,
                          ratio=self.wake_ratio, shift_deg=self.wake_shift_deg)
        if self.domain != "rect" or self.curve_mode != "points":
            raise ValueError("C-grid requires a rectangular domain and imported points")
        if (type(self.cgrid_wake_columns) is not int or not 4 <= self.cgrid_wake_columns <= 80
                or self.cgrid_wake_columns % 2):
            raise ValueError("C-grid fan columns must be an even integer from 4 to 80")
        # More than one line from the same fan arc degenerates: two guides gave
        # 29,764 triangles (gates fail) and three did not finish. Real multi-band
        # wake control needs transfinite blocks, not extra embedded lines.
        if self.cgrid_wake_guides not in (0, 1):
            raise ValueError("C-grid supports one wake guide line or none (0 or 1)")
        if type(self.layers) is not int or not 1 <= self.layers <= 80:
            raise ValueError("C-grid supports 1 to 80 boundary layers")
        sizes = (self.dy1_mm, self.min_size_mm, self.max_size_mm, self.growth,
                 self.inlet_c, self.outlet_c, self.top_c, self.bottom_c)
        if not all(np.isfinite(v) and v > 0 for v in sizes):
            names = ("dy1_mm", "min_size_mm", "max_size_mm", "growth",
                     "inlet_c", "outlet_c", "top_c", "bottom_c")
            bad = [f"{n}={v!r}" for n, v in zip(names, sizes) if not (np.isfinite(v) and v > 0)]
            raise ValueError("C-grid requires finite, positive sizes and domain distances"
                             f" ({', '.join(bad)})")
        if self.min_size_mm > self.max_size_mm:
            raise ValueError("C-grid minimum core size must not exceed maximum size")


@dataclass
class MeshResult:
    metrics: dict
    warnings: list[str] = field(default_factory=list)
    gates: list[dict] = field(default_factory=list)
    passed: bool = True


def _rect_domain(geo, xmin, ymin, xmax, ymax):
    p1 = geo.addPoint(xmin, ymin, 0)
    p2 = geo.addPoint(xmax, ymin, 0)
    p3 = geo.addPoint(xmax, ymax, 0)
    p4 = geo.addPoint(xmin, ymax, 0)
    bottom = geo.addLine(p1, p2)
    right = geo.addLine(p2, p3)      # outlet
    top = geo.addLine(p3, p4)
    left = geo.addLine(p4, p1)       # inlet
    loop = geo.addCurveLoop([bottom, right, top, left])
    return loop, {"inlet": [left], "outlet": [right], "top": [top], "bottom": [bottom]}


def build(elements: list[np.ndarray], params: MeshParams,
          msh_path: str | Path | None = None, fluent: bool = False) -> MeshResult:
    """Mesh the fluid region around ``elements`` (mm, global coords).

    With ``msh_path`` the mesh is written before the gmsh session is closed.
    ``fluent=True`` also writes the native 2D Fluent export beside it.
    """
    params = params.normalised()
    params.validate()
    return _build_cgrid(elements, params, msh_path, fluent)


def wake_math_expression(te, le, params, main_chord):
    """Gmsh MathEval expression for one element's wake band (distance field)."""
    te = np.asarray(te, float)
    le = np.asarray(le, float)
    d = te - le
    nrm = float(np.hypot(d[0], d[1])) or 1.0
    ca, sa = float(d[0] / nrm), float(d[1] / nrm)
    if params.wake_shift_deg:      # aim the wake up/down relative to the chord
        sh = np.radians(params.wake_shift_deg)
        ca, sa = (ca * np.cos(sh) - sa * np.sin(sh),
                  ca * np.sin(sh) + sa * np.cos(sh))
    w0_c, w1_c = params.wake_widths_c()
    if (params.wake_width_start_c is None and params.wake_width_end_c is None
            and params.wake_start_c == 0.0):
        # Keep the historical MathEval expression byte-for-byte for legacy
        # payloads (only wake_width_c, no start offset / end width). The exact
        # text, including its .6f/.9f rounding, is part of the compatibility
        # contract: Gmsh evaluates it at every mesh point.
        te0, te1 = float(te[0]), float(te[1])
        w0 = params.wake_width_c * main_chord
        slope = 0.10
        return (
            f"((abs(-(x-({te0:.6f}))*({sa:.9f})+(y-({te1:.6f}))*({ca:.9f}))"
            f"-({w0:.6f})-({slope:.6f})*max((x-({te0:.6f}))*({ca:.9f})+(y-({te1:.6f}))*({sa:.9f}),0))"
            f"+10*max(-((x-({te0:.6f}))*({ca:.9f})+(y-({te1:.6f}))*({sa:.9f})),0)"
            f"+10*max(((x-({te0:.6f}))*({ca:.9f})+(y-({te1:.6f}))*({sa:.9f}))"
            f"-({params.wake_length_c * main_chord:.6f}),0))"
            f"/{main_chord:.6f}"
        )
    w0 = w0_c * main_chord
    w1 = w1_c * main_chord
    u0 = params.wake_start_c * main_chord
    length = params.wake_length_c * main_chord
    sx, sy = te[0] + u0 * ca, te[1] + u0 * sa
    du = f"((x-({sx:.12g}))*({ca:.12g})+(y-({sy:.12g}))*({sa:.12g}))"
    trans = f"abs(-(x-({te[0]:.12g}))*({sa:.12g})+(y-({te[1]:.12g}))*({ca:.12g}))"
    ramp = f"max(0,1-max(1-({du})/({length:.12g}),0))"
    width = f"({w0:.12g})+(({w1:.12g})-({w0:.12g}))*({ramp})"
    # Start, end and width are independent boundaries of the full-refinement
    # region: adding the axial cutoff to the lateral distance let a negative
    # lateral term cancel it (a short, wide band refined cells past its end).
    lat = f"(({trans})-({width}))"
    return (
        f"max(max({lat},-({du})),({du})-({length:.12g}))"
        f"/{main_chord:.12g}"
    )


def _wake_size_fields(gmsh, elements, params, main_chord):
    bg_fields = []
    # A Box is axis-aligned and constant-width, so it cannot follow an element's
    # angle or change shape downstream. Express the wake as a rotated band:
    #   u = streamwise distance from the band start, v = transverse distance
    #   the band runs u in [0, wake_length_c], shifted from the TE by
    #   wake_start_c, and its half-width varies linearly from the start width
    #   to the end width (start 0 + end > 0 = triangle; equal = square;
    #   two different positive values = trapezoid). The legacy single-width
    #   payload keeps the original unbounded 0.10-per-chord flare exactly.
    for e in elements:
        te = 0.5 * (e[0] + e[-1])
        # The element's own chord direction carries its angle of attack.
        # e[-1] - e[0] is ZERO for a closed trailing edge, which made every
        # term nan and collapsed the field to SizeMin domain-wide; take the
        # direction from LE (min x) to TE instead.
        le = e[int(np.argmin(e[:, 0]))]
        expr = wake_math_expression(te, le, params, main_chord)
        me = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(me, "F", expr)
        thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(thr, "InField", me)
        gmsh.model.mesh.field.setNumber(thr, "SizeMin", params.max_size_mm * params.wake_ratio)
        gmsh.model.mesh.field.setNumber(thr, "SizeMax", params.max_size_mm)
        gmsh.model.mesh.field.setNumber(thr, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(thr, "DistMax", params.wake_thickness_c)
        bg_fields.append(thr)

    return bg_fields


def _build_cgrid(elements, params, msh_path, fluent=False):
    params = params.normalised()
    params.validate()
    topology.validate_element_count(params.topology, len(elements))
    wall = elements[0]
    main_chord = float(np.ptp(wall[:, 0]))

    def configure_core(gmsh, fields, box):
        """Add optional wake sizing to the core."""
        if params.wake:
            fields.extend(_wake_size_fields(gmsh, elements, params, main_chord))

    notes: list[str] = []
    grid = cgrid.build_grid(elements, params, _rect_domain, configure_core)
    xy, quads, tris, polys, boundary, blocks = grid
    clamped_channel = getattr(params, "channel_size_clamped_mm", None)
    if clamped_channel and abs(clamped_channel - params.channel_size_mm) > 1e-12:
        notes.append(f"channel cell size {params.channel_size_mm:g} mm would exceed the "
                     f"150,000-cell corridor budget; sized at {clamped_channel:g} mm instead")
    channel_warning = getattr(params, "channel_size_warning", None)
    if channel_warning:
        notes.append(str(channel_warning))
    metrics = quality.metrics(xy, quads, tris, polys)
    # An embedded wake guide is good for a triangular core but the quad recombiner can
    # leave thin quads along it (measured core sj 0.108 with a guide vs 0.299 without).
    # Retry without wake guides rather than hand back a mesh that fails the core gate.
    core_sj = blocks.get("cgrid_core_sj")
    if core_sj is None:
        # No core triangles to score: there is nothing to compare, so do not pretend the
        # guide "helped" (the old `or 1.0` read a missing value as a perfect core).
        if params.cgrid_wake_guides and params.topology == "quadrilateral":
            notes.append("wake guide kept: the core has no triangles to grade scaled "
                         "Jacobian on")
    elif (params.cgrid_wake_guides and params.topology == "quadrilateral"
          and core_sj < quality.SJ_FLOOR):
        retry = dataclasses.replace(params, cgrid_wake_guides=0)
        alt = cgrid.build_grid(elements, retry, _rect_domain, configure_core)
        alt_metrics = quality.metrics(alt[0], alt[1], alt[2], alt[3])
        alt_sj = (alt[5].get("cgrid_core_sj")
                  if alt[5].get("cgrid_core_sj") is not None else -1.0)
        if alt_sj > core_sj:
            xy, quads, tris, polys, boundary, blocks = alt
            metrics = alt_metrics
            metrics["min_core_sicn"] = cgrid.core_sicn(xy, tris) if len(tris) else None
            notes.append(f"wake guides dropped: the quad core graded better without them "
                         f"(core sj {alt_sj:.3f} vs {core_sj:.3f}, floor {quality.SJ_FLOOR})")
    if metrics["inverted"]:
        raise ValueError("C-grid generated inverted cells; check the geometry or reduce layer depth")
    if params.topology == "quadrilateral" and len(quads) and params.aspect_cap > 0:
        boundary_nodes = set()
        for edges in boundary.values():
            for a, b in edges:
                boundary_nodes.add(int(a))
                boundary_nodes.add(int(b))
        free = np.ones(len(xy), dtype=bool)
        if boundary_nodes:
            free[np.fromiter(boundary_nodes, dtype=int)] = False
        moved, aspect_info = cgrid_aspect.cap_aspect(
            xy, quads, free, cap=params.aspect_cap, sj_floor=quality.SJ_FLOOR)
        if aspect_info.get("ok"):
            xy = moved
            metrics = quality.metrics(xy, quads, tris, polys)
            n_core = int(blocks.get("cgrid_core_quads") or 0)
            if n_core and len(quads) >= n_core:
                blocks["cgrid_core_sj"] = float(quality.quad_sj(xy, quads[-n_core:]).min())
            notes.append(
                f"aspect cap {params.aspect_cap:g}: max aspect "
                f"{aspect_info.get('max_before'):.2f} -> {aspect_info.get('max_after'):.2f} "
                f"(min sj {aspect_info.get('sj_after'):.3f})")
            if metrics["inverted"]:
                raise ValueError("C-grid aspect cap produced inverted cells")
        else:
            notes.append(
                f"aspect cap {params.aspect_cap:g} not applied: could not reach the cap "
                f"with the SJ floor intact (max aspect {aspect_info.get('max_before')} -> "
                f"{aspect_info.get('max_after')}, min sj {aspect_info.get('sj_after')})")
    last_layers = [params.dy1_for(i) * params.growth ** (params.layers - 1)
                   for i in range(len(elements))]
    last_layer = min(last_layers) if last_layers else params.dy1_mm * params.growth ** (params.layers - 1)
    if params.cgrid_wake_guides and blocks.get("cgrid_wake_guides", 0) < params.cgrid_wake_guides:
        notes.append("wake guide dropped: the domain has no room for it to reach the "
                     "far field with a full far-field cell of clearance")
    if params.min_size_mm > 2.0 * last_layer:
        notes.append(f"core min cell size capped: {params.min_size_mm:g} mm is larger than "
                     f"the wall interface resolves ({2.0 * last_layer:.3g} mm); the ring "
                     "target sets the floor instead")
    # Score actual core triangles separately, not the two hypothetical triangles in each thin quad.
    metrics["min_core_sicn"] = cgrid.core_sicn(xy, tris) if len(tris) else None
    metrics.update(blocks, cgrid_wake_columns=params.cgrid_wake_columns,
                   cgrid_wake_rows=params.layers,
                   element_le_x=[float(e[:, 0].min()) for e in elements],
                   element_chord=[float(np.ptp(e[:, 0])) for e in elements])
    if params.element_dy1_mm:
        metrics["element_dy1_mm"] = [float(v) for v in params.element_dy1_mm]
    worst = metrics.get("worst_cell")
    if worst:
        worst["station"] = float(np.clip((worst["x"] - wall[:, 0].min()) / np.ptp(wall[:, 0]), 0, 1))
    report = quality.evaluate(metrics, params.topology)
    report.warnings.extend(notes)
    if params.channel_size_mm and not report.passed:
        # A very fine corridor can crowd the layer stack: measured min scaled J 0.193
        # against the 0.2 floor on a 100/85 BE122 stack at 0.2 mm. Hand back the mesh that
        # passes, and say what the requested size cost.
        retry = dataclasses.replace(params, channel_size_mm=0.0)
        fallback = build(elements, retry, msh_path=msh_path, fluent=fluent)
        fallback.warnings.append(
            f"channel cell size {params.channel_size_mm:g} mm lowered min scaled J to "
            f"{metrics.get('min_sj')}; rebuilt without it")
        return fallback
    if msh_path is not None:
        if len(polys):
            export_msh.write_msh42(msh_path, xy, quads=quads, tris=tris, polys=polys,
                                   boundary=boundary)
        else:
            export_msh.write_msh22(msh_path, xy, quads, tris, boundary)
        if fluent:
            path = Path(msh_path)
            native = path.with_name(path.stem + "_fluent.msh")
            metrics["fluent_msh"] = str(export_fluent.write(
                native, xy, quads, boundary, tris=tris, polys=polys))
    return MeshResult(metrics=metrics, warnings=report.warnings,
                      gates=[g.as_dict() for g in report.gates], passed=report.passed)


def build_and_write(elements: list[np.ndarray], params: MeshParams,
                    msh_path: str | Path, fluent: bool = False) -> MeshResult:
    """Mesh and write the MSH in one gmsh session."""
    return build(elements, params, msh_path=msh_path, fluent=fluent)


def inspect(msh_path: str | Path) -> dict:
    """Re-open an exported MSH and report zones and counts (Fluent-side sanity)."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(msh_path))
        zones = {}
        for dim, tag in gmsh.model.getPhysicalGroups():
            name = gmsh.model.getPhysicalName(dim, tag)
            ents = gmsh.model.getEntitiesForPhysicalGroup(dim, tag)
            zones[name] = {"dim": dim, "entities": len(ents)}
        etypes, etags, _ = gmsh.model.mesh.getElements(2)
        counts = {2: 0, 3: 0, 34: 0}
        for et, tags in zip(etypes, etags):
            if et in (2, 3):
                counts[et] += len(tags)
        if any(et == 34 for et in etypes):
            counts[34] = int(len(gmsh.model.mesh.getPolygons(-1)[0]))
        m = quality.from_gmsh(gmsh, 2)
        node_tags, _, _ = gmsh.model.mesh.getNodes()
        cells = counts[2] + counts[3] + counts[34]
        # Cell counts are reported per element type *and* as a total so a caller
        # (the script worker) can cross-check the quality scorer against the file
        # it just wrote instead of trusting an empty metrics dict.
        return {"zones": zones, "triangles": counts[2], "quads": counts[3],
                "polygons": counts[34], "cells": cells,
                "element_counts": {"triangle": counts[2], "quad": counts[3],
                                   "polygon": counts[34]},
                "nodes": int(len(node_tags)), **{k: v for k, v in m.items()
                                                 if k not in ("quads", "tris", "polys", "cells", "nodes")}}
    finally:
        gmsh.finalize()
