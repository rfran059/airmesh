"""Gmsh model construction, meshing and MSH export.

Topologies
----------
``quad``   : quad boundary layers + recombined quad-dominant core (Algorithm 8)
``tri``    : triangular core + quad boundary layers (Algorithm 6)
``cgrid`` / ``cgrid_quad`` : structured layers and tail fans with triangular / quad-dominant core

Zones written to the MSH are Fluent-safe: ``inlet``, ``outlet``, ``top``,
``bottom``, ``airfoil_N_wall``, ``fluid``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import cgrid, cgrid_blocks, channel_size, export_fluent, export_msh, quality, topology, wake

TOPOLOGIES = topology.TOPOLOGIES
DOMAINS = ("rect",)


@dataclass
class MeshParams:
    topology: str = "quad"
    # boundary layer
    dy1_mm: float = 0.01
    growth: float = 1.2
    layers: int = 18
    # global sizes
    max_size_mm: float = 40.0
    min_size_mm: float = 0.05
    curvature_points: int = 24
    # wall construction + discretisation
    curve_mode: str = "points"          # "points" = raw polyline, "spline" = one spline per surface
    wall_cells: tuple[int, ...] | None = None   # target cells per element surface; None = size-field driven
    bl_fan_elements: int = 6          # fan cells at sharp wall corners (the TE cusp)
    bl_te_trim_c: float = 0.001       # leave this fraction of chord at the TE out of the BL
                                      # (0.1 %: layers reach the TE; 1 % left a bald tail)
    te_fan: bool = False              # gmsh 4.15 ignores the 2D BL fan (see notes)
    te_fan_cells: int = 0
    cgrid_wake_columns: int = 16      # angular fan sectors (legacy parameter name)
    cgrid_block_rows: int = 56        # graded rows outside inflation in each mapped block
    # first core row as a multiple of the last inflation layer, and the far-field cell the
    # row grading aims at; together these keep the fine band thin (see cgrid_blocks._fractions)
    cgrid_core_first_mult: float = 1.5
    # Per-element first-layer height (mm), in upstream-to-downstream order. Each
    # element sizes its own stack from its own chord Reynolds number; None keeps
    # one dy1 for the whole stack (legacy behaviour).
    element_dy1_mm: tuple[float, ...] | None = None
    cgrid_wake_guides: int = 0        # embedded guide lines are off: the core is one block
    cgrid_core_algo: int = 0          # 0 = auto; 11 = quasi-structured quad core
    # Build the layers as geometry (C-grid strips + fans) instead of a gmsh
    # BoundaryLayer field, so the core start and the inter-element grading are real.
    # Only meaningful for the unstructured topologies; the C-grid modes always do this.
    layered_core: bool = False
    # 0 = off. >0 caps every core quad's longest/shortest edge at that ratio by moving
    # core nodes only (inflation, te fan and box stay pinned). Expensive: minutes on a
    # 50k-cell mesh.
    aspect_cap: float = 0.0
    # wake refinement (experimental: prescribed sizes behind the TE; measurably
    # rough until the core is built with a wake block — off by default)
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
    channel_size_mm: float = 0.0      # local target for non-mapped cores; 0 = off
    channel_length_c: float = 1.0     # reach past the forward TE, in main chords
    # domain
    domain: str = "rect"
    inlet_c: float = 2.0
    outlet_c: float = 4.0
    top_c: float = 2.0
    bottom_c: float = 2.0
    msh_version: str = "2.2"

    def wake_widths_c(self) -> tuple[float, float]:
        """(start, end) half-widths of the wake band in main chords."""
        return wake.resolve_widths(
            self.wake_length_c, self.wake_width_c,
            self.wake_width_start_c, self.wake_width_end_c)

    def dy1_for(self, index: int) -> float:
        """First-layer height of element ``index`` (0-based).

        The geometry-layer topologies (the C-grid family, and quad/tri with
        "Geometry layers") build each element's inflation stack in python, so each
        stack gets its own first-layer height. ``element_dy1_mm`` is only reported by
        the gmsh boundary-layer field topologies, where one field sizes every surface.
        """
        if self.element_dy1_mm and index < len(self.element_dy1_mm):
            return float(self.element_dy1_mm[index])
        return float(self.dy1_mm)

    def validate(self) -> None:
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"topology must be one of {TOPOLOGIES}")
        if self.domain not in DOMAINS:
            raise ValueError(f"domain must be one of {DOMAINS}")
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
                or (self.channel_size_mm and not self.min_size_mm <= self.channel_size_mm < self.max_size_mm)):
            raise ValueError("Channel cell size must be zero (off) or between min size and max size")
        if not np.isfinite(self.channel_length_c) or not 0 < self.channel_length_c <= 4:
            raise ValueError("Channel reach must be positive and at most 4 main chords")
        if self.msh_version not in ("2.2", "4.1"):
            raise ValueError("msh_version must be '2.2' or '4.1' (it is interpolated "
                             "into generated case scripts, so it must be an allowlisted token)")
        if self.curve_mode not in ("points", "spline"):
            raise ValueError("curve_mode must be 'points' or 'spline'")
        if self.wall_cells is not None and any(c < 8 for c in self.wall_cells):
            raise ValueError("wall_cells entries must be >= 8")
        if self.wake:
            wake.validate(self.wake_length_c, self.wake_start_c, self.wake_width_c,
                          self.wake_width_start_c, self.wake_width_end_c,
                          ratio=self.wake_ratio, shift_deg=self.wake_shift_deg)
        if self.topology in topology.CGRID_MODES:
            if self.topology == "cgrid_blocks" and (type(self.cgrid_block_rows) is not int
                    or not 8 <= self.cgrid_block_rows <= 160):
                raise ValueError("Structured core rows must be an integer from 8 to 160")
            if self.domain != "rect" or self.curve_mode != "points" or self.msh_version != "2.2":
                raise ValueError("C-grid requires a rectangular domain, imported points and MSH 2.2")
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
                raise ValueError("C-grid requires finite, positive sizes and domain distances")
            if self.min_size_mm > self.max_size_mm:
                raise ValueError("C-grid minimum core size must not exceed maximum size")


@dataclass
class MeshResult:
    metrics: dict
    warnings: list[str] = field(default_factory=list)
    gates: list[dict] = field(default_factory=list)
    passed: bool = True


def _add_contour(geo, pts: np.ndarray, mode: str = "points",
                 te_trim: float = 0.0) -> tuple[list[int], list[int]]:
    """Add a closed contour; return (all curves, curves that carry the BL).

    ``points``  : one line segment per input segment (honours the imported discretisation)
    ``spline``  : two interpolating splines, upper TE->LE and lower LE->TE, sharing both
                  endpoints (the airfoil convention: continuous curvature, no facet noise)

    ``te_trim`` (mm) leaves the last segments next to the trailing edge out of the
    boundary layer: two stacks converging on a zero-thickness cusp produce slivers,
    so the cusp is meshed isotropically instead.
    """
    chord_ref = max(float(np.ptp(pts[:, 0])), 1e-12)
    closed = float(np.hypot(*(pts[0] - pts[-1]))) <= 1e-9 * chord_ref
    body = pts[:-1] if closed else pts
    tags = [geo.addPoint(float(x), float(y), 0.0) for x, y in body]
    le = int(np.argmin(body[:, 0]))
    te = 0.5 * (pts[0] + pts[-1])

    if mode == "spline":
        upper = geo.addSpline(tags[0: le + 1])              # TE -> LE
        lower = geo.addSpline(tags[le:] + ([tags[0]] if closed else []))
        curves = [upper, lower] if closed else [upper, lower, geo.addLine(tags[-1], tags[0])]
        return curves, curves                                # splines: no trimming

    lines = [geo.addLine(tags[i], tags[i + 1]) for i in range(len(tags) - 1)]
    lines.append(geo.addLine(tags[-1], tags[0]))            # TE face (or closes the loop)
    # The closing edge carries BL on a sharp cusp: it IS the trailing-edge segment, so
    # leaving it out left a bald tail. (Blunt-TE meshing is not supported: it fails with
    # "Edge not recovered", so te_gap_c is forced to 0 upstream.)
    bl_lines = lines
    if te_trim > 0:
        mids = 0.5 * (body + np.roll(body, -1, axis=0))
        far = np.hypot(mids[:, 0] - te[0], mids[:, 1] - te[1]) > te_trim
        bl_lines = [ln for ln, keep in zip(lines[:-1], far) if keep] or lines
    return lines, bl_lines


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
    ``fluent=True`` also writes the native 2D Fluent export beside it. That file
    is opt-in: it is only produced when the operator asks for it.
    """
    # Layered core: build the inflation stack as geometry (the C-grid machinery) instead
    # of a gmsh BoundaryLayer field, then let gmsh mesh or recombine what is left. That is
    # the only way the first-core size can be set on the actual layer/core interface.
    # Promote BEFORE validate: otherwise the C-grid constraints (domain, curve_mode,
    # MSH version, fan columns, layers) were validated against the old topology and the
    # promoted build could fail deep inside cgrid with a confusing error.
    if params.layered_core and params.topology in ("tri", "quad"):
        params = dataclasses.replace(
            params, topology="cgrid_quad" if params.topology == "quad" else "cgrid")
    if params.topology not in TOPOLOGIES:
        raise ValueError(f"topology {params.topology!r} is not supported; "
                         f"choose one of {TOPOLOGIES}")
    params.validate()
    if params.topology in topology.CGRID_MODES:
        return _build_cgrid(elements, params, msh_path, fluent)

    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 2)
        # Gmsh's 2D Delaunay mesher is serial, so this buys nothing for a single
        # 2D case; it is set anyway so 3D/extension work and the post-processing
        # passes use every core, and so a sweep can fork worker processes safely.
        import os as _os
        _ncpu = _os.cpu_count() or 1
        gmsh.option.setNumber("General.NumThreads", _ncpu)
        gmsh.option.setNumber("Mesh.MaxNumThreads1D", _ncpu)
        gmsh.model.add("airmesh")
        geo = gmsh.model.geo

        main_chord = float(np.ptp(elements[0][:, 0]))
        allp = np.vstack(elements)
        xmin, ymin = allp.min(axis=0)
        xmax, ymax = allp.max(axis=0)

        # ---- far field ---------------------------------------------------
        box = (xmin - params.inlet_c * main_chord, ymin - params.bottom_c * main_chord,
               xmax + params.outlet_c * main_chord, ymax + params.top_c * main_chord)
        outer_loop, outer_groups = _rect_domain(geo, *box)

        # ---- walls -------------------------------------------------------
        wall_curves: list[int] = []
        per_element_curves: list[list[int]] = []
        hole_loops: list[int] = []
        wall_groups: dict[str, list[int]] = {}
        for i, pts in enumerate(elements, start=1):
            lines, bl = _add_contour(geo, pts, params.curve_mode,
                                     params.bl_te_trim_c * main_chord)
            hole_loops.append(geo.addCurveLoop(lines))
            wall_curves.extend(bl)
            per_element_curves.append(lines)
            wall_groups[f"airfoil_{i}_wall"] = lines

        surf = geo.addPlaneSurface([outer_loop, *hole_loops])
        geo.synchronize()

        # ---- physical groups --------------------------------------------
        groups = {**outer_groups, **wall_groups}
        for name, tags in groups.items():
            pg = gmsh.model.addPhysicalGroup(1, tags)      # returns the PHYSICAL tag
            gmsh.model.setPhysicalName(1, pg, name)
        pg = gmsh.model.addPhysicalGroup(2, [surf])
        gmsh.model.setPhysicalName(2, pg, "fluid")

        # ---- mesh options -------------------------------------------------
        gmsh.option.setNumber("Mesh.MshFileVersion", float(params.msh_version))
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", params.max_size_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMin", params.min_size_mm)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", params.curvature_points)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        topology.configure(gmsh, params)

        # ---- boundary layer ---------------------------------------------
        # gmsh treats the BoundaryLayer field specially and SILENTLY IGNORES it
        # when it is combined with other size fields (Min/Box/Threshold), so it
        # must be the sole background field. Wake refinement and per-surface cell
        # counts are therefore expressed as prescribed sizes on embedded points
        # and on the contour points, not as fields.
        bl = gmsh.model.mesh.field.add("BoundaryLayer")
        gmsh.model.mesh.field.setNumbers(bl, "CurvesList", wall_curves)
        gmsh.model.mesh.field.setNumber(bl, "Size", params.dy1_mm)
        gmsh.model.mesh.field.setNumber(bl, "Ratio", params.growth)
        fan_pts = 0
        if params.te_fan and params.te_fan_cells > 0:
            # a declared fan point makes gmsh spread the layers around the cusp instead
            # of letting them collide; FanSizes controls how many cells span the fan
            te_points: list[int] = []
            for e, curves in zip(elements, per_element_curves):
                te = 0.5 * (e[0] + e[-1])
                ptags = [t for c in curves
                         for dim, t in gmsh.model.getBoundary([(1, c)], oriented=False)]
                if ptags:
                    coords = {t: gmsh.model.getValue(0, t, []) for t in ptags}
                    te_points.append(min(ptags, key=lambda t: float(
                        np.hypot(coords[t][0] - te[0], coords[t][1] - te[1]))))
            if te_points:
                # fan width comes from Mesh.BoundaryLayerFanElements (set in topology.configure)
                gmsh.model.mesh.field.setNumbers(bl, "PointsList", te_points)
                gmsh.option.setNumber("Mesh.BoundaryLayerFanElements",
                                      int(params.te_fan_cells or params.bl_fan_elements))
            fan_pts = len(te_points)

        gmsh.model.mesh.field.setNumber(bl, "Quads", 1)
        gmsh.model.mesh.field.setNumber(bl, "Thickness",
                                         params.dy1_mm * (params.growth ** params.layers - 1)
                                         / (params.growth - 1))
        # Keep the layer field independent of the background size controls. Gmsh
        # ignores BoundaryLayer.SizeFar, and a second wall-normal ramp fights it.
        gmsh.model.mesh.field.setAsBoundaryLayer(bl)

        bg_fields = _wake_size_fields(gmsh, elements, params, main_chord) if params.wake else []
        bands = channel_size.corridors(elements, box, params.channel_length_c) if params.channel_size_mm else []
        bg_fields.extend(channel_size.add_fields(gmsh, bands, params, main_chord))
        if bg_fields:
            _set_background(gmsh, bg_fields)
        else:
            gmsh.model.mesh.field.setAsBackgroundMesh(bl)


        # ---- prescribed sizes (streamwise cells, wake refinement) --------
        if params.wall_cells:
            cells = list(params.wall_cells)
            if len(cells) != len(elements):
                cells = [cells[0]] * len(elements)
            for pts, curves, n in zip(elements, per_element_curves, cells):
                arclen = float(np.hypot(*np.diff(pts, axis=0).T).sum())
                spacing = max(arclen / max(int(n), 8), params.dy1_mm * 1.5)
                ptags = {tag for c in curves
                         for dim, tag in gmsh.model.getBoundary([(1, c)], oriented=False)}
                # setSize on the GEO model is a no-op after synchronize(): the points have
                # already been copied into the mesh model, so target those entities instead.
                gmsh.model.mesh.setSize([(0, t) for t in sorted(ptags)], spacing)

        if params.wake:
            pass  # wake points were embedded with the geometry, above

        gmsh.model.mesh.generate(2)
        topology.optimize(gmsh, params.topology)

        # Fail closed before anything is written: an empty mesh must not become an
        # artifact that a later step (or the operator) mistakes for a result.
        etypes, etags, _ = gmsh.model.mesh.getElements(2)
        n_cells = sum(len(tags) for tags in etags)
        if not n_cells:
            raise RuntimeError(
                "meshing produced no elements — the wall loop or the boundary-layer "
                "field is degenerate (a blunt trailing edge currently triggers this)")

        if msh_path is not None:
            export_msh.write_from_gmsh(gmsh, msh_path, params.msh_version)

        report = quality.evaluate(_metrics(gmsh), params.topology)
        if params.wake:
            te0 = 0.5 * (elements[0][0] + elements[0][-1])
            le0 = elements[0][int(np.argmin(elements[0][:, 0]))]
            report.metrics["wake_field_expr"] = wake_math_expression(
                te0, le0, params, main_chord)
        report.metrics["te_fan_points"] = fan_pts if params.te_fan else 0
        # per-element geometry so the UI can preview a chosen element's trailing edge
        report.metrics["element_le_x"] = [float(e[:, 0].min()) for e in elements]
        report.metrics["element_chord"] = [float(np.ptp(e[:, 0])) for e in elements]
        # where the worst cell sits along the chord, so the UI can jump to it
        worst = report.metrics.get("worst_cell")
        if worst:
            chord = float(np.ptp(elements[0][:, 0])) or 1.0
            le_x = float(elements[0][:, 0].min())
            worst["station"] = float(np.clip((worst["x"] - le_x) / chord, 0.0, 1.0))
        return MeshResult(metrics=report.metrics, warnings=report.warnings,
                          gates=[g.as_dict() for g in report.gates], passed=report.passed)
    finally:
        gmsh.finalize()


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


def _set_background(gmsh, fields):
    bg = fields[0] if len(fields) == 1 else gmsh.model.mesh.field.add("Min")
    if len(fields) > 1:
        gmsh.model.mesh.field.setNumbers(bg, "FieldsList", fields)
    gmsh.model.mesh.field.setAsBackgroundMesh(bg)


def _metrics(gmsh) -> dict:
    """Node/element counts plus the full quality set on the fluid surface."""
    return quality.from_gmsh(gmsh, 2)


def _build_cgrid(elements, params, msh_path, fluent=False):
    topology.validate_element_count(params.topology, len(elements))
    if not 1 <= len(elements) <= topology.MAX_ELEMENTS:
        raise ValueError(f"C-grid requires 1 to {topology.MAX_ELEMENTS} elements")
    wall = elements[0]
    blocked = params.topology == "cgrid_blocks"
    main_chord = float(np.ptp(wall[:, 0]))

    def configure_core(gmsh, fields, box):
        """Add optional wake sizing to the non-mapped core."""
        if params.wake:
            fields.extend(_wake_size_fields(gmsh, elements, params, main_chord))

    notes: list[str] = []
    if params.wall_cells:
        # The geometry-layer path builds its own wall column count from the parameters;
        # a legacy wall_cells tuple cannot be honoured here, so say so instead of
        # silently meshing something else.
        notes.append("wall_cells is ignored by the geometry-layer (C-grid) build; "
                     "its wall discretisation comes from the element points and layers")
    # No silent fallback: this mode either produces the structured core or refuses the job.
    if blocked:
        grid = cgrid_blocks.build_grid(wall, params)
    else:
        grid = cgrid.build_grid(elements, params, _rect_domain, configure_core)
    xy, quads, tris, boundary, blocks = grid
    metrics = quality.metrics(xy, quads, tris)
    # An embedded wake guide is good for a triangular core but the quad recombiner can
    # leave thin quads along it (measured core sj 0.108 with a guide vs 0.299 without).
    # Retry without wake guides rather than hand back a mesh that fails the core gate.
    core_sj = blocks.get("cgrid_core_sj")
    if core_sj is None:
        # No core triangles to score: there is nothing to compare, so do not pretend the
        # guide "helped" (the old `or 1.0` read a missing value as a perfect core).
        if params.cgrid_wake_guides and params.topology == "cgrid_quad":
            notes.append("wake guide kept: the core has no triangles to grade scaled "
                         "Jacobian on")
    elif (params.cgrid_wake_guides and params.topology == "cgrid_quad"
          and core_sj < quality.SJ_FLOOR):
        retry = dataclasses.replace(params, cgrid_wake_guides=0)
        alt = cgrid.build_grid(elements, retry, _rect_domain, configure_core)
        alt_metrics = quality.metrics(alt[0], alt[1], alt[2])
        alt_sj = (alt[4].get("cgrid_core_sj")
                  if alt[4].get("cgrid_core_sj") is not None else -1.0)
        if alt_sj > core_sj:
            xy, quads, tris, boundary, blocks = alt
            metrics = alt_metrics
            metrics["min_core_sicn"] = cgrid.core_sicn(xy, tris) if len(tris) else None
            notes.append(f"wake guides dropped: the quad core graded better without them "
                         f"(core sj {alt_sj:.3f} vs {core_sj:.3f}, floor {quality.SJ_FLOOR})")
    if metrics["inverted"]:
        raise ValueError("C-grid generated inverted cells; check the geometry or reduce layer depth")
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
        export_msh.write_msh22(msh_path, xy, quads, tris, boundary)
        if blocked and fluent:
            path = Path(msh_path)
            native = path.with_name(path.stem + '_fluent.msh')
            metrics['fluent_msh'] = str(export_fluent.write(native, xy, quads, boundary))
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
        counts = {2: 0, 3: 0}
        for et, tags in zip(etypes, etags):
            if et in counts:
                counts[et] += len(tags)
        m = quality.from_gmsh(gmsh, 2)
        node_tags, _, _ = gmsh.model.mesh.getNodes()
        # Cell counts are reported per element type *and* as a total so a caller
        # (the script worker) can cross-check the quality scorer against the file
        # it just wrote instead of trusting an empty metrics dict.
        return {"zones": zones, "triangles": counts[2], "quads": counts[3],
                "cells": counts[2] + counts[3],
                "element_counts": {"triangle": counts[2], "quad": counts[3]},
                "nodes": int(len(node_tags)), **{k: v for k, v in m.items()
                                                 if k not in ("quads", "tris", "cells", "nodes")}}
    finally:
        gmsh.finalize()