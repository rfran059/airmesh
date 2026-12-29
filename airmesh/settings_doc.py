"""Readable settings record dropped beside every stack bundle.

Every run writes ``<base>_settings.md`` next to its Gmsh mesh, Fluent mesh and
journal: a plain Markdown list of the inputs and derived values that produced
the case, so a folder on its own documents what was run. It is documentation
only — nothing reads it back. The runner passes the *effective* values
(validated defaults, solved per-element sizing, parsed turbulence), so the file
matches the mesh and journal actually produced.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime
from pathlib import Path

from . import fluent_journal, mesher, sizing, topology
from .presets import BOUNDARY_LABELS, BOUNDARY_ZONES, TURBULENCE_PRESETS

TOPOLOGY_LABELS = {
    "triangular": "C-grid + triangular core",
    "quadrilateral": "C-grid + quad-dominant core",
    "hexagonal": "C-grid + hexagon-dominant polygonal core",
    "hex_penta": "C-grid + Hex–Penta (experimental)",
    "polyhedral": "C-grid + polyhedral (4-8 sided polygon) core",
}
CGRID_TOPOLOGIES = ("triangular", "quadrilateral", "hexagonal", "polyhedral", "hex_penta")
KNOB_LABELS = {"stack_aoa": "stack AoA (all elements)", "last_aoa": "last element AoA"}


def _n(value, digits: int = 6) -> str:
    """Compact number: enough digits to reproduce it, without float noise."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number or number in (float("inf"), float("-inf")):
        return str(number)
    return format(number, f".{digits}g")


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(_cell(c) for c in row) + " |" for row in rows)
    return "\n".join(lines)


def _time(seconds: float) -> str:
    if seconds >= 1.0:
        return f"{_n(seconds, 4)} s"
    if seconds >= 1e-3:
        return f"{_n(seconds * 1e3, 4)} ms"
    return f"{_n(seconds * 1e6, 4)} µs"


def _num_text(value, digits: int = 4) -> str:
    """Signed, fixed-ish text for angles/offsets (keeps 0 as plain 0)."""
    if value is None:
        return "—"
    number = float(value)
    if number == 0:
        return "0"
    return _n(number, digits)


def preset_name(intensity: float, ratio: float) -> str:
    for name, preset_intensity, preset_ratio in TURBULENCE_PRESETS:
        if abs(float(intensity) - preset_intensity) < 1e-12 \
                and abs(float(ratio) - preset_ratio) < 1e-12:
            return name
    return "Custom values"


def stack_length_mm(points) -> float:
    """Chordwise extent of the placed stack: max x minus min x over all elements."""
    xs = [p[:, 0] for p in points]
    return float(max(float(x.max()) for x in xs) - min(float(x.min()) for x in xs))


def _element_name(spec) -> str:
    """Source file name as imported; falls back to the element's display name."""
    return Path(spec.path or spec.name or "element").name


def _orientation(mirror) -> str:
    if mirror is True:
        return "forced inverted (downforce)"
    if mirror is False:
        return "forced as drawn"
    if mirror is None:
        return "as drawn in the file"
    return "auto — invert camber for downforce"


def _position(index: int, spec) -> str:
    if index > 0 and spec.mode == "relative":
        anchor = ("tail-to-front (previous TE → LE)" if spec.anchor == "tail"
                  else "front-to-front (previous LE → LE)")
        return (f"relative to element {index} — gap x {_num_text(spec.dx_c)} × main chord, "
                f"gap y {_num_text(spec.dy_c)} × main chord, {anchor}")
    return (f"absolute — offset x {_num_text(spec.dx_c)} × main chord, "
            f"offset y {_num_text(spec.dy_c)} × main chord")


def _sweep_info(payload: dict) -> dict | None:
    out = payload.get("output") if isinstance(payload.get("output"), dict) else {}
    batch = payload.get("batch") if isinstance(payload.get("batch"), dict) else None
    sweep_name = out.get("sweep_name")
    if not sweep_name and not batch:
        return None
    elements = payload.get("elements") if isinstance(payload.get("elements"), list) else []
    info = {"sweep_name": sweep_name, "knob": None, "value": None}
    if batch:
        knob = str(batch.get("knob", "stack_aoa"))
        info.update(knob=knob, start=batch.get("start", 0.0), stop=batch.get("stop", 10.0),
                    step=abs(float(batch.get("step", 2.5))), label=KNOB_LABELS.get(knob, knob))
        if elements:
            entry = elements[-1] if knob == "last_aoa" else elements[0]
            key = "aoa_deg" if knob == "last_aoa" else "stack_aoa"
            info["value"] = entry.get(key, 0.0)
    return info


def _param_text(value) -> str:
    """Readable effective-parameter value for the full MeshParams table."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _n(value, 12)
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(_param_text(v) for v in value) + ")"
    return str(value)


def render(
    *,
    base: str,
    payload: dict,
    specs,
    sizes,
    params: dict,
    meta: dict,
    flow,
    boundary_mode: str,
    turbulence: tuple[float, float],
    result: dict | None = None,
    stack_length: float | None = None,
    generated: datetime | None = None,
) -> str:
    """Markdown settings record for one case. See the module docstring."""
    out = payload.get("output") if isinstance(payload.get("output"), dict) else {}
    stack_name = out.get("stack_name") or base
    sweep = _sweep_info(payload)
    stamp = (generated or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    intensity, ratio = float(turbulence[0]), float(turbulence[1])
    preset = preset_name(intensity, ratio)
    chord = float(meta.get("chord_mm") or 0.0)
    msh_version = str(params.get("msh_version") or "2.2")
    mu = flow.viscosity()
    nu = mu / flow.rho
    lines: list[str] = []

    lines.append(f"# Airmesh settings — {base}")
    lines.append("")
    lines.append(f"Generated {stamp} by Airmesh (2D multi-element mesher · Gmsh 5.0 → Fluent MSH {msh_version}).")
    folder = f"{stack_name}/sweeps/{sweep['sweep_name']}" if sweep and sweep.get("sweep_name") else stack_name
    lines.append(f"Bundle folder: `{folder}/` inside the chosen output folder.")
    lines.append("")

    # ---- files ---------------------------------------------------------
    files_rows = []
    if result:
        msh_role = ("Gmsh MSH 4.2 mesh — polygon/quad/triangle cells"
                    if msh_version == "4.2" else "Gmsh MSH 2.2 mesh")
        for key, role in (
            ("msh", msh_role),
            ("fluent_msh", f"Fluent MSH {msh_version} mesh — zone types follow the "
                           "top/bottom boundary preset"),
            ("fluent_journal", "Fluent 2026 R1 journal — loads, configures, initializes, "
                               f"iterates {fluent_journal.DEFAULT_ITERATIONS}, saves the solution"),
        ):
            if result.get(key):
                files_rows.append((f"`{Path(result[key]).name}`", role))
    files_rows.append((f"`{base}_settings.md`", "This settings list"))
    if result and result.get("preview_ok") is not False:
        if result.get("crop"):
            files_rows.append((f"`previews/{Path(result['crop']).name}`", "Wall crop preview (PNG)"))
        if result.get("overview"):
            files_rows.append((f"`previews/{Path(result['overview']).name}`", "Domain overview preview (PNG)"))
    lines.append("## Files")
    lines.append("")
    lines.append(_table(("File", "Role"), files_rows))
    lines.append("")

    # ---- flow / turbulence --------------------------------------------
    flow_rows = [
        ("Freestream velocity U", f"{_n(flow.U)} m/s"),
        ("Air density ρ", f"{_n(flow.rho)} kg/m³"),
        ("Air temperature", f"{_n(flow.T_c, 5)} °C ({_n(flow.T_c + 273.15)} K)"),
        ("Dynamic viscosity μ", f"{_n(mu)} Pa·s" + (" (specified)" if flow.mu is not None else " (Sutherland law)")),
        ("Kinematic viscosity ν", f"{_n(nu)} m²/s"),
        ("Inlet/outlet turbulence intensity", f"{_n(intensity, 4)} %"),
        ("Inlet/outlet turbulent viscosity ratio", _n(ratio, 4)),
        ("Wing position preset", f"{preset} — {_n(intensity, 4)} % / {_n(ratio, 4)}"),
        ("Top/bottom boundary (mesh + Fluent)", BOUNDARY_LABELS.get(boundary_mode, boundary_mode)),
    ]
    lines.append("## Flow and turbulence")
    lines.append("")
    lines.append(_table(("Setting", "Value"), flow_rows))
    lines.append("")
    lines.append("Turbulence values are written to both the velocity inlet and the pressure outlet. "
                 "The top/bottom boundary preset also controls wall inflation layers (none for free air, "
                 "bottom only for ground effect, top and bottom for wind tunnel); it does not change "
                 "these turbulence inputs.")
    inlet_c = params.get("inlet_c")
    if preset.startswith("Front wing") and inlet_c is not None and 0 < float(inlet_c) < 5:
        lines.append("")
        lines.append(f"Front-wing note: the inlet sits {_n(inlet_c, 4)} chords upstream (< 5); the "
                     "cleaner recommendation at this distance is 0.5 % / 5.")
    lines.append("")

    # ---- boundary-layer sizing -----------------------------------------
    s_mode = sizes[0].mode if sizes else None
    sizing_rows = []
    if s_mode:
        sizing_rows.append(("Sizing mode", "target y⁺ → first-layer height" if s_mode == "yplus"
                            else "first-layer height → y⁺"))
        if s_mode == "yplus":
            sizing_rows.append(("Target y⁺", _n(sizes[0].y_plus, 4)))
    sizing_rows.append(("Layers", params.get("layers")))
    sizing_rows.append(("Growth rate", _n(params.get("growth"), 4)))
    lines.append("## Boundary-layer sizing")
    lines.append("")
    lines.append(_table(("Setting", "Value"), sizing_rows))
    lines.append("")
    if sizes:
        lines.append("Per-element stack (Reynolds number uses that element's own chord):")
        lines.append("")
        size_rows = []
        for i, (spec, size) in enumerate(zip(specs, sizes)):
            size_rows.append((i + 1, f"`{_element_name(spec)}`",
                              _n(spec.chord_mm), f"{size.re_chord:,.0f}",
                              _n(size.dy1_mm, 5), _n(size.y_plus, 4),
                              _n(size.total_mm, 5), _n(size.last_layer_mm, 5)))
        lines.append(_table(("#", "File", "Chord (mm)", "Re (chord)", "First layer (mm)",
                             "y⁺", "Layer stack (mm)", "Last layer (mm)"), size_rows))
        lines.append("")
        notes = []
        for size in sizes:
            for note in size.notes:
                if note not in notes:
                    notes.append(note)
        if notes:
            lines.extend(f"- {note}" for note in notes)
            lines.append("")

    # ---- elements ------------------------------------------------------
    elements_payload = payload.get("elements") if isinstance(payload.get("elements"), list) else []
    stack_aoa = elements_payload[0].get("stack_aoa", 0.0) if elements_payload else 0.0
    lines.append("## Elements")
    lines.append("")
    lines.append(f"- Stack AoA (rotates the whole stack): {_num_text(stack_aoa)}°")
    if sweep and sweep.get("knob"):
        lines.append(f"- Sweep knob {sweep['label']} this case: {_num_text(sweep['value'])}°")
    lines.append("")
    for i, spec in enumerate(specs):
        name = _element_name(spec)
        lines.append(f"### Element {i + 1} — `{name}`")
        lines.append(f"- Chord: {_n(spec.chord_mm)} mm")
        lines.append(f"- Angle of attack: {_num_text(spec.aoa_deg)}°")
        lines.append(f"- Section orientation: {_orientation(spec.mirror)}")
        lines.append(f"- Position: {_position(i, spec)}")
        lines.append(f"- Rotation centre: {_n(spec.pivot_frac, 4)} × own chord")
        lines.append(f"- Surface points: {spec.n_per_surface} (nose clustering {_n(spec.nose_cluster, 4)})")
        gap = "closed" if spec.close_te else "open"
        lines.append(f"- Trailing edge: {gap} · gap {_n(spec.te_gap_c, 4)} × chord")
        lines.append(f"- Smooth outline: {'on' if spec.spline else 'off'}")
        lines.append(f"- Spline density: {getattr(spec, 'spline_density', 0)}")
        lines.append("")

    # ---- mesh ----------------------------------------------------------
    raw = str(params.get("topology", "quadrilateral"))
    try:
        raw = topology.canonical(raw)
    except ValueError:
        pass
    mesh_rows = [("Topology", f"{TOPOLOGY_LABELS.get(raw, raw)} (`{raw}`)")]
    mesh_rows.extend([
        ("Max cell size", f"{_n(params.get('max_size_mm'))} mm"),
        ("Min cell size", f"{_n(params.get('min_size_mm'))} mm"),
        ("Core start size (× last layer)", "auto (0)" if not float(params.get("core_far_mult") or 0)
         else _n(params.get("core_far_mult"), 4)),
        ("Fan sectors", params.get("cgrid_wake_columns")),
        ("Wake guide lines", params.get("cgrid_wake_guides", 0)),
        ("Core algorithm", "auto (0)" if not int(params.get("cgrid_core_algo") or 0)
         else params.get("cgrid_core_algo")),
        ("Curve mode", params.get("curve_mode", "points")),
        ("Domain", params.get("domain", "rect")),
    ])
    if raw == "polyhedral":
        mesh_rows.append(("Core cells", "convex polygons, 4-8 sides (triangles agglomerated)"))
    elif raw == "hexagonal":
        mesh_rows.append(("Core cells", "hexagon-dominant convex polygons, 4-8 sides "
                                       "(dual of the triangulated quad core)"))
    elif raw == "hex_penta":
        mesh_rows.append(("Core cells", "Hexagon and pentagon core optimized for regular shape."))
    aspect = float(params.get("aspect_cap") or 0.0)
    mesh_rows.append(("Core aspect cap", _n(aspect, 4) if aspect > 0 else "off (0)"))
    channel = float(params.get("channel_size_mm") or 0.0)
    mesh_rows.append(("Channel cell size", "off (0 mm)" if channel <= 0 else f"{_n(channel)} mm"))
    if channel > 0:
        mesh_rows.append(("Channel reach (× main chord)", _n(params.get("channel_length_c"), 4)))
    else:
        mesh_rows.append(("Channel reach (× main chord)",
                          f"{_n(params.get('channel_length_c'), 4)} (inactive)"))
    if params.get("wake"):
        max_size = float(params.get("max_size_mm") or 0.0)
        wake_ratio = float(params.get("wake_ratio") or 0.0)
        width_start = params.get("wake_width_start_c")
        width_end = params.get("wake_width_end_c")
        if width_start is None:
            width_start = params.get("wake_width_c", 0.0)
        if width_end is None:
            width_end = params.get("wake_width_c", 0.0)
        mesh_rows.extend([
            ("Wake refinement", "on (experimental)"),
            ("Wake length (× main chord)", _n(params.get("wake_length_c"), 4)),
            ("Wake start offset (× main chord)", _n(params.get("wake_start_c"), 4)),
            ("Wake start half-width (× main chord)", _n(width_start, 4)),
            ("Wake end half-width (× main chord)", _n(width_end, 4)),
            ("Wake transition thickness (× main chord)", _n(params.get("wake_thickness_c", 0.3), 4)),
            ("Wake cell size", f"{_n(wake_ratio * max_size)} mm ({_n(wake_ratio, 4)} × max cell size)"),
            ("Wake direction shift (°)", _num_text(params.get("wake_shift_deg", 0.0))),
        ])
    else:
        mesh_rows.append(("Wake refinement", "off"))
    mesh_rows.append(("MSH version", msh_version))
    lines.append("## Mesh")
    lines.append("")
    lines.append(_table(("Setting", "Value"), mesh_rows))
    lines.append("")

    # ---- full effective MeshParams --------------------------------------
    # Every dataclass field is rendered (defaulted from MeshParams when the
    # caller's params dict omits it) so a new knob cannot silently stop being
    # documented; tests/test_settings_doc.py loops dataclasses.fields.
    effective_rows = []
    for field in dataclasses.fields(mesher.MeshParams):
        value = params.get(field.name, field.default)
        if value is dataclasses.MISSING:
            value = field.default_factory() if field.default_factory is not dataclasses.MISSING else None
        effective_rows.append((f"`{field.name}`", _param_text(value)))
    lines.append("## Effective mesh parameters")
    lines.append("")
    lines.append(_table(("Parameter", "Effective value"), effective_rows))
    lines.append("")

    # ---- domain --------------------------------------------------------
    domain_rows = []
    for label, key in (("Inlet", "inlet_c"), ("Outlet", "outlet_c"), ("Top", "top_c"), ("Bottom", "bottom_c")):
        value = params.get(key)
        if value is not None:
            domain_rows.append((label, f"{_n(value, 5)} × chord ({_n(float(value) * chord, 5)} mm)"))
    lines.append("## Domain")
    lines.append("")
    lines.append(_table(("Edge", "Distance from the airfoil"), domain_rows))
    lines.append("")
    top_zone, bottom_zone = BOUNDARY_ZONES.get(boundary_mode, ("symmetry", "symmetry"))
    bottom_detail = (f"moving wall, {_n(flow.U)} m/s in +x" if boundary_mode == "ground_effect"
                     else bottom_zone)
    lines.append(f"Top/bottom boundary preset **{BOUNDARY_LABELS.get(boundary_mode, boundary_mode)}**:")
    lines.append(f"- Top zone: {top_zone}")
    lines.append(f"- Bottom zone: {bottom_detail}")
    lines.append("- Wall inflation layers: "
                 + ("top and bottom" if boundary_mode == "wind_tunnel"
                    else "bottom only" if boundary_mode == "ground_effect"
                    else "none (top and bottom remain symmetry)"))
    lines.append("")

    # ---- Fluent journal -------------------------------------------------
    journal_name = Path(result["fluent_journal"]).name if result and result.get("fluent_journal") else f"{base}.jou"
    speed, density, viscosity = (_n(flow.U, 15), _n(flow.rho, 15), _n(mu, 15))
    ti_text, ratio_text = _n(intensity, 4), _n(ratio, 4)
    journal_rows = [
        ("Launch", "Fluent 2026 R1, 2D double precision (`2ddp`), steady pressure-based defaults"),
        ("TUI version", "26.1"),
        ("Viscous model", "SST k–ω"),
        ("Air material", f"constant density {density} kg/m³, constant viscosity {viscosity} Pa·s"),
        ("Velocity inlet", f"{speed} m/s normal to the left inlet (+X), turbulence {ti_text} % / ratio {ratio_text}"),
        ("Pressure outlet", f"gauge pressure 0 Pa, turbulence {ti_text} % / ratio {ratio_text}"),
        ("Bottom wall (ground effect only)",
         f"moving wall, {speed} m/s in +x" if boundary_mode == "ground_effect"
         else f"not set by the journal ({BOUNDARY_LABELS.get(boundary_mode, boundary_mode)})"),
        ("Initialization", "hybrid"),
        ("Iteration cap", f"{fluent_journal.DEFAULT_ITERATIONS} (starts a run; not a convergence guarantee)"),
        ("Solution files", f"`{base}_solution.cas.h5` + `{base}_solution.dat.h5`, auto-numbered if they exist"),
    ]
    lines.append(f"## Fluent journal (`{journal_name}`)")
    lines.append("")
    lines.append(_table(("Setting", "Value"), journal_rows))
    lines.append("")
    lines.append("The journal sets none of the solver type, steady/transient switch or discretization schemes — "
                 "Fluent's pressure-based steady 2D defaults apply. No transient time step is written.")
    lines.append("")

    # ---- time-step reference -------------------------------------------
    if stack_length and stack_length > 0:
        ts = sizing.time_step_reference(flow.U, stack_length)
        lines.append("## Time-step reference (not written to the journal)")
        lines.append("")
        lines.append(_table(("Quantity", "Value"), [
            ("Stack length L (placed, chordwise)", f"{_n(ts['length_mm'], 6)} mm"),
            ("Convective time L/U", _time(ts["convective_time_s"])),
            ("Suggested Δt (100 steps per pass)", _time(ts["suggested_dt_s"])),
            ("Flush time (10 passes)", _time(ts["flush_time_s"])),
        ]))
        lines.append("")
        lines.append("Reference only: the steady journal has no time step; Fluent's pseudo-transient "
                     "method computes its own.")
        lines.append("")

    # ---- sweep context --------------------------------------------------
    if sweep:
        lines.append("## Sweep")
        lines.append("")
        sweep_rows = []
        if sweep.get("sweep_name"):
            sweep_rows.append(("Sweep folder", f"`sweeps/{sweep['sweep_name']}/`"))
        if sweep.get("knob"):
            sweep_rows.append(("Knob", sweep["label"]))
            sweep_rows.append(("Start", f"{_num_text(sweep['start'])}°"))
            sweep_rows.append(("Stop", f"{_num_text(sweep['stop'])}°"))
            sweep_rows.append(("Step", f"{_n(sweep['step'], 4)}°"))
            sweep_rows.append(("This case", f"{_num_text(sweep['value'])}°"))
        lines.append(_table(("Setting", "Value"), sweep_rows))
        lines.append("")
        lines.append("Every case in this sweep lives in the same folder and writes its own settings list beside its mesh.")
        lines.append("")

    # ---- result ---------------------------------------------------------
    if result:
        chop = result.get("passed") is True
        failed = [str(name) for name in (result.get("failed_gates") or [])]
        gate_text = "pass" if chop and not failed else "check" + (f" (failed: {', '.join(failed)})" if failed else "")
        result_rows = []
        if result.get("cells") is not None:
            parts = [f"quads {int(result.get('quads') or 0):,}",
                     f"triangles {int(result.get('triangles') or 0):,}"]
            if result.get("polygons"):
                parts.append(f"polygons {int(result['polygons']):,}")
            result_rows.append(("Cells", f"{int(result['cells']):,} ({' + '.join(parts)})"))
        if result.get("nodes") is not None:
            result_rows.append(("Nodes", f"{int(result['nodes']):,}"))
        if result.get("min_sj") is not None:
            result_rows.append(("Minimum scaled Jacobian", _n(result["min_sj"], 4)))
        if result.get("min_poly_sj") is not None:
            result_rows.append(("Minimum polygon scaled Jacobian", _n(result["min_poly_sj"], 4)))
        if result.get("poly_min_angle_deg") is not None:
            result_rows.append(("Smallest polygon angle", f"{_n(result['poly_min_angle_deg'], 4)}°"))
        for metric, label in (("core_edge_aspect_p95", "95th percentile"),
                              ("core_edge_aspect_p99", "99th percentile"),
                              ("core_edge_aspect_max", "maximum")):
            if result.get(metric) is not None:
                result_rows.append((f"Core edge aspect ratio ({label})", f"{_n(result[metric], 4)}:1"))
        if result.get("poly_sides_min") is not None:
            result_rows.append(("Polygon sides",
                                f"{result.get('poly_sides_min')} to {result.get('poly_sides_max')}"))
        if result.get("cell_types"):
            ct = result["cell_types"]
            result_rows.append(("Cell types", " · ".join(
                f"{name} {int(ct.get(key) or 0):,}"
                for key, name in (("tri", "tri"), ("quad", "quad"), ("penta", "penta"),
                                  ("hex", "hex"), ("septa", "septa"), ("octa", "octa")))))
        if result.get("inverted") is not None:
            result_rows.append(("Inverted cells", result["inverted"]))
        result_rows.append(("Quality gates", gate_text))
        if result.get("zones"):
            result_rows.append(("Zones", ", ".join(str(z) for z in result["zones"])))
        if result.get("size_mb") is not None:
            result_rows.append(("Mesh file size", f"{_n(result['size_mb'], 4)} MB"))
        lines.append("## Mesh result")
        lines.append("")
        lines.append(_table(("Quantity", "Value"), result_rows))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
