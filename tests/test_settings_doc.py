"""Unit tests for the readable settings record (airmesh/settings_doc.py)."""
import numpy as np
import pytest

from airmesh import placement, settings_doc, sizing

FLOW = sizing.Flow(U=30.0, rho=1.225, T_c=15.0, chord_mm=100.0)


def base_params(**over):
    params = {
        "topology": "quadrilateral", "max_size_mm": 25.0,
        "min_size_mm": 0.02, "core_far_mult": 0.0,
        "cgrid_wake_columns": 10,
        "aspect_cap": 0.0, "channel_size_mm": 0.0, "channel_length_c": 1.0,
        "wake": False, "msh_version": "2.2",
        "inlet_c": 2.0, "outlet_c": 4.0, "top_c": 2.0, "bottom_c": 2.0,
        "layers": 16, "growth": 1.2, "wake_ratio": 0.2, "wake_length_c": 2.0,
        "wake_start_c": 0.0, "wake_width_c": 0.25, "wake_width_start_c": 0.25,
        "wake_width_end_c": 0.3, "wake_shift_deg": 0.0,
    }
    params.update(over)
    return params


def render(**over):
    spec = placement.ElementSpec(path="C:/data/BE122.dat", chord_mm=100.0, aoa_deg=2.5,
                                 dx_c=-0.1, dy_c=-1.2, pivot_frac=0.25, n_per_surface=30,
                                 spline=True)
    size = sizing.solve(FLOW, mode="yplus", y_plus=1.0, layers=16, growth=1.2)
    payload = {"elements": [{"chord_mm": 100.0, "stack_aoa": 0.0}],
               "output": {"stack_name": "BE122_100mm"}}
    kwargs = dict(
        base="BE122_100mm", payload=payload, specs=[spec], sizes=[size],
        params=base_params(), meta={"chord_mm": 100.0}, flow=FLOW,
        boundary_mode="free_air", turbulence=(0.5, 5.0), stack_length=150.0,
    )
    kwargs.update(over)
    return settings_doc.render(**kwargs)


def test_render_lists_flow_sizing_elements_and_mesh():
    doc = render()
    assert doc.startswith("# Airmesh settings — BE122_100mm")
    assert "Bundle folder: `BE122_100mm/`" in doc
    for expected in (
        "| Freestream velocity U | 30 m/s |",
        "| Air density ρ | 1.225 kg/m³ |",
        "| Air temperature | 15 °C (288.15 K) |",
        "| Wing position preset | Custom values — 0.5 % / 5 |",
        "| Top/bottom boundary (mesh + Fluent) | free air — symmetry top and bottom |",
        "| Target y⁺ | 1 |",
        "| Layers | 16 |",
        "| Growth rate | 1.2 |",
        "### Element 1 — `BE122.dat`",
        "- Chord: 100 mm",
        "- Angle of attack: 2.5°",
        "- Section orientation: auto — invert camber for downforce",
        "- Position: absolute — offset x -0.1 × main chord, offset y -1.2 × main chord",
        "- Rotation centre: 0.25 × own chord",
        "- Surface points: 30 (nose clustering 0.8)",
        "- Trailing edge: closed · gap 0 × chord",
        "- Smooth outline: on",
        "| Topology | C-grid + quad-dominant core (`quadrilateral`) |",
        "| Layers | built as C-grid geometry (wall strips, tail fans, nose guides) |",
        "| Max cell size | 25 mm |",
        "| Min cell size | 0.02 mm |",
        "| Core start size (× last layer) | auto (0) |",
        "| Fan sectors | 10 |",
        "| Channel cell size | off (0 mm) |",
        "| Wake refinement | off |",
        "| MSH version | 2.2 |",
        "| Inlet | 2 × chord (200 mm) |",
        "| Outlet | 4 × chord (400 mm) |",
        "| Top | 2 × chord (200 mm) |",
        "| Bottom | 2 × chord (200 mm) |",
        "- Top zone: symmetry",
        "- Bottom zone: symmetry",
        "| Velocity inlet | 30 m/s normal to the left inlet (+X), turbulence 0.5 % / ratio 5 |",
        "| Pressure outlet | gauge pressure 0 Pa, turbulence 0.5 % / ratio 5 |",
        "| Initialization | hybrid |",
        "| Iteration cap | 300 (starts a run; not a convergence guarantee) |",
        "No transient time step is written.",
        "| Stack length L (placed, chordwise) | 150 mm |",
        "| Convective time L/U | 5 ms |",
        "| Suggested Δt (100 steps per pass) | 50 µs |",
        "| Flush time (10 passes) | 50 ms |",
    ):
        assert expected in doc, expected
    assert "Front-wing note" not in doc
    assert "## Mesh result" not in doc        # result omitted when none supplied
    assert len(doc.splitlines()) > 60


def test_front_wing_hint_only_for_a_short_inlet_run():
    near = render(turbulence=(1.0, 10.0), params=base_params(inlet_c=2.0))
    assert "| Wing position preset | Front wing — clean air — 1 % / 10 |" in near
    assert "Front-wing note: the inlet sits 2 chords upstream (< 5)" in near
    assert "0.5 % / 5" in near
    far = render(turbulence=(1.0, 10.0), params=base_params(inlet_c=10.0))
    assert "Front wing — clean air" in far
    assert "Front-wing note" not in far
    rear = render(turbulence=(4.0, 15.0))
    assert "| Wing position preset | Rear wing — wake air — 4 % / 15 |" in rear
    assert "Front-wing note" not in rear


@pytest.mark.parametrize(("intensity", "ratio", "name"), [
    (1.0, 10.0, "Front wing — clean air"),
    (4, 15, "Rear wing — wake air"),
    (0.5, 5.0, "Custom values"),
    (3.0, 20.0, "Custom values"),
])
def test_preset_name(intensity, ratio, name):
    assert settings_doc.preset_name(intensity, ratio) == name


def test_old_topology_names_map_onto_cgrid_modes():
    doc = render(params=base_params(topology="quad", cgrid_wake_columns=16))
    assert "| Topology | C-grid + quad-dominant core (`quadrilateral`) |" in doc
    assert "| Fan sectors | 16 |" in doc
    tri = render(params=base_params(topology="cgrid"))
    assert "C-grid + triangular core (`triangular`)" in tri
    poly = render(params=base_params(topology="polyhedral", msh_version="4.2"),
                  result={"msh": "BE122.msh"})
    for expected in (
        "| Topology | C-grid + polyhedral (4-8 sided polygon) core (`polyhedral`) |",
        "| Core cells | convex polygons, 4-8 sides (triangles agglomerated) |",
        "| MSH version | 4.2 |",
        "Gmsh MSH 4.2 mesh — polygon/quad/triangle cells",
    ):
        assert expected in poly, expected


def test_hexagonal_topology_label_and_core_cells_row():
    doc = render(params=base_params(topology="hexagonal", msh_version="4.2"),
                 result={"msh": "BE122.msh"})
    for expected in (
        "| Topology | C-grid + hexagon-dominant polygonal core (`hexagonal`) |",
        "| Core cells | hexagon-dominant convex polygons, 4-8 sides (dual of the triangulated quad core) |",
        "| MSH version | 4.2 |",
    ):
        assert expected in doc, expected


def test_wake_rows_and_relative_element_placement():
    wake = render(params=base_params(topology="cgrid", wake=True, channel_size_mm=0.5,
                                     channel_length_c=1.5))
    for expected in (
        "| Wake refinement | on (experimental) |",
        "| Wake length (× main chord) | 2 |",
        "| Wake start offset (× main chord) | 0 |",
        "| Wake start half-width (× main chord) | 0.25 |",
        "| Wake end half-width (× main chord) | 0.3 |",
        "| Wake cell size | 5 mm (0.2 × max cell size) |",
        "| Wake direction shift (°) | 0 |",
        "| Channel cell size | 0.5 mm |",
        "| Channel reach (× main chord) | 1.5 |",
        "C-grid + triangular core (`triangular`)",
        "| Fan sectors | 10 |",
    ):
        assert expected in wake, expected
    flap = placement.ElementSpec(path="C:/data/flap.dat", chord_mm=70.0, aoa_deg=-5.0,
                                 dx_c=0.15, dy_c=0.05, mode="relative", anchor="tail",
                                 mirror=True, spline=False, close_te=False, te_gap_c=0.01)
    spec = placement.ElementSpec(path="C:/data/main.dat", chord_mm=100.0, mirror=None)
    size = sizing.solve(FLOW, mode="yplus", y_plus=1.0)
    doc = render(specs=[spec, flap], sizes=[size, sizing.solve(FLOW, mode="yplus", y_plus=1.0)])
    assert "- Section orientation: as drawn in the file" in doc
    assert "- Section orientation: forced inverted (downforce)" in doc
    assert ("relative to element 1 — gap x 0.15 × previous chord, gap y 0.05 × previous chord, "
            "tail-to-front (previous TE → LE)") in doc
    assert "- Trailing edge: open · gap 0.01 × chord" in doc
    assert "- Smooth outline: off" in doc
    assert "| 2 | `flap.dat` | 70 |" in doc


def test_stack_length_and_cell_escaping():
    points = [np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 5.0]]),
              np.array([[80.0, -30.0], [150.0, -20.0], [120.0, -10.0]])]
    assert settings_doc.stack_length_mm(points) == pytest.approx(150.0)
    assert settings_doc._cell("a|b\nc") == "a\\|b c"


def test_ground_effect_and_wind_tunnel_rows():
    ground = render(boundary_mode="ground_effect", turbulence=(4.0, 15.0))
    assert "- Bottom zone: moving wall, 30 m/s in +x" in ground
    assert "| Bottom wall (ground effect only) | moving wall, 30 m/s in +x |" in ground
    tunnel = render(boundary_mode="wind_tunnel")
    assert "- Top zone: no-slip wall" in tunnel and "- Bottom zone: no-slip wall" in tunnel
    assert "not set by the journal (wind tunnel — no-slip walls top and bottom)" in tunnel


def test_sweep_context_with_case_value():
    payload = {"elements": [{"chord_mm": 100.0, "stack_aoa": 2.0, "aoa_deg": 0.0}],
               "output": {"stack_name": "BE122_100mm",
                          "sweep_name": "sweep_stack_aoa_0_to_2_step2"},
               "batch": {"knob": "stack_aoa", "start": 0, "stop": 2, "step": 2}}
    doc = render(payload=payload)
    for expected in (
        "Bundle folder: `BE122_100mm/sweeps/sweep_stack_aoa_0_to_2_step2/`",
        "## Sweep",
        "| Sweep folder | `sweeps/sweep_stack_aoa_0_to_2_step2/` |",
        "| Knob | stack AoA (all elements) |",
        "| Start | 0° |", "| Stop | 2° |", "| Step | 2° |", "| This case | 2° |",
        "- Sweep knob stack AoA (all elements) this case: 2°",
        "- Stack AoA (rotates the whole stack): 2°",
    ):
        assert expected in doc, expected


def test_polyhedral_result_rows_report_polygons():
    doc = render(params=base_params(topology="polyhedral", msh_version="4.2", **_noop()),
                 result={"cells": 1200, "quads": 900, "triangles": 0, "polygons": 300,
                         "nodes": 2600, "min_sj": 0.402, "min_poly_sj": 0.61,
                         "poly_min_angle_deg": 45.2, "poly_sides_min": 4,
                         "poly_sides_max": 7, "inverted": 0, "gates": []})
    for expected in ("| Cells | 1,200 (quads 900 + triangles 0 + polygons 300) |",
                     "| Minimum polygon scaled Jacobian | 0.61 |",
                     "| Smallest polygon angle | 45.2° |",
                     "| Polygon sides | 4 to 7 |"):
        assert expected in doc, expected


def test_result_rows_show_cell_type_counts():
    doc = render(params=base_params(topology="hexagonal", msh_version="4.2"),
                 result={"cell_types": {"tri": 0, "quad": 3973, "penta": 525,
                                        "hex": 3208, "septa": 285, "octa": 45}})
    assert ("| Cell types | tri 0 · quad 3,973 · penta 525 · hex 3,208 · "
            "septa 285 · octa 45 |") in doc


def _noop():
    return {}
