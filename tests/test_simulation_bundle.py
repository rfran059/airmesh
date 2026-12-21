import csv
from pathlib import Path

import numpy as np
import pytest

from airmesh import cgrid_blocks, fluent_journal, output, runner, sizing


def test_stack_plan_keeps_artifacts_together(tmp_path):
    plan = output.resolve({"output": {"layout": "stack", "dir": str(tmp_path),
                                     "base_name": "Main + Flap"}})
    assert plan.msh == tmp_path / "Main_+_Flap" / "Main_+_Flap.msh"
    assert plan.fluent_msh.parent == plan.journal.parent == plan.msh.parent
    assert plan.journal.name == "Main_+_Flap.jou"
    assert plan.want_fluent


def test_graded_side_preserves_seam_interval_and_endpoint():
    start, end = np.array([1., 2.]), np.array([4., 6.])
    points = cgrid_blocks._graded(start, end, 8, first_gap=0.73)
    assert np.linalg.norm(points[1] - start) == pytest.approx(0.73)
    assert points[-1] == pytest.approx(end)


def test_stack_plan_rejects_redirected_stack_folder(tmp_path):
    root, outside = tmp_path / "output", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    try:
        (root / "stack").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable")
    with pytest.raises(ValueError, match="redirect"):
        output.resolve({"output": {"layout": "stack", "dir": str(root),
                                  "base_name": "stack"}})
    assert not list(outside.iterdir())


@pytest.mark.parametrize(("raw", "safe"), [("CON.txt", "_CON.txt"),
                                            ("COM¹", "_COM¹"),
                                            ("a\tb\nc", "a_b_c"),
                                            ("x" * 89 + ".overflow", "x" * 89)])
def test_stack_names_survive_windows_path_rules(tmp_path, raw, safe):
    assert output.stack_directory(tmp_path, raw).name == safe


def setup(tmp_path):
    foil = tmp_path / "sample.dat"
    x = (1 + np.cos(np.linspace(0, np.pi, 50))) / 2
    y = 0.12 * x**0.5 * (1 - x)
    np.savetxt(foil, np.column_stack((np.r_[x, x[-2::-1]], np.r_[y, -y[-2::-1]])))
    return {
        "elements": [{"path": str(foil), "chord_mm": 100, "n_per_surface": 35}],
        "mesh": {"topology": "cgrid", "max_size_mm": 25, "boundary_mode": "ground_effect"},
        "sizing": {"mode": "yplus", "layers": 6},
        "flow": {"U": 27.3, "rho": 1.19, "mu": 1.801e-5,
                 "turbulence_intensity_pct": 4, "turbulent_viscosity_ratio": 15},
        "output": {"layout": "stack", "dir": str(tmp_path / "output"), "base_name": "Main + Flap"},
    }


def test_single_run_delivers_registered_fluent_mesh_and_journal(tmp_path):
    payload = setup(tmp_path)
    job = runner.Job(id="single-bundle", kind="mesh")
    runner.run_job(job, payload)
    assert job.status == "done", job.error
    stack = tmp_path / "output" / "Main_+_Flap"
    assert {p.name for p in stack.iterdir() if p.is_file()} == {
        "Main_+_Flap.msh", "Main_+_Flap_fluent.msh", "Main_+_Flap.jou",
        "Main_+_Flap_settings.md",
    }
    for key in ("msh", "fluent_msh", "fluent_journal", "settings_md"):
        owned = Path(job.artifacts[key])
        assert owned == Path(job.result[key])
        assert owned.parent == stack / ".jobs" / job.id
        assert owned.read_bytes() == (stack / owned.name).read_bytes()
    journal = Path(job.artifacts["fluent_journal"]).read_text(encoding="utf-8")
    assert Path(job.artifacts["fluent_msh"]).as_posix() in journal
    assert "vmag no 27.3" in journal
    assert "constant 1.19" in journal
    assert journal.count("turb-intensity 4 turb-viscosity-ratio 15") == 2
    assert "4% turbulence/15 viscosity ratio" in journal

    settings = Path(job.artifacts["settings_md"]).read_text(encoding="utf-8")
    assert settings.startswith("# Airmesh settings — Main_+_Flap")
    for phrase in (
        "## Files", "## Flow and turbulence", "## Boundary-layer sizing", "## Elements",
        "## Mesh", "## Domain", "## Fluent journal", "## Time-step reference",
        "## Mesh result",
        "| Freestream velocity U | 27.3 m/s |",
        "| Air density ρ | 1.19 kg/m³ |",
        "| Inlet/outlet turbulence intensity | 4 % |",
        "| Wing position preset | Rear wing — wake air — 4 % / 15 |",
        "| Top/bottom boundary (Fluent) | ground effect — moving wall bottom, symmetry top |",
        "| Layers | 6 |",
    ):
        assert phrase in settings, phrase
    for phrase in (
        "`Main_+_Flap.msh`", "`Main_+_Flap_fluent.msh`", "`Main_+_Flap.jou`",
        "`Main_+_Flap_settings.md`", "`sample.dat`", "Chord: 100 mm",
        "Angle of attack: 0°",
        "- Section orientation: auto — invert camber for downforce",
        "- Position: absolute — offset x 0 × main chord, offset y 0 × main chord",
        "- Surface points: 35 (nose clustering 1)", "- Trailing edge: closed · gap 0 × chord",
        "- Smooth outline: off",   # payload omits the spline switch -> import points
        "C-grid + triangular core (`cgrid`)", "| Max cell size | 25 mm |",
        "| Inlet | 2 × chord (200 mm) |", "| Outlet | 4 × chord (400 mm) |",
        "- Top zone: symmetry", "- Bottom zone: moving wall, 27.3 m/s in +x",
        "| Velocity inlet | 27.3 m/s normal to the left inlet (+X), turbulence 4 % / ratio 15 |",
        "| Viscous model | SST k–ω |", "| Iteration cap | 300 ",
        "| Quality gates | pass |", "| Stack length L (placed, chordwise) |",
    ):
        assert phrase in settings, phrase
    for line in settings.splitlines():
        assert not line.strip().startswith("| ---") or line.count("---") >= 1

    runner.JOBS.clear()
    runner.load_history()
    restored = runner.JOBS[job.id]
    assert restored.artifacts["fluent_journal"] == job.artifacts["fluent_journal"]
    assert restored.artifacts["settings_md"] == job.artifacts["settings_md"]


def test_bundle_rolls_back_after_journal_publish_failure(tmp_path, monkeypatch):
    payload = setup(tmp_path)
    plan = output.resolve(payload)
    stage = tmp_path / "stage"
    stage.mkdir()
    destinations = {"msh": plan.msh, "fluent_msh": plan.fluent_msh,
                    "fluent_journal": plan.journal, "settings_md": plan.settings}
    staged = {}
    for key, shared in destinations.items():
        shared.write_text(f"previous {key}")
        src = stage / shared.name
        src.write_text(f"new {key}")
        staged[key] = str(src)

    publish = output.publish_shared

    def fail_after_replace(src, dest, *args, **kwargs):
        result = publish(src, dest, *args, **kwargs)
        if dest == plan.journal:
            raise OSError("journal installation failed")
        return result

    monkeypatch.setattr(output, "publish_shared", fail_after_replace)
    job = runner.Job(id="bundle-rollback", kind="mesh")
    with pytest.raises(OSError, match="journal installation failed"):
        runner._publish_artifacts(job, plan, staged)
    assert not job.artifacts
    assert not list((plan.mesh_dir / ".jobs" / job.id).glob("*"))
    for key, shared in destinations.items():
        assert shared.read_text() == f"previous {key}"


def test_bundle_rolls_back_when_settings_publish_fails(tmp_path, monkeypatch):
    payload = setup(tmp_path)
    plan = output.resolve(payload)
    stage = tmp_path / "stage"
    stage.mkdir()
    destinations = {"msh": plan.msh, "fluent_msh": plan.fluent_msh,
                    "fluent_journal": plan.journal, "settings_md": plan.settings}
    staged = {}
    for key, shared in destinations.items():
        shared.write_text(f"previous {key}")
        src = stage / shared.name
        src.write_text(f"new {key}")
        staged[key] = str(src)

    publish = output.publish_shared

    def fail_after_replace(src, dest, *args, **kwargs):
        result = publish(src, dest, *args, **kwargs)
        if dest == plan.settings:
            raise OSError("settings installation failed")
        return result

    monkeypatch.setattr(output, "publish_shared", fail_after_replace)
    job = runner.Job(id="bundle-settings-rollback", kind="mesh")
    with pytest.raises(OSError, match="settings installation failed"):
        runner._publish_artifacts(job, plan, staged)
    assert not job.artifacts
    assert not list((plan.mesh_dir / ".jobs" / job.id).glob("*"))
    for key, shared in destinations.items():
        assert shared.read_text() == f"previous {key}"


@pytest.mark.parametrize("mode", ["free_air", "ground_effect", "wind_tunnel"])
def test_journal_configures_and_starts_fluent_without_exiting(tmp_path, mode):
    mesh = tmp_path / "space here" / "wing_fluent.msh"
    flow = sizing.Flow(U=27.3, rho=1.19, T_c=12)
    journal = fluent_journal.render(mesh, tmp_path / "wing_solution", flow, mode)
    assert '/file/set-tui-version "26.1"' in journal
    assert f'"{mesh.as_posix()}"' in journal
    assert f'"{mesh.name}"' in journal
    assert f"constant {flow.viscosity():.15g}" in journal
    assert ("motion-bc-moving vmag no 27.3 ni 1 nj 0" in journal) == (mode == "ground_effect")
    assert journal.index('/solve/initialize/hyb-initialization') < journal.index('/solve/iterate 300')
    assert journal.count("turb-intensity 1 turb-viscosity-ratio 10") == 2
    assert '/file/write-case-data' in journal
    assert '/exit' not in journal


def test_journal_writes_selected_turbulence_values(tmp_path):
    mesh = tmp_path / "wing_fluent.msh"
    flow = sizing.Flow(U=30.0)
    journal = fluent_journal.render(mesh, tmp_path / "wing_solution", flow, "free_air",
                                    turbulence_intensity_pct=0.5,
                                    turbulent_viscosity_ratio=5.0)
    assert journal.count("turb-intensity 0.5 turb-viscosity-ratio 5") == 2
    assert "0.5% turbulence/5 viscosity ratio" in journal


@pytest.mark.parametrize(("keywords", "message"), [
    ({"turbulence_intensity_pct": 0}, "turbulence intensity"),
    ({"turbulence_intensity_pct": 50.5}, "turbulence intensity"),
    ({"turbulence_intensity_pct": float("nan")}, "turbulence intensity"),
    ({"turbulent_viscosity_ratio": 0}, "turbulent viscosity ratio"),
    ({"turbulent_viscosity_ratio": 1000.5}, "turbulent viscosity ratio"),
    ({"turbulent_viscosity_ratio": float("inf")}, "turbulent viscosity ratio"),
])
def test_journal_rejects_unphysical_turbulence(tmp_path, keywords, message):
    with pytest.raises(ValueError, match=message):
        fluent_journal.render(tmp_path / "wing_fluent.msh", tmp_path / "wing_solution",
                              sizing.Flow(U=30.0), "free_air", **keywords)


def test_parse_turbulence_defaults_and_validation():
    assert fluent_journal.parse_turbulence(None) == (1.0, 10.0)
    assert fluent_journal.parse_turbulence({}) == (1.0, 10.0)
    assert fluent_journal.parse_turbulence({"turbulence_intensity_pct": 3,
                                            "turbulent_viscosity_ratio": 20}) == (3.0, 20.0)
    for bad in (0, -0.1, float("nan"), float("inf"), 51, True, "loud"):
        with pytest.raises(ValueError, match="flow.turbulence_intensity_pct"):
            fluent_journal.parse_turbulence({"turbulence_intensity_pct": bad})
    for bad in (0, -1, float("nan"), float("inf"), 1001, False, "loud"):
        with pytest.raises(ValueError, match="flow.turbulent_viscosity_ratio"):
            fluent_journal.parse_turbulence({"turbulent_viscosity_ratio": bad})


def test_stack_sweep_groups_all_three_artifacts_and_lists_them(tmp_path):
    payload = setup(tmp_path)
    payload["output"]["stack_name"] = "Named Stack"
    payload["batch"] = {"knob": "stack_aoa", "start": 0, "stop": 2, "step": 2}
    job = runner.Job(id="sweep-bundle", kind="batch")
    runner._run_batch(job, payload)
    assert job.status == "done", job.error
    folder = output.resolve(payload).mesh_dir / "sweeps" / "sweep_stack_aoa_0_to_2_step2"
    assert folder.parent.parent.name == "Named_Stack"
    rows = list(csv.DictReader((folder / "Main_+_Flap_manifest.csv").read_text().splitlines()))
    assert len(rows) == 2
    assert len(list(folder.glob("*.jou"))) == 2
    for row in rows:
        for key in ("msh", "fluent_msh", "fluent_journal", "settings"):
            assert row[key] == Path(row[key]).name
            assert (folder / row[key]).is_file()
        assert row["settings"].endswith("_settings.md")
        assert row["boundary_mode"] == "ground_effect"
    assert len(list(folder.glob("*_settings.md"))) == 2
    first_settings = (folder / rows[0]["settings"]).read_text(encoding="utf-8")
    assert "## Sweep" in first_settings
    assert "| Knob | stack AoA (all elements) |" in first_settings
    assert "| This case | 0° |" in first_settings
    assert "| Ground effect" not in first_settings
    assert "## Mesh result" in first_settings
    second_settings = (folder / rows[1]["settings"]).read_text(encoding="utf-8")
    assert "| This case | 2° |" in second_settings
    assert "- Stack AoA (rotates the whole stack): 2°" in second_settings
