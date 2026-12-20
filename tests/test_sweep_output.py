"""A real sweep: two cases, labelled folders, a mesh and a Fluent mesh in each."""

import csv
from pathlib import Path

import pytest

from airmesh import runner

FOIL = (Path.home() / 'Documents/Highlander Racing/26E-Aerodynamics/Wing Coords'
        / 'xflr5/BE122 125.dat')


def payload(tmp, fluent=True):
    spec = {"path": str(FOIL), "chord_mm": 100, "n_per_surface": 60,
            "dx_c": 0, "dy_c": 0, "aoa_deg": 0, "pivot_frac": 0}
    return {
        "elements": [spec],
        "mesh": {"topology": "quad", "max_size_mm": 16, "min_size_mm": .02},
        "sizing": {"mode": "yplus", "y_plus": 1.5, "layers": 6, "growth": 1.2},
        "flow": {"U": 15},
        "output": {"dir": str(tmp), "base_name": "case"},
        "batch": {"knob": "stack_aoa", "start": 0, "stop": 2, "step": 2, "fluent": fluent},
    }


@pytest.mark.skipif(not FOIL.is_file(), reason='local Highlander Racing section not available')
@pytest.mark.parametrize('fluent', [True, False])
def test_sweep_writes_labelled_mesh_and_fluent_folders(tmp_path, fluent):
    job = runner.Job(id=f"sweep-test-{int(fluent)}", kind="batch")
    runner._run_batch(job, payload(tmp_path, fluent))
    assert job.status == "done", job.error

    label = "sweep_stack_aoa_0_to_2_step2"
    mesh_dir, native_dir = (tmp_path / "mesh" / "sweeps" / label,
                            tmp_path / "fluent" / "sweeps" / label)
    assert mesh_dir.is_dir()

    meshes = sorted(mesh_dir.glob("*.msh"))
    assert len(meshes) == 2, meshes
    rows = list(csv.DictReader((mesh_dir / "case_manifest.csv").open(encoding="utf-8")))
    assert len(rows) == 2
    assert all(r["gates_pass"] == "True" for r in rows)
    assert all(r["boundary_mode"] == "free_air" for r in rows)

    if fluent:
        natives = sorted(native_dir.glob("*_fluent.msh"))
        assert len(natives) == 2, natives
        assert {p.name for p in natives} == {p.stem + "_fluent.msh" for p in meshes}
        assert all(Path(r["fluent_msh"]).is_file() for r in rows)
    else:
        assert not native_dir.exists() or not list(native_dir.glob("*.msh"))
        assert all(r["fluent_msh"] in ("", "None") for r in rows)
