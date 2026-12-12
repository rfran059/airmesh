"""A mesh with inverted cells must never be reported as a success."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from airmesh import runner

MAIN = Path(os.path.expanduser("~")) / "Downloads" / "naca2405.txt"

pytestmark = pytest.mark.skipif(not MAIN.exists(), reason="sample file missing")


def _payload(outdir: Path) -> dict:
    return {
        "elements": [{"path": str(MAIN), "name": "main", "chord_mm": 200.0, "aoa_deg": 3.0,
                      "dx_c": 0.0, "dy_c": 0.0, "pivot_frac": 0.25, "n_per_surface": 40,
                      "te_gap_c": 0.0, "stack_aoa": 0.0}],
        "flow": {"U": 30, "rho": 1.225, "T_c": 15},
        "sizing": {"mode": "yplus", "y_plus": 1.0, "layers": 10, "growth": 1.2},
        "mesh": {"topology": "quad", "curve_mode": "points", "max_size_mm": 30,
                 "min_size_mm": 0.05, "curvature_points": 24, "wake": False, "domain": "rect"},
        "output": {"dir": str(outdir), "base_name": "case"},
        "station": 0.3,
    }


def test_inverted_cells_report_error_not_done(monkeypatch, tmp_path):
    def fake_run(job, script, outdir, base):
        (outdir / f"{base}.msh").write_text("stub")
        return outdir / f"{base}.msh", {"inverted": 4, "quads": 10, "tris": 0, "zones": ["fluid"]}

    def fake_finish(job, msh, outdir, base, doc, metrics):
        return {"inverted": 4, "quads": 10, "triangles": 0, "zones": ["fluid"],
                "min_sj": 0.01, "passed": False, "gates": [], "warnings": []}

    monkeypatch.setattr(runner, "_run_script", fake_run)
    monkeypatch.setattr(runner, "_finish", fake_finish)

    job = runner.Job(id="inv", kind="mesh")
    runner.run_job(job, _payload(tmp_path))
    assert job.status == "error", f"status was {job.status!r}, expected error"
    assert "inverted" in (job.error or "").lower()
