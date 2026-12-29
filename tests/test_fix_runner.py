"""Regression tests for runner/export/settings-doc hardening fixes."""
import ast
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from airmesh import (export_fluent, export_msh, fluent_journal, mesher, output,
                     placement, presets, runner, script_emit, settings_doc, sizing)


# ---------------------------------------------------------------- output
def test_number_lossless_and_integral_style():
    assert output._number(0.0) == "0"
    assert output._number(-2.5) == "m2p5"
    # Values that used to collide under :g now get distinct labels.
    assert output.sweep_label("aoa", 0.1, 0.3, 0.1) != output.sweep_label(
        "aoa", 0.10000000000000002, 0.3, 0.1)


def test_case_name_keeps_unique_suffix_with_long_base():
    base = "B" * 95
    names = {output.case_name(base, i, "stack_aoa", 2.5) for i in range(3)}
    names2 = {output.case_name(base, 3, "stack_aoa", 2.5 + 1e-15)}
    assert len(names) == 3
    assert names.isdisjoint(names2)
    for n in names | names2:
        assert len(n) <= output.MAX_SEGMENT
        assert "2p" in n


# ---------------------------------------------------------------- runner persistence
def test_persist_suppresses_case_rows_more_than_60(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "HISTORY", tmp_path / "jobs.json")
    parent = runner.Job(id="batchparent", kind="batch", status="done")
    assert runner._persist(parent) is True
    for i in range(65):
        child = runner.Job(id=f"batchparent-{i}", kind="case", status="done")
        assert runner._persist(child) is True
    rows = json.loads((tmp_path / "jobs.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in rows] == ["batchparent"]


def test_load_history_quarantines_corrupt_json(monkeypatch, tmp_path, capsys):
    hist = tmp_path / "jobs.json"
    hist.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(runner, "HISTORY", hist)
    assert runner.load_history() == 0
    quarantined = list(tmp_path.glob("jobs.json.corrupt-*"))
    assert len(quarantined) == 1
    assert "quarantined" in capsys.readouterr().err
    assert not hist.exists()

    # _persist recovers from corrupt JSON too and starts a fresh list.
    hist.write_text("[not a list]", encoding="utf-8")
    job = runner.Job(id="j1", kind="mesh", status="done")
    assert runner._persist(job) is True
    rows = json.loads(hist.read_text(encoding="utf-8"))
    assert [r["id"] for r in rows] == ["j1"]


def test_preserve_failed_attempt_copies_script_and_params(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "HISTORY", tmp_path / "runs" / "jobs.json")
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    (attempt / "case.py").write_text("print('x')\n")
    (attempt / "case_params.json").write_text("{}\n")
    (attempt / "case.msh").write_text("mesh")
    (attempt / "notes.txt").write_text("skip")
    runner._preserve_failed_attempt("job-1", attempt)
    dest = tmp_path / "runs" / "failed" / "job-1"
    assert (dest / "case.py").is_file()
    assert (dest / "case_params.json").is_file()
    assert not (dest / "case.msh").exists()
    assert not (dest / "notes.txt").exists()


def test_sweep_staging_removes_old_keeps_fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "HISTORY", tmp_path / "runs" / "jobs.json")
    staging = tmp_path / "runs" / "staging"
    staging.mkdir(parents=True)
    old_stage = staging / "airmesh-deadbeef-1"
    old_stage.mkdir()
    old_tofluent = staging / "airmesh-tofluent-deadbeef"
    old_tofluent.mkdir()
    fresh = staging / "airmesh-fresh-1"
    fresh.mkdir()
    past = time.time() - 7200
    for d in (old_stage, old_tofluent):
        os.utime(d, (past, past))
    runner._sweep_staging()
    assert not old_stage.exists()
    assert not old_tofluent.exists()
    assert fresh.exists()


def test_start_batch_validates_before_admission(monkeypatch):
    monkeypatch.setattr(runner, "_validate_element_count", lambda p: None)
    before = len(runner.JOBS)
    for batch in (
        {"knob": "bogus", "start": 0, "stop": 1, "step": 1},
        {"knob": "stack_aoa", "start": 0, "stop": 1, "step": 0},
        {"knob": "stack_aoa", "start": 0, "stop": 1000, "step": 1},
        {"knob": "stack_aoa", "start": True, "stop": 1, "step": 1},
        {"knob": "stack_aoa", "start": float("nan"), "stop": 1, "step": 1},
    ):
        with pytest.raises(ValueError):
            runner.start_batch({"batch": batch, "elements": []})
    assert len(runner.JOBS) == before


def test_finish_does_not_render_previews(tmp_path):
    msh = tmp_path / "a.msh"
    msh.write_bytes(b"mesh")
    params_doc = {"topology": "quadrilateral",
                  "_meta": {"chord_mm": 100.0, "le": [0.0, 0.0],
                            "station": 1.0,
                            "sizing": {"total_mm": 0.5, "dy1_mm": 0.01}}}
    out = runner._finish(runner.Job(id="j", kind="mesh"), msh, tmp_path,
                         "a", params_doc,
                         {"zones": [], "passed": True, "gates": [],
                          "quads": 1, "triangles": 0, "nodes": 4,
                          "inverted": 0})
    assert "crop" not in out and "overview" not in out and "preview_ok" not in out
    assert not (tmp_path / "previews").exists()


# ---------------------------------------------------------------- export
def test_export_fluent_makes_parent_and_validates_mode(tmp_path):
    xy = [[0, 0], [1, 0], [1, 1], [0, 1]]
    quads = [[0, 1, 2, 3]]
    boundary = {"inlet": [(0, 1)], "outlet": [(2, 3)],
                "top": [(1, 2)], "bottom": [(3, 0)]}
    dest = tmp_path / "new" / "sub" / "m_fluent.msh"
    export_fluent.write(dest, xy, quads, boundary, boundary_mode="ground_effect")
    assert dest.is_file()
    with pytest.raises(ValueError):
        export_fluent.write(tmp_path / "x.msh", xy, quads, boundary,
                            boundary_mode="bad")
    with pytest.raises(ValueError) as exc:
        export_fluent.write(tmp_path / "y.msh", xy, quads,
                            {**boundary, "mystery": [(0, 1)]})
    assert "inlet" in str(exc.value) and "outlet" in str(exc.value)


def test_export_msh_shared_validation_both_versions(tmp_path):
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    bad_quad = np.array([[0, 1, 2, 9]])
    for fn in (export_msh.write_msh22, export_msh.write_msh42):
        with pytest.raises(ValueError, match="outside"):
            fn(tmp_path / "bad.msh", xy, quads=bad_quad)


# ---------------------------------------------------------------- presets / cli
def test_presets_are_shared_and_cli_imports_them():
    assert settings_doc.BOUNDARY_LABELS is presets.BOUNDARY_LABELS
    assert fluent_journal.TURBULENCE_PRESETS is presets.TURBULENCE_PRESETS
    assert set(presets.BOUNDARY_MODES) == set(export_fluent.BOUNDARY_MODES)


# ---------------------------------------------------------------- settings_doc
def _render_doc(**over):
    flow = sizing.Flow(U=30.0, rho=1.225, T_c=15.0, chord_mm=100.0)
    spec = placement.ElementSpec(path="C:/data/BE122.dat", chord_mm=100.0, aoa_deg=2.5,
                                 dx_c=-0.1, dy_c=-1.2, pivot_frac=0.25, n_per_surface=30,
                                 spline=True)
    size = sizing.solve(flow, mode="yplus", y_plus=1.0, layers=16, growth=1.2)
    params = {
        "topology": "quadrilateral", "max_size_mm": 25.0, "min_size_mm": 0.02,
        "core_far_mult": 0.0, "cgrid_wake_columns": 10, "aspect_cap": 0.0,
        "channel_size_mm": 0.0, "channel_length_c": 1.0, "wake": False,
        "msh_version": "2.2", "inlet_c": 2.0, "outlet_c": 4.0, "top_c": 2.0,
        "bottom_c": 2.0, "layers": 16, "growth": 1.2, "wake_ratio": 0.2,
    }
    params.update(over)
    kwargs = dict(base="BE122_100mm",
                  payload={"elements": [{"chord_mm": 100.0, "stack_aoa": 0.0}],
                           "output": {"stack_name": "BE122_100mm"}},
                  specs=[spec], sizes=[size], params=params,
                  meta={"chord_mm": 100.0}, flow=flow, boundary_mode="free_air",
                  turbulence=(0.5, 5.0), stack_length=150.0)
    return settings_doc.render(**kwargs)


def test_settings_doc_meshparams_fields_drift():
    doc = _render_doc(cgrid_wake_guides=3, wake_thickness_c=0.4,
                      channel_size_mm=0.5, channel_length_c=3.0,
                      cgrid_wake_columns=12, msh_version="4.2", aspect_cap=8.0,
                      wake=True, wake_length_c=4.0, wake_start_c=0.1,
                      wake_width_start_c=0.2, wake_width_end_c=0.5,
                      wake_shift_deg=2.0)
    for f in dataclasses.fields(mesher.MeshParams):
        assert f.name in doc, f"MeshParams field {f.name} missing from settings doc"
    assert "Gmsh 5.0 → Fluent MSH 4.2" in doc
    assert "- Spline density:" in doc
    assert f"| Iteration cap | {fluent_journal.DEFAULT_ITERATIONS} " in doc
    assert "Wake transition thickness (× main chord)" in doc


# ---------------------------------------------------------------- script_emit
def test_script_emit_compiles_and_params_roundtrip(tmp_path):
    params = {"topology": "quadrilateral", "max_size_mm": 25.0, "layers": 16,
              "msh_version": "2.2", "wake": False}
    elems = [np.array([[0.0, 0.0], [100.0, 0.0], [50.0, 8.0]])]
    path = script_emit.emit(tmp_path / "case.py", name="case", params=params,
                            elements=elems, project_root=tmp_path)
    src = path.read_text(encoding="utf-8")
    compile(src, str(path), "exec")
    tree = ast.parse(src)
    node = next(n for n in tree.body
                if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "PARAMS" for t in n.targets))
    assert ast.literal_eval(node.value) == params
