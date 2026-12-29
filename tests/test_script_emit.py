"""The per-case script emitted by airmesh must be valid Python whose embedded
parameters and positioned contours round-trip exactly."""

from __future__ import annotations

import compileall
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from airmesh import mesher, script_emit
from helpers import ROOT, sharp_section


def _params(**over) -> dict:
    base = dict(topology="triangular", dy1_mm=0.0125, growth=1.2, layers=8,
                max_size_mm=25.0, min_size_mm=0.02, curve_mode="points",
                cgrid_wake_columns=12, cgrid_wake_guides=0, wake=False,
                domain="rect", inlet_c=2.0, outlet_c=4.0, top_c=2.0,
                bottom_c=2.0, boundary_mode="free_air", msh_version="2.2")
    base.update(over)
    return base


def _elements():
    return [sharp_section(), np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 4.0],
                                       [0.0, 4.0]])]


def test_emitted_script_compiles(tmp_path):
    path = script_emit.emit(tmp_path / "case.py", name="case", params=_params(),
                            elements=_elements(), project_root=ROOT)
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    compile(text, str(path), "exec")
    # py_compile/compileall agrees the file is importable source.
    assert compileall.compile_file(str(path), quiet=1) is True


def test_params_and_coordinates_round_trip(tmp_path):
    params = _params()
    elements = _elements()
    path = script_emit.emit(tmp_path / "case.py", name="case", params=params,
                            elements=elements, project_root=ROOT)
    ns = {"__name__": "emitted_case", "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    assert ns["PARAMS"] == params
    assert len(ns["ELEMENTS"]) == len(elements)
    for got, want in zip(ns["ELEMENTS"], elements):
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)


def test_main_passes_embedded_params_to_mesher(tmp_path, monkeypatch, capsys):
    params = _params(topology="quadrilateral", dy1_mm=0.0095, layers=12,
                     element_dy1_mm=None)
    elements = _elements()
    path = script_emit.emit(tmp_path / "roundtrip.py", name="roundtrip",
                            params=params, elements=elements, project_root=ROOT)
    ns = {"__name__": "emitted_case", "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)

    seen = {}

    class FakeMesher:
        @staticmethod
        def MeshParams(**kwargs):
            seen["params"] = kwargs
            return SimpleNamespace(**kwargs)

        @staticmethod
        def build_and_write(contours, mesh_params, out):
            seen["elements"] = [np.asarray(c).copy() for c in contours]
            seen["out"] = Path(out)
            return SimpleNamespace(metrics={"inverted": 0, "quads": 8},
                                   passed=True, gates=[{"name": "ok", "ok": True}],
                                   warnings=[])

        @staticmethod
        def inspect(out):
            return {"zones": ["fluid"]}

    ns["mesher"] = FakeMesher
    assert ns["main"]() == 0
    assert seen["params"] == params
    assert seen["out"] == path.with_suffix(".msh")
    for got, want in zip(seen["elements"], elements):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith("AIRMESH_RESULT ")
    payload = json.loads(line[len("AIRMESH_RESULT "):])
    assert payload["quads"] == 8 and payload["passed"] is True
    assert payload["zones"] == ["fluid"]


def test_emitted_project_root_is_the_repository(tmp_path):
    path = script_emit.emit(tmp_path / "c.py", name="c", params=_params(),
                            elements=_elements(), project_root=ROOT)
    text = path.read_text(encoding="utf-8")
    assert f'PROJECT = Path(r"{ROOT}")' in text
    assert "sys.path.insert(0, str(PROJECT))" in text
    assert path.with_suffix(".msh").name == "c.msh"


def test_emit_rejects_nothing_for_plain_mesh_params(tmp_path):
    """MeshParams.__dict__ (the runner's exact params source) round-trips."""
    param_obj = mesher.MeshParams(topology="triangular", dy1_mm=0.01, layers=8,
                                  growth=1.2, max_size_mm=25.0, min_size_mm=0.02)
    params = param_obj.__dict__.copy()
    path = script_emit.emit(tmp_path / "p.py", name="p", params=params,
                            elements=_elements(), project_root=ROOT)
    ns = {"__name__": "emitted_case", "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    assert ns["PARAMS"] == params
    rebuilt = mesher.MeshParams(**ns["PARAMS"])
    assert rebuilt == param_obj
