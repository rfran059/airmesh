"""Boundary presets: Fluent zone types plus Gmsh wall inflation layers."""

from pathlib import Path
import csv
import math
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from airmesh import api, export_fluent, export_msh, fluent_cli, runner


def _square():
    xy = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [2., 0.], [2., 1.]])
    quads = np.array([[0, 1, 2, 3]])
    tris = np.array([[1, 4, 5], [1, 5, 2]])
    boundary = {
        'inlet': [(0, 3)],
        'top': [(3, 2), (5, 2)],
        'outlet': [(4, 5)],
        'bottom': [(0, 1), (1, 4)],
    }
    return xy, quads, tris, boundary


def _zone_kind(text: str, name: str) -> str:
    match = re.search(rf"\(45 \(\d+ ([^ ]+) {re.escape(name)}\)", text)
    assert match, f"zone {name} missing from zone-type section"
    return match.group(1)


def _zone_bc(text: str, name: str) -> int:
    record = re.search(rf"\(45 \((\d+) [^ ]+ {re.escape(name)}\)", text)
    assert record, f"zone {name} missing from zone-type section"
    tag = int(record.group(1))
    faces = re.search(rf"\(13 \({tag:x} [0-9a-f]+ [0-9a-f]+ ([0-9a-f]+) 2\)\(", text)
    assert faces, f"zone {name} has no face section"
    return int(faces.group(1), 16)


@pytest.mark.parametrize("mode, top, bottom, top_bc, bottom_bc", [
    ("free_air", "symmetry", "symmetry", 7, 7),
    ("ground_effect", "symmetry", "wall", 7, 3),
    ("wind_tunnel", "wall", "wall", 3, 3),
])
def test_boundary_presets_set_top_bottom_zone_types(tmp_path, mode, top, bottom,
                                                     top_bc, bottom_bc):
    xy, quads, tris, boundary = _square()
    text = export_fluent.write(tmp_path / f"{mode}.msh", xy, quads, boundary, tris,
                               boundary_mode=mode).read_text(encoding="ascii")
    assert _zone_kind(text, "top") == top
    assert _zone_kind(text, "bottom") == bottom
    assert _zone_bc(text, "top") == top_bc
    assert _zone_bc(text, "bottom") == bottom_bc
    assert _zone_kind(text, "inlet") == "velocity-inlet"
    assert _zone_kind(text, "outlet") == "pressure-outlet"
    assert _zone_bc(text, "inlet") == 10
    assert _zone_bc(text, "outlet") == 5


def test_default_is_free_air():
    assert export_fluent.normalize_mode(None) == "free_air"
    assert export_fluent.normalize_mode("") == "free_air"
    assert export_fluent.normalize_mode("free_air") == "free_air"


def test_unknown_boundary_mode_is_rejected():
    xy, quads, tris, boundary = _square()
    with pytest.raises(ValueError, match="boundary_mode must be one of"):
        export_fluent.write(Path("unused.msh"), xy, quads, boundary, tris,
                            boundary_mode="slip_ceiling")


def test_api_payload_validation_rejects_unknown_boundary_mode():
    api._validate_payload_blocks({"mesh": {"boundary_mode": "wind_tunnel"}})
    api._validate_payload_blocks({"mesh": {}})
    with pytest.raises(ValueError, match="mesh.boundary_mode"):
        api._validate_payload_blocks({"mesh": {"boundary_mode": "slip_ceiling"}})


def test_api_batch_rejects_unknown_boundary_mode_without_creating_a_job():
    before = set(runner.JOBS)
    client = TestClient(api.app)
    response = client.post("/api/batch", json={
        "mesh": {"boundary_mode": "slip_ceiling"},
        "batch": {"knob": "stack_aoa", "start": 0, "stop": 1, "step": 1},
    })
    assert response.status_code == 400
    assert "mesh.boundary_mode" in response.text
    assert "job" not in response.json()
    assert set(runner.JOBS) == before


def test_runner_records_boundary_mode_from_payload():
    assert runner.boundary_mode({"mesh": {"boundary_mode": "ground_effect"}}) == "ground_effect"
    assert runner.boundary_mode({"mesh": {}}) == "free_air"
    assert runner.boundary_mode({}) == "free_air"
    with pytest.raises(ValueError):
        runner.boundary_mode({"mesh": {"boundary_mode": "bad"}})


def test_to_fluent_passes_job_boundary_mode_to_converter(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = list(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text("dummy fluent output", encoding="ascii")

        class Done:
            returncode = 0
            stdout = ""
            stderr = ""

        return Done()

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    job = runner.Job(id="x", kind="case", boundary_mode="ground_effect")
    result = runner._to_fluent(tmp_path / "in.msh", tmp_path / "out.msh", job=job)
    assert result == tmp_path / "out.msh"
    cmd = seen["cmd"]
    assert cmd[cmd.index("--boundary-mode") + 1] == "ground_effect"


def _write_symmetric_foil(path: Path, n: int = 80, thickness: float = 0.12) -> Path:
    lines = []
    for i in range(n + 1):
        x = i / n
        yt = 5 * thickness * (0.2969 * math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                              + 0.2843 * x ** 3 - 0.1015 * x ** 4)
        lines.append(f"{x * 100:.4f} {yt * 100:.4f}")
    for i in range(n - 1, 0, -1):
        x = i / n
        yt = 5 * thickness * (0.2969 * math.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                              + 0.2843 * x ** 3 - 0.1015 * x ** 4)
        lines.append(f"{x * 100:.4f} {-yt * 100:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf8")
    return path


def test_automatic_sweep_fluent_export_honours_boundary_mode(tmp_path):
    foil = _write_symmetric_foil(tmp_path / "foil.dat")
    payload = {
        "elements": [{"path": str(foil), "chord_mm": 100, "n_per_surface": 40,
                      "dx_c": 0, "dy_c": 0, "aoa_deg": 0, "pivot_frac": 0}],
        "mesh": {"topology": "quadrilateral", "max_size_mm": 25, "min_size_mm": 0.05,
                 "boundary_mode": "wind_tunnel"},
        "sizing": {"mode": "yplus", "y_plus": 2.0, "layers": 4, "growth": 1.2},
        "flow": {"U": 15},
        "output": {"dir": str(tmp_path / "out"), "base_name": "case"},
        "batch": {"knob": "stack_aoa", "start": 0, "stop": 0, "step": 1, "fluent": True},
    }
    job = runner.Job(id="sweep-boundary-wind-tunnel", kind="batch")
    runner._run_batch(job, payload)
    assert job.status == "done", job.error
    assert job.boundary_mode == "wind_tunnel"
    rows = job.result["cases"]
    assert len(rows) == 1
    assert rows[0]["boundary_mode"] == "wind_tunnel"
    fluent = Path(rows[0]["fluent_msh"])
    assert fluent.is_file(), rows[0]
    text = fluent.read_text(encoding="ascii")
    assert _zone_kind(text, "top") == "wall"
    assert _zone_kind(text, "bottom") == "wall"
    manifest_rows = list(csv.DictReader(Path(job.result["manifest"]).open(encoding="utf-8")))
    assert len(manifest_rows) == 1
    assert manifest_rows[0]["boundary_mode"] == "wind_tunnel"


def test_fluent_cli_passes_boundary_mode(tmp_path):
    xy, quads, tris, boundary = _square()
    # A Gmsh-format source mesh for the real CLI reader.
    src = export_msh.write_msh22(tmp_path / "src.msh", xy, quads, tris=tris, boundary=boundary)
    out = tmp_path / "out.msh"
    assert fluent_cli.main(["--msh", str(src), "--out", str(out),
                            "--boundary-mode", "ground_effect"]) == 0
    text = out.read_text(encoding="ascii")
    assert _zone_kind(text, "top") == "symmetry"
    assert _zone_kind(text, "bottom") == "wall"


def _msh_geometry(path: Path):
    """Parsed nodes, named connectivity and physical boundary groups from MSH 2.2."""
    lines = path.read_text(encoding="ascii").splitlines()
    names = {}
    nodes = []
    elements = []
    i = 0
    while i < len(lines):
        row = lines[i].strip()
        if row == "$PhysicalNames":
            count = int(lines[i + 1])
            for line in lines[i + 2:i + 2 + count]:
                dim, tag, name = line.split(maxsplit=2)
                names[(int(dim), int(tag))] = name.strip().strip('"')
            i += 2 + count
            continue
        if row == "$Nodes":
            count = int(lines[i + 1])
            for line in lines[i + 2:i + 2 + count]:
                nid, x, y = line.split()[:3]
                nodes.append((int(nid), float(x), float(y)))
            i += 2 + count
            continue
        if row == "$Elements":
            count = int(lines[i + 1])
            for line in lines[i + 2:i + 2 + count]:
                parts = line.split()
                eid, etype, ntags = int(parts[0]), int(parts[1]), int(parts[2])
                ptag = int(parts[3]) if ntags else 0
                dim = 1 if etype == 1 else 2
                elements.append((eid, etype, names.get((dim, ptag), ptag),
                                 tuple(int(v) for v in parts[3 + ntags:])))
            i += 2 + count
            continue
        i += 1
    return tuple(sorted(nodes)), tuple(elements), tuple(sorted(names.items()))


def _normalized_msh(path: Path):
    """Canonical node coordinates, cell connectivity and named boundary groups.

    Node/element ids are ignored so two files are comparable by geometry alone.
    """
    nodes, elements, names = _msh_geometry(path)
    coord = {nid: (x, y) for nid, x, y in nodes}
    cells = sorted((etype, tuple(coord[v] for v in conn))
                   for _, etype, zone, conn in elements if etype in (2, 3))
    boundary = {}
    for _, etype, zone, conn in elements:
        if etype == 1:
            boundary.setdefault(zone, []).append(tuple(sorted(coord[v] for v in conn)))
    groups = tuple(sorted((zone, tuple(sorted(edges))) for zone, edges in boundary.items()))
    return (tuple(sorted((x, y) for _, x, y in nodes)), tuple(cells),
            tuple(sorted(names)), groups)


def _sweep_payload(foil: Path, out: Path, mode: str) -> dict:
    return {
        "elements": [{"path": str(foil), "chord_mm": 100, "n_per_surface": 40,
                      "dx_c": 0, "dy_c": 0, "aoa_deg": 0, "pivot_frac": 0}],
        # C-grid build for the sweep cases; the preset itself now changes both
        # the wall zone types and the mesh, as checked below.
        "mesh": {"topology": "quadrilateral", "max_size_mm": 25, "min_size_mm": 0.05,
                 "cgrid_wake_columns": 6, "boundary_mode": mode},
        "sizing": {"mode": "yplus", "y_plus": 2.0, "layers": 4, "growth": 1.2},
        "flow": {"U": 15},
        "output": {"dir": str(out), "base_name": f"case_{mode}"},
        "batch": {"knob": "stack_aoa", "start": 0, "stop": 0, "step": 1, "fluent": False},
    }


def _wall_cell_thickness(path: Path, zone: str):
    """Thickness (area / base length) of each quad touching a named wall zone."""
    nodes, elements, _ = _msh_geometry(path)
    coord = {nid: (x, y) for nid, x, y in nodes}
    edges = [tuple(sorted(conn)) for _, etype, name, conn in elements
             if etype == 1 and name == zone]
    quads = [conn for _, etype, _, conn in elements if etype == 3]
    edge_quads: dict[tuple[int, int], list[tuple[int, ...]]] = {}
    for q in quads:
        for u, v in zip(q, q[1:] + q[:1]):
            edge_quads.setdefault(tuple(sorted((u, v))), []).append(q)
    out = []
    for edge in edges:
        owners = edge_quads.get(edge, [])
        assert len(owners) == 1, (zone, edge, len(owners))
        q = owners[0]
        p = np.array([coord[v] for v in q], dtype=float)
        a, b = coord[edge[0]], coord[edge[1]]
        base = math.hypot(b[0] - a[0], b[1] - a[1])
        area = 0.5 * abs(sum(p[i, 0] * p[(i + 1) % 4, 1]
                              - p[(i + 1) % 4, 0] * p[i, 1] for i in range(4)))
        out.append(area / base)
    return out, len(edges)


def test_generated_gmsh_mesh_adds_wall_inflation_layers_per_boundary_preset(tmp_path):
    foil = _write_symmetric_foil(tmp_path / "foil.dat")
    meshes, thickness = {}, {}
    for mode in export_fluent.BOUNDARY_MODES:
        job = runner.Job(id=f"geometry-{mode}", kind="batch")
        runner._run_batch(job, _sweep_payload(foil, tmp_path / f"out_{mode}", mode))
        assert job.status == "done", job.error
        assert job.boundary_mode == mode
        row = job.result["cases"][0]
        assert row["boundary_mode"] == mode
        msh = Path(row["msh"])
        assert msh.is_file(), row
        meshes[mode] = _normalized_msh(msh)
        assert meshes[mode][0] and meshes[mode][1]  # non-empty nodes and cells
        for zone in ("top", "bottom"):
            thickness[(mode, zone)], _ = _wall_cell_thickness(msh, zone)
    assert meshes["ground_effect"] != meshes["free_air"]
    assert meshes["wind_tunnel"] != meshes["free_air"]
    assert meshes["wind_tunnel"] != meshes["ground_effect"]
    # Wall inflation cells are thin (first layer << core cell); core-boundary
    # cells in free air are not.
    assert max(thickness[("free_air", "top")]) > 1.0
    assert max(thickness[("free_air", "bottom")]) > 1.0
    assert max(thickness[("ground_effect", "bottom")]) < 0.5
    assert max(thickness[("ground_effect", "top")]) > 1.0
    assert max(thickness[("wind_tunnel", "top")]) < 0.5
    assert max(thickness[("wind_tunnel", "bottom")]) < 0.5
    # Every active wall's boundary edges are the outer row of quad strips, with
    # one thin wall-adjacent quad each; the inactive wall stays core-bounded.


def test_boundary_presets_keep_gmsh_geometry_and_change_only_lateral_fluent_declarations(tmp_path):
    xy, quads, tris, boundary = _square()
    src = export_msh.write_msh22(tmp_path / "src.msh", xy, quads, tris=tris, boundary=boundary)
    source_bytes = src.read_bytes()
    source_info = export_msh.read_msh22(src)
    source_geometry = _msh_geometry(src)
    for mode in export_fluent.BOUNDARY_MODES:
        out = tmp_path / f"cli_{mode}.msh"
        assert fluent_cli.main(["--msh", str(src), "--out", str(out),
                                "--boundary-mode", mode]) == 0
        assert src.read_bytes() == source_bytes
        assert export_msh.read_msh22(src) == source_info
        assert _msh_geometry(src) == source_geometry

    # Same in-memory mesh inputs through the exporter for each preset isolates
    # the preset's effect from gmsh's per-read node/zone ordering.
    texts = {}
    for mode in export_fluent.BOUNDARY_MODES:
        out = export_fluent.write(tmp_path / f"direct_{mode}.msh", xy, quads,
                                  boundary, tris, boundary_mode=mode)
        texts[mode] = out.read_text(encoding="ascii")

    baseline = texts["free_air"].splitlines()
    for mode, expected_changed in (("ground_effect", 2), ("wind_tunnel", 4)):
        lines = texts[mode].splitlines()
        assert len(lines) == len(baseline)
        changed = [(a, b) for a, b in zip(baseline, lines) if a != b]
        assert len(changed) == expected_changed
        assert all(line.startswith("(45 (") or " 2)(" in line for pair in changed for line in pair)
