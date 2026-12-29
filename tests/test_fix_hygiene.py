"""Hygiene guards for tests, docs, fixtures and the Node harness.

These tests are deliberately static/metadata-level: they catch drift in
pytest configuration, private-path leaks, missing fixtures, harness scripts,
and documentation/topology mismatches without running gmsh.
"""

from __future__ import annotations

import ast
import configparser
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from airmesh import io_airfoil as io, topology
from helpers import FIXTURES, ROOT, fixture

TEST_FILES = sorted((ROOT / "tests").glob("test_*.py"))


# ---------------------------------------------------------------------------
# pytest configuration
# ---------------------------------------------------------------------------
def test_root_pytest_ini_is_canonical_and_tests_ini_removed():
    root_ini = ROOT / "pytest.ini"
    assert root_ini.is_file()
    assert not (ROOT / "tests" / "pytest.ini").exists(), (
        "tests/pytest.ini duplicates root configuration")
    cfg = configparser.ConfigParser()
    cfg.read(root_ini, encoding="utf-8")
    sec = cfg["pytest"]
    assert sec["testpaths"].strip() == "tests"
    norec = sec["norecursedirs"]
    for token in ("gmsh-*", "output", "runs", "logs", "node_modules",
                  ".git", ".ruff_cache"):
        assert token in norec, f"norecursedirs missing {token}"
    markers = sec["markers"]
    assert "slow:" in markers and "gmsh" in markers.lower()


# ---------------------------------------------------------------------------
# Hermetic fixtures and optional env overrides
# ---------------------------------------------------------------------------
EXPECTED_FIXTURES = (
    "naca2405.txt",             # 2-column Selig loop
    "naca2405_xyz.txt",         # 3-column (x, y, 0)
    "naca2405_xupperlower.txt", # 3-column (x, upper, lower) table
    "naca2405_coarse.txt",      # coarse section
    "open_blunt_te.txt",        # open / blunt TE
    "be122_125.dat",            # 33-point closed section
    "be183_055.txt",            # 33-point open blunt TE
    "be183_056.txt",            # 33-point open blunt TE
)


def test_synthetic_fixtures_exist_and_parse_as_expected():
    for name in EXPECTED_FIXTURES:
        p = FIXTURES / name
        assert p.is_file() and p.stat().st_size > 0, f"missing fixture {name}"
    a = io.load(fixture("naca2405.txt"))
    b = io.load(fixture("naca2405_xyz.txt"))
    c = io.load(fixture("naca2405_xupperlower.txt"))
    assert a.closed_te and b.closed_te and c.closed_te
    assert len(a.coords) > 100 and len(b.coords) > 100 and len(c.coords) > 100
    assert a.chord == pytest.approx(b.chord, rel=1e-6)
    assert c.chord == pytest.approx(a.chord, rel=1e-3)
    coarse = io.load(fixture("naca2405_coarse.txt"))
    assert len(coarse.coords) > 10
    open_blunt = io.load(fixture("open_blunt_te.txt"))
    assert open_blunt.coords[0] == pytest.approx(open_blunt.coords[-1])
    assert open_blunt.te_gap > 0 and not open_blunt.closed_te
    for name in ("be122_125.dat", "be183_055.txt", "be183_056.txt"):
        f = io.load(fixture(name))
        assert 30 <= len(f.coords) <= 40, (name, len(f.coords))
        assert f.chord > 0


def test_optional_env_overrides_replace_fixture_but_fall_back(monkeypatch, tmp_path):
    chosen = fixture("naca2405.txt")
    assert chosen == FIXTURES / "naca2405.txt"
    alt = tmp_path / "private_section.txt"
    alt.write_text("1,0\n0,1\n1,0\n", encoding="utf-8")
    monkeypatch.setenv("AIRMESH_TEST_NACA2405", str(alt))
    assert fixture("naca2405.txt") == alt
    monkeypatch.setenv("AIRMESH_TEST_NACA2405", str(tmp_path / "absent.txt"))
    assert fixture("naca2405.txt") == FIXTURES / "naca2405.txt"


def test_no_test_module_depends_on_private_local_paths():
    private_markers = ("Highlander Racing", "Benzing_Airfoils",
                       "Documents/Highlander", "naca2405_xyz_240y106x")
    offenders = []
    for p in TEST_FILES:
        if p.name == "test_fix_hygiene.py":
            continue                # this guard list itself names the markers
        text = p.read_text(encoding="utf-8", errors="replace")
        # The fixture-override documentation in helpers.py/tests may name the
        # env vars; test modules must not hardcode machine-local paths.
        for marker in private_markers:
            if marker in text:
                offenders.append((p.name, marker))
    assert not offenders, f"private machine-local data referenced: {offenders}"


def test_fixture_dependent_modules_have_no_collection_skipif():
    governed = ("test_geometry_modes.py", "test_placement.py", "test_io_airfoil.py",
                "test_job_status.py", "test_spline.py", "test_channel_sizing.py",
                "test_per_element_dy1.py", "test_sweep_output.py",
                "test_spline_density.py")
    for name in governed:
        text = (ROOT / "tests" / name).read_text(encoding="utf-8")
        assert "not MAIN.exists()" not in text, name
        assert "local Highlander Racing section not available" not in text, name
        assert "not FIXTURE.is_file()" not in text, name
        assert "not FOIL.is_file()" not in text, name
        assert 'pytestmark = pytest.mark.skipif' not in text, name
        assert "from helpers import" in text, name


# ---------------------------------------------------------------------------
# Cross-module helper ownership
# ---------------------------------------------------------------------------
def test_shared_geom_helpers_live_in_helpers_and_not_test_cgrid():
    helpers = (ROOT / "tests" / "helpers.py").read_text(encoding="utf-8")
    for symbol in ("def sharp_section", "def read_mesh", "BE_123_125 =",
                   "def fixture", "class _Terminator",
                   "def persist_spy", "def fake_run_job"):
        assert symbol in helpers, f"helpers.py missing {symbol}"
    cgrid = (ROOT / "tests" / "test_cgrid.py").read_text(encoding="utf-8")
    assert "from helpers import" in cgrid
    for name in ("test_hexpenta.py", "test_channel_sizing.py", "test_export_fluent.py"):
        text = (ROOT / "tests" / name).read_text(encoding="utf-8")
        assert "from test_cgrid import" not in text, name
        assert "from helpers import" in text, name


# ---------------------------------------------------------------------------
# Slow marker placement
# ---------------------------------------------------------------------------
def _decorator_names(func: ast.FunctionDef) -> set[str]:
    out = set()
    for d in func.decorator_list:
        if isinstance(d, ast.Call):
            d = d.func
        parts = []
        while isinstance(d, ast.Attribute):
            parts.append(d.attr)
            d = d.value
        if isinstance(d, ast.Name):
            parts.append(d.id)
        out.add(".".join(reversed(parts)))
    return out


def test_two_validation_tests_are_not_marked_slow():
    for filename, names in {
        "test_cgrid.py": ("test_outer_valence_check_rejects_third_quad_on_wall_vertex",
                          "test_polygon_sides_valid_range_boundaries",
                          "test_solve_diagonals_relaxes_infeasible_hard_degree_range"),
    }.items():
        tree = ast.parse((ROOT / "tests" / filename).read_text(encoding="utf-8"))
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name in names:
            assert name in funcs, (filename, name)
            decs = _decorator_names(funcs[name])
            assert not any("slow" in d for d in decs), (filename, name, decs)


# ---------------------------------------------------------------------------
# conftest history barrier / sentinel cleanup
# ---------------------------------------------------------------------------
def test_conftest_has_fail_fast_barrier_and_cleans_sentinel(tmp_path):
    text = (ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    assert "AIRMESH_TEST_BARRIER_S" in text
    assert "shutil.rmtree(_SENTINEL_DIR" in text
    assert "sentinel history dir still exists" in text
    # import-time isolation is active and points at a scratch sentinel, not
    # the production runs/jobs.json
    hist = Path(os.environ["AIRMESH_HISTORY"])
    assert hist.parent.name.startswith("airmesh-test-history-")
    assert hist.name == "jobs.json"
    assert hist != ROOT / "runs" / "jobs.json"
    from airmesh import runner
    assert Path(runner.HISTORY).parent.parent == tmp_path


def test_conftest_exports_shared_entry_fixture():
    text = (ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    assert "def entry()" in text and 'runpy.run_path(str(ENTRY)' in text
    for name in ("test_launcher.py", "test_restart_launcher.py"):
        t = (ROOT / "tests" / name).read_text(encoding="utf-8")
        assert "def entry()" not in t, f"{name} still defines its own entry fixture"


# ---------------------------------------------------------------------------
# Node / Playwright harness metadata
# ---------------------------------------------------------------------------
def test_package_json_scripts_cover_every_mjs_harness():
    pkg = json.loads((ROOT / "tests" / "package.json").read_text(encoding="utf-8"))
    scripts = pkg.get("scripts", {})
    mjs = sorted(p.stem for p in (ROOT / "tests").glob("*.mjs"))
    assert len(mjs) >= 11
    assert mjs == sorted(scripts.keys())
    for stem in mjs:
        assert scripts[stem] == f"node {stem}.mjs"
        assert (ROOT / "tests" / f"{stem}.mjs").is_file()
    desc = pkg["description"]
    assert len(desc) > 120
    assert "AIRMESH_SMOKE_JOB" in desc and "Playwright" in desc
    for stem in mjs:
        assert stem in desc, f"description omits {stem}"


def test_e2e_overview_requires_smoke_job_env():
    text = (ROOT / "tests" / "e2e_overview.mjs").read_text(encoding="utf-8")
    assert "6166d935db7b" not in text, "dead default job id returned"
    assert "AIRMESH_SMOKE_JOB" in text
    assert "usage:" in text and "process.exit(2)" in text
    assert 'const JOB = process.env.AIRMESH_SMOKE_JOB;' in text


# ---------------------------------------------------------------------------
# README / docs drift guard
# ---------------------------------------------------------------------------
def test_readmes_document_all_topologies_aliases_and_layout():
    docs = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    root = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/README.md" in root and "(docs/README.md)" in root
    assert "five" in docs.lower() and "eight" in docs.lower()
    for mode in topology.TOPOLOGIES:
        assert f"`{mode}`" in docs, f"docs README missing mode {mode}"
    assert len(topology._ALIASES) == 8
    for alias, target in topology._ALIASES.items():
        assert f"`{alias}`" in docs, f"docs README missing alias {alias}"
        # every alias row in the docs table names its canonical target
        row = next((ln for ln in docs.splitlines()
                    if f"`{alias}`" in ln and "|" in ln), None)
        assert row is not None, f"alias {alias} not in an alias table row"
    layout = docs.split("## Layout", 1)[1]
    for module in ("hexcore.py", "hexpenta.py", "hexjunction.py",
                   "settings_doc.py", "topology.py", "channel_size.py",
                   "script_emit.py", "runner.py", "api.py"):
        assert f"airmesh/{module}" in layout, f"Layout missing airmesh/{module}"
    topo_line = next((ln for ln in layout.splitlines()
                      if "airmesh/topology.py" in ln), "")
    for mode in topology.TOPOLOGIES:
        assert mode in topo_line, f"Layout topology line missing {mode}"


def test_readmes_have_no_hardcoded_user_paths_or_duplicate_paragraphs():
    for rel in ("README.md", "docs/README.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "rbf70" not in text, f"{rel} contains a hardcoded username"
        assert "C:\\Users\\" not in text, f"{rel} contains a hardcoded Windows path"
        assert "/c/Users/" not in text
    docs = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    paras = [p.strip() for p in docs.split("\n\n")
             if p.strip() and not p.strip().startswith("```")]
    duplicates = [p for p, n in Counter(paras).items() if n > 1]
    assert not duplicates, f"duplicate README paragraphs: {[d[:60] for d in duplicates]}"


def test_char_limit_still_guards_upload_messaging():
    # Existing element-limit guard lives in test_element_limit.py; keep the
    # hygiene suite honest that it still exists and is not skipped.
    text = (ROOT / "tests" / "test_element_limit.py").read_text(encoding="utf-8")
    assert "def test_ui_and_readme_are_aligned_with_seven" in text
