"""Shared test helpers and hermetic fixture resolution.

Fixtures under ``tests/fixtures/`` are synthetic, mathematically generated
sections; no private coordinate files are required to run the suite.  The
optional environment overrides below let a developer point individual tests
at a private Highlander/Downloads section instead:

* ``AIRMESH_TEST_NACA2405``      - 2-column NACA 2405 loop
* ``AIRMESH_TEST_NACA2405_XYZ``  - 3-column (x, y, 0) loop
* ``AIRMESH_TEST_NACA2405_TABLE``- 3-column (x, upper, lower) table
* ``AIRMESH_TEST_NACA2405_COARSE`` - coarse section
* ``AIRMESH_TEST_BE122``         - 33-point closed section (17/surface)
* ``AIRMESH_TEST_BE183_055``     - 33-point open blunt-TE section
* ``AIRMESH_TEST_BE183_056``     - 33-point open blunt-TE section
* ``AIRMESH_TEST_OPEN_BLUNT``    - open blunt-TE section
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"

_ENV = {
    "naca2405.txt": "AIRMESH_TEST_NACA2405",
    "naca2405_xyz.txt": "AIRMESH_TEST_NACA2405_XYZ",
    "naca2405_xupperlower.txt": "AIRMESH_TEST_NACA2405_TABLE",
    "naca2405_coarse.txt": "AIRMESH_TEST_NACA2405_COARSE",
    "be122_125.dat": "AIRMESH_TEST_BE122",
    "be183_055.txt": "AIRMESH_TEST_BE183_055",
    "be183_056.txt": "AIRMESH_TEST_BE183_056",
    "open_blunt_te.txt": "AIRMESH_TEST_OPEN_BLUNT",
}


def fixture(name: str, env: str | None = None) -> Path:
    """Return the hermetic fixture path, honouring an optional env override."""
    key = env or _ENV.get(name)
    if key:
        override = os.environ.get(key)
        if override:
            candidate = Path(override).expanduser()
            if candidate.is_file():
                return candidate
    path = FIXTURES / name
    if not path.is_file():
        raise FileNotFoundError(f"missing test fixture {path}")
    return path


class _Terminator(BaseException):
    """Non-Exception process termination used to exercise cleanup paths."""


# ---------------------------------------------------------------------------
# Geometry / mesh helpers shared by several test modules
# ---------------------------------------------------------------------------
def sharp_section(angle: float = 0) -> np.ndarray:
    """Closed TE-first cambered section at 100 mm chord, rotated by ``angle``."""
    t = np.linspace(0, np.pi, 91)
    x = (1 + np.cos(t)) / 2
    half = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                  + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    half[[0, -1]] = 0
    camber = 0.06 * x * (1 - x)
    wall = np.vstack([np.column_stack([x, camber + half]),
                      np.column_stack([x, camber - half])[-2::-1]]) * 100
    a = np.deg2rad(angle)
    return wall @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def read_mesh(path):
    """Read MSH 2.2/4.2 into ``(xy, quads, tris, polys, zones)`` via gmsh."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.open(str(path))
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(tags)
        xy = np.asarray(xyz).reshape(-1, 3)[order, :2]
        index = {int(t): i for i, t in enumerate(np.asarray(tags)[order])}
        etypes = list(gmsh.model.mesh.getElements(2)[0])
        if 2 in etypes:
            tris = np.array([[index[int(n)] for n in row] for row in
                             gmsh.model.mesh.getElementsByType(2)[1].reshape(-1, 3)], dtype=int)
        else:
            tris = np.zeros((0, 3), dtype=int)
        if 3 in etypes:
            quads = np.array([[index[int(n)] for n in row] for row in
                              gmsh.model.mesh.getElementsByType(3)[1].reshape(-1, 4)], dtype=int)
        else:
            quads = np.zeros((0, 4), dtype=int)
        polys = []
        if 34 in etypes:
            _ptags, pnodes, pcounts = gmsh.model.mesh.getPolygons(-1)
            pnodes = [int(n) for n in np.asarray(pnodes).ravel()]
            pos = 0
            for n in np.asarray(pcounts).ravel():
                n = int(n)
                polys.append(tuple(index[t] for t in pnodes[pos:pos + n]))
                pos += n
        zones = {}
        for dim, tag in gmsh.model.getPhysicalGroups():
            name = gmsh.model.getPhysicalName(dim, tag)
            zones[name] = []
            if dim == 1:
                for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, tag):
                    edges = gmsh.model.mesh.getElementsByType(1, ent)[1]
                    zones[name].extend(tuple(sorted(int(v) - 1 for v in edge))
                                       for edge in edges.reshape(-1, 2))
        return xy, quads, tris, polys, zones
    finally:
        gmsh.finalize()


# 33-point Benzing-like section text used by hexpenta regressions.
BE_123_125 = """Be 123-125 Benzing
1.00000000 0.00100000
0.95000000 0.03600000
0.90000000 0.06360000
0.80000000 0.10580000
0.70000000 0.13660000
0.60000000 0.15910000
0.50000000 0.17200000
0.40000000 0.17360000
0.30000000 0.16500000
0.20000000 0.14530000
0.15000000 0.12920000
0.10000000 0.10670000
0.07500000 0.09210000
0.05000000 0.07420000
0.02500000 0.05120000
0.01250000 0.03610000
0.00000000 0.00640000
0.01250000 -0.00670000
0.02500000 -0.00720000
0.05000000 -0.00330000
0.07500000 0.00240000
0.10000000 0.00830000
0.15000000 0.01930000
0.20000000 0.02860000
0.30000000 0.04420000
0.40000000 0.05770000
0.50000000 0.06790000
0.60000000 0.07340000
0.70000000 0.07470000
0.80000000 0.07000000
0.90000000 0.05020000
0.95000000 0.03080000
1.00000000 0.00000000
"""


# ---------------------------------------------------------------------------
# Small shared runner test doubles
# ---------------------------------------------------------------------------
def persist_spy(real_persist, *, calls=None, strict_result=None,
                final_result=None, strict_raises=None, final_raises=None):
    """Build a runner._persist spy that records calls and can inject failures.

    ``calls`` receives ``(job.id, strict)`` for every call.  Without an
    injected failure the real persistence function is delegated to with the
    matching calling convention (strict passes state through, legacy doesn't).
    """
    def spy(job, strict=False, state=None):
        if calls is not None:
            calls.append((job.id, strict))
        if strict:
            if strict_raises is not None:
                raise strict_raises
            if strict_result is not None:
                return strict_result
            return real_persist(job, strict, state)
        if final_raises is not None:
            raise final_raises
        if final_result is not None:
            return final_result
        return real_persist(job)
    return spy


def fake_run_job(callback):
    """Wrap a per-case callback as a runner.run_job replacement."""
    def run(case_job, sub_payload):
        return callback(case_job, sub_payload)
    return run
