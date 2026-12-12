"""Job manager: turn a request payload into params.json + mesh.py, run it, collect results.

The UI deliberately executes the *generated* script rather than calling the mesher
in-process: what the user downloads is exactly what produced the mesh.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import mesher, output, placement, script_emit, sizing
from .processes import headless_kwargs

JOBS: dict[str, "Job"] = {}
_LOCK = threading.Lock()

# Finished jobs are mirrored here so the artifact buttons survive a server restart: the
# in-memory registry alone made "Open in Gmsh" and "Fluent .msh" answer 404 unknown job
# after any reload, which looks exactly like a broken button.
HISTORY = Path(__file__).resolve().parent.parent / "runs" / "jobs.json"
_HISTORY_KEEP = 60
_PERSIST_LOCK = threading.Lock()


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"          # queued | running | done | error
    progress: float = 0.0
    message: str = ""
    log: list[str] = field(default_factory=list)
    result: dict = field(default_factory=dict)
    error: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    outdir: Path | None = None
    base: str = "airfoil"

    def begin(self) -> None:
        """queued -> running, committed under the state lock."""
        with _LOCK:
            self.status = "running"

    def complete(self, status: str, error: str | None = None) -> None:
        """Commit a terminal transition atomically.

        ``finished`` is stamped first so a snapshot that sees ``status == "done"``
        always sees a non-zero elapsed time; both fields flip under one lock.
        """
        with _LOCK:
            self.finished = time.time()
            self.error = error
            self.status = status

    def say(self, line: str, progress: float | None = None) -> None:
        with _LOCK:
            self.log.append(line)
            if len(self.log) > 400:
                del self.log[:-400]
            self.message = line
            if progress is not None:
                self.progress = max(0.0, min(1.0, progress))

    def snapshot(self) -> dict:
        """Consistent read for the polling endpoint (writes happen on the job thread)."""
        with _LOCK:
            return {"id": self.id, "kind": self.kind, "status": self.status,
                    "progress": self.progress, "message": self.message,
                    "error": self.error, "result": dict(self.result),
                    "log": list(self.log[-160:]),
                    "elapsed": round((self.finished or 0) - self.started, 1) if self.finished else 0.0}


def _persist(job: "Job") -> None:
    """Mirror a finished job to disk; never let bookkeeping fail a run.

    Written to a sibling temp file and swapped in with ``os.replace`` so a crash
    mid-write (or a concurrent batch sibling) cannot leave a truncated jobs.json
    that would lose every artifact button after the next restart.
    """
    try:
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        with _PERSIST_LOCK:
            rows = []
            if HISTORY.is_file():
                rows = json.loads(HISTORY.read_text(encoding="utf-8") or "[]")
                if not isinstance(rows, list):
                    rows = []
            rows = [row for row in rows if row.get("id") != job.id]
            rows.append({
                "id": job.id, "kind": job.kind, "status": job.status,
                "error": job.error, "result": dict(job.result),
                "outdir": str(job.outdir) if job.outdir else None, "base": job.base,
                "started": job.started, "finished": job.finished,
            })
            tmp = HISTORY.with_name(HISTORY.name + f".{job.id}.tmp")
            tmp.write_text(json.dumps(rows[-_HISTORY_KEEP:], indent=1), encoding="utf-8")
            os.replace(tmp, HISTORY)
    except (OSError, ValueError, TypeError):
        pass


def load_history() -> int:
    """Reload recently finished jobs so the artifact buttons work after a restart.

    Only completed entries whose output folder still exists are restored; a live job in this
    process always wins. Returns how many were restored.
    """
    try:
        rows = json.loads(HISTORY.read_text(encoding="utf-8") or "[]")
    except (OSError, ValueError):
        return 0
    restored = 0
    for row in rows if isinstance(rows, list) else []:
        try:
            jid = str(row["id"])
            outdir = Path(row["outdir"]) if row.get("outdir") else None
        except (KeyError, TypeError):
            continue
        if jid in JOBS or outdir is None or not outdir.is_dir():
            continue
        job = Job(id=jid, kind=str(row.get("kind", "mesh")),
                  status=str(row.get("status", "done")),
                  error=row.get("error"), outdir=outdir, base=str(row.get("base", "airfoil")))
        job.result = dict(row.get("result") or {})
        job.started = float(row.get("started") or 0.0)
        job.finished = row.get("finished")
        JOBS[jid] = job
        restored += 1
    return restored


def new_job(kind: str) -> Job:
    job = Job(id=uuid.uuid4().hex[:12], kind=kind)
    with _LOCK:
        JOBS[job.id] = job
    return job


def _as_bool(v, default=False):
    return bool(v) if v is not None else default


def _spline_request(e: dict) -> tuple[bool, int]:
    """(use the spline, subdivisions per imported edge) from one element payload.

    The single ``spline_density`` field is the switch: 0 means the wall is built
    from the imported points, any larger number fits one interpolating patch per
    surface and refines that edge count by the density. An explicit ``spline``
    flag (older payloads and the generated case scripts) is still honoured.
    """
    raw = e.get("spline_density")
    if raw is None:
        density = 1 if _as_bool(e.get("spline"), False) else 0
    else:
        density = max(0, int(raw))
    flag = e.get("spline")
    spline = bool(flag) if flag is not None else density > 0
    return spline, density


def _single_element_density(n_per_surface: int, requested: int) -> int:
    """Density for a one-element case: derived from the surface points, not requested.

    The spline path refines the leading edge to a fixed facet angle, and at every
    surface-point count the operator uses that already fills the 4x station budget
    (measured on BE122: 17 -> 135, 30 -> 239, 45 -> 359, 90 -> 719 stations, identical
    for density 1, 2, 4, 6 and 12). So beyond switching the spline on, the number buys
    nothing here — surface points are the resolution control for one airfoil.

    Multi-element payloads keep the requested density: there it is the documented way
    to give the wall more points than the files carry.
    """
    return 1 if requested > 0 else 0


def build_elements(payload: dict) -> list[placement.ElementSpec]:
    specs = []
    # The structured core builds one column per wall station, so its leading-edge fan
    # needs finite station spacing; every other topology keeps the full cosine clustering.
    blocked = payload.get("mesh", {}).get("topology") == "cgrid_blocks"
    # 0.6 left ~0.5 mm stations at the cusp against a 0.22 mm first core row, i.e.
    # 300-600:1 slivers at the leading and trailing edges. 0.3 measured
    # 12:1 at the tail and 16:1 at the nose with the same core Jacobian.
    default_cluster = 0.3 if blocked else 1.0
    single = len(payload["elements"]) == 1
    for e in payload["elements"]:
        spline, spline_density = _spline_request(e)
        if single:
            # One airfoil: the surface points are the resolution control, so the
            # density is derived from them and the field stays out of the UI.
            spline_density = _single_element_density(int(e.get("n_per_surface", 80)),
                                                    spline_density)
        specs.append(placement.ElementSpec(
            path=e["path"],
            chord_mm=float(e.get("chord_mm", 240.5)),
            aoa_deg=float(e.get("aoa_deg", 0.0)),
            dx_c=float(e.get("dx_c", 0.0)),
            dy_c=float(e.get("dy_c", 0.0)),
            mode=str(e.get("mode", "absolute")),
            anchor=str(e.get("anchor", "front")),
            pivot_frac=float(e.get("pivot_frac", 0.25)),
            n_per_surface=int(e.get("n_per_surface", 80)),
            nose_cluster=float(e.get("nose_cluster", default_cluster)),
            close_te=_as_bool(e.get("close_te"), True),
            te_gap_c=float(e.get("te_gap_c", 0.0)),
            mirror=e.get("mirror", "auto"),
            name=e.get("name"),
            spline=spline,
            spline_density=spline_density,
            dy1_mm=(float(e["dy1_mm"]) if e.get("dy1_mm") else None),
        ))
    return specs


def mesh_params(payload: dict, dy1_mm: float,
                element_dy1_mm: tuple[float, ...] | None = None) -> mesher.MeshParams:
    m = payload.get("mesh", {})
    return mesher.MeshParams(
        topology=m.get("topology", "quad"),
        dy1_mm=dy1_mm,
        element_dy1_mm=element_dy1_mm,
        growth=float(payload["sizing"].get("growth", 1.2)),
        layers=int(payload["sizing"].get("layers", 16)),
        max_size_mm=float(m.get("max_size_mm", 40.0)),
        min_size_mm=float(m.get("min_size_mm", 0.05)),
        curvature_points=int(m.get("curvature_points", 24)),
        curve_mode=m.get("curve_mode", "points"),
        wall_cells=tuple(m["wall_cells"]) if m.get("wall_cells") else None,
        wake=_as_bool(m.get("wake"), False),
        wake_length_c=float(m.get("wake_length_c", 2.0)),
        wake_width_c=float(m.get("wake_width_c", 0.25)),
        wake_ratio=float(m.get("wake_ratio", 0.20)),
        wake_shift_deg=float(m.get("wake_shift_deg", 0.0)),
        # these two were documented in the UI but never forwarded to the mesher
        bl_te_trim_c=float(m.get("bl_te_trim_c", 0.001)),
        te_fan=_as_bool(m.get("te_fan"), False),
        te_fan_cells=int(m.get("te_fan_cells", 6)),
        cgrid_wake_columns=m.get("cgrid_wake_columns", 16),
        cgrid_block_rows=m.get("cgrid_block_rows", 56),
        cgrid_core_first_mult=float(m.get("cgrid_core_first_mult", 1.5)),
        cgrid_wake_guides=m.get("cgrid_wake_guides", 1),
        core_far_mult=float(m.get("core_far_mult", 0.0)),
        channel_size_mm=float(m.get("channel_size_mm", 0.0)),
        channel_length_c=float(m.get("channel_length_c", 1.0)),
        # quad/tri: build the layers as geometry (default) or as a gmsh layer field
        layered_core=_as_bool(m.get("layered_core"), True),
        aspect_cap=float(m.get("aspect_cap", 0.0) or 0.0),
        domain=m.get("domain", "rect"),
        inlet_c=float(m.get("inlet_c", 2.0)),
        outlet_c=float(m.get("outlet_c", 4.0)),
        top_c=float(m.get("top_c", 2.0)),
        bottom_c=float(m.get("bottom_c", 2.0)),
        msh_version=str(m.get("msh_version", "2.2")),
    )


def resolve_dy1(payload: dict) -> sizing.Sizing:
    f = payload["flow"]
    s = payload["sizing"]
    flow = sizing.Flow(U=float(f.get("U", 30.0)), rho=float(f.get("rho", 1.225)),
                       T_c=float(f.get("T_c", 15.0)), mu=f.get("mu") or None,
                       chord_mm=float(payload["elements"][0].get("chord_mm", 240.5)))
    return sizing.solve(
        flow, mode=s.get("mode", "yplus"), y_plus=float(s.get("y_plus", 1.0)),
        dy1_mm=s.get("dy1_mm"), layers=int(s.get("layers", 16)),
        growth=float(s.get("growth", 1.2)),
        surface_spacing_mm=s.get("surface_spacing_mm"),
    )


def resolve_sizing(payload: dict, specs: list | None = None) -> tuple[sizing.Sizing, list[sizing.Sizing]]:
    """(main sizing, one sizing per element).

    Reynolds number is per element because it is based on that element's chord:
    a flap at 70 % of the main chord sees Re 30 % lower, so the same target y+
    wants a different first-layer height. Elements inherit the same layers,
    growth and y+ target; only the chord — and therefore dy1, total thickness
    and resulting y+ — changes.

    In ``height`` mode the first-layer height is the operator's input, and it is
    per element there (``element.dy1_mm``): each stack is built at its own
    thickness and the y+ follows. An element that left it blank keeps the shared
    ``sizing.dy1_mm``.
    """
    elements = specs if specs is not None else build_elements(payload)
    s = payload["sizing"]
    mode = s.get("mode", "yplus")
    shared = s.get("dy1_mm")
    per_dy1 = [getattr(spec, "dy1_mm", None) if getattr(spec, "dy1_mm", None) is not None
               else shared for spec in elements]
    per = sizing.solve_elements(
        sizing.Flow(U=float(payload["flow"].get("U", 30.0)),
                    rho=float(payload["flow"].get("rho", 1.225)),
                    T_c=float(payload["flow"].get("T_c", 15.0)),
                    mu=payload["flow"].get("mu") or None),
        [float(spec.chord_mm) for spec in elements],
        mode=mode,
        y_plus=float(s.get("y_plus", 1.0)),
        dy1_mm=per_dy1 if mode == "height" else None,
        layers=int(s.get("layers", 16)),
        growth=float(s.get("growth", 1.2)),
        surface_spacing_mm=s.get("surface_spacing_mm"),
    )
    # The headline numbers are the main element's own stack, not an abstract
    # "case" sizing: with per-element heights the two can differ.
    return per[0], per


def _to_fluent(msh: Path, out: Path, job: "Job" | None = None) -> Path | None:
    """Convert a finished .msh into Fluent's 2D format, in its own process.

    ``gmsh.initialize()`` installs a SIGINT handler and is only legal on the main
    thread, so the converter runs as a subprocess exactly like the UI's on-demand
    button. The mesh is read back from the file, so nothing is re-meshed.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_mtime >= msh.stat().st_mtime:
        return out
    proc = subprocess.run([sys.executable, "-m", "airmesh.fluent_cli",
                           "--msh", str(msh), "--out", str(out)],
                          cwd=str(Path(__file__).resolve().parent.parent),
                          capture_output=True, text=True, timeout=600, **headless_kwargs())
    if proc.returncode != 0 or not out.is_file():
        tail = (proc.stderr or "").strip().splitlines()[-1:] or ["conversion failed"]
        if job is not None:
            job.say(f"note: Fluent export skipped ({tail[0]})")
        return out if out.is_file() else None
    return out


def _run_script(job: Job, script: Path, outdir: Path, base: str) -> tuple[Path, dict]:
    exe = sys.executable
    job.say(f"$ {Path(exe).name} {script.name}", 0.25)
    try:
        proc = subprocess.run([exe, str(script)], cwd=str(outdir), capture_output=True,
                              text=True, timeout=900, **headless_kwargs())
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"gmsh did not finish within 900 s ({Path(script).name})") from exc
    metrics: dict = {}
    saw_result = False
    for line in (proc.stdout or "").splitlines():
        if line.startswith("AIRMESH_RESULT "):
            try:
                metrics = json.loads(line[len("AIRMESH_RESULT "):])
                saw_result = True
            except Exception:
                pass
            continue
        job.say(line)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-8:]
        for line in tail:
            job.say(line)
        raise RuntimeError("gmsh failed: " + (tail[-1] if tail else f"exit {proc.returncode}"))
    # Fail closed: exit 0 without the machine-readable result means the worker never
    # reached the quality report, so there is nothing trustworthy to grade.
    if not saw_result or not isinstance(metrics, dict) or not metrics:
        raise RuntimeError(f"{Path(script).name} exited 0 but printed no AIRMESH_RESULT "
                           f"report — refusing to call this a pass")
    msh = outdir / f"{base}.msh"
    if not msh.exists():
        raise RuntimeError(f"script finished but {msh.name} is missing")
    if msh.stat().st_size == 0:
        raise RuntimeError(f"script finished but {msh.name} is empty")
    return msh, metrics


def _render(job: Job, kind: str, msh: Path, out: Path, *, station: float, window: float,
            chord: float, le: tuple[float, float | None], dy1: float | None = None,
            total: float | None = None, te: list[float] | None = None) -> None:
    """Preview in its own process: gmsh may not be initialised off the main thread."""
    cmd = [sys.executable, "-m", "airmesh.preview_cli", "--msh", str(msh), "--out", str(out),
           "--kind", kind, "--station", str(station), "--window", str(window),
           "--chord", str(chord), "--le-x", str(le[0])]
    if le[1] is not None:
        cmd += ["--le-y", str(le[1])]
    if dy1:
        cmd += ["--dy1", str(dy1)]
    if total:
        cmd += ["--total", str(total)]
    if te is not None:
        cmd += ["--te", *map(str, te)]
    proc = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent),
                          capture_output=True, text=True, timeout=180, **headless_kwargs())
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()
        job.say(f"preview ({kind}) FAILED: {tail[-1] if tail else 'exit ' + str(proc.returncode)}")


def _finish(job: Job, msh: Path, outdir: Path, base: str, params_doc: dict,
            metrics: dict) -> dict:
    zones = metrics.get("zones") or []
    job.say(f"zones: {', '.join(zones)}", 0.8)
    gates = metrics.get("gates") or []
    # Fail closed: a report without an explicit ``passed`` verdict is not a pass.
    passed = bool(metrics.get("passed", False))
    failed_gates = [str(g.get("name")) for g in gates if not g.get("ok")]
    for g in gates:
        if g.get("ok"):
            continue
        job.say(f"QUALITY REJECTED: {g.get('name')} = {g.get('value')} "
                f"(limit {g.get('limit')})")
    for w in metrics.get("warnings") or []:
        job.say(f"note: {w}")
    # previews live in their own folder so the mesh folder stays clean, and only the
    # newest few are kept (they are disposable renders, not results)
    prevdir = outdir / "previews"
    prevdir.mkdir(exist_ok=True)
    crop = prevdir / f"{base}_crop.png"
    over = prevdir / f"{base}_overview.png"
    meta = params_doc["_meta"]
    chord = float(meta["chord_mm"])
    le = meta["le"]
    st = float(meta.get("station", 1.0))   # trailing edge by default
    total_mm = float(meta.get("sizing", {}).get("total_mm") or 0.5)
    dy1 = float(meta.get("sizing", {}).get("dy1_mm") or 0) or None
    win = min(0.05, max(0.004, 3.0 * total_mm / chord))   # BL in the bottom third
    if params_doc.get("topology") in mesher.topology.CGRID_MODES:
        win = min(0.30, max(win, 6.0 * total_mm / chord))
    preview_ok = True
    for kind, out in (("crop", crop), ("overview", over)):
        try:
            _render(job, kind, msh, out, station=st, window=win, chord=chord,
                    le=(le[0], None), dy1=dy1, total=total_mm, te=(meta.get("element_te") or [None])[0])
            preview_ok = preview_ok and out.is_file()
        except Exception as exc:
            preview_ok = False
            job.say(f"preview ({kind}) unavailable: {exc}")

    try:                                   # keep the last 8 renders only
        for old in sorted(prevdir.glob("*.png"), key=lambda p: p.stat().st_mtime)[:-8]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
    # The .msh is the only result worth keeping: the case script has already run and
    # the params live in memory, so both are deleted rather than left in the folder.
    meta["_keep"] = False
    for extra in (outdir / f"{base}.py", outdir / f"{base}_params.json"):
        try:
            extra.unlink(missing_ok=True)
        except OSError:
            pass
    return {
        "msh": str(msh), "fluent_msh": metrics.get("fluent_msh"),
        "crop": str(crop), "overview": str(over),
        "_meta": meta,
        "zones": zones,
        "nodes": metrics.get("nodes", 0), "quads": metrics.get("quads", 0),
        "triangles": metrics.get("tris", metrics.get("triangles", 0)),
        "min_sj": metrics.get("min_sj"), "min_sicn": metrics.get("min_sicn"),
        "min_tri_sicn": metrics.get("min_tri_sicn"),
        "min_core_sicn": metrics.get("min_core_sicn"),
        "sj_share": metrics.get("sj_share_ok"), "inverted": metrics.get("inverted", 0),
        "sj_hist": metrics.get("sj_hist"), "sj_edges": metrics.get("sj_edges"),
        "element_le_x": metrics.get("element_le_x"),
        "element_chord": metrics.get("element_chord"),
        "cgrid_wake_rows": metrics.get("cgrid_wake_rows"),
        "cgrid_wake_columns": metrics.get("cgrid_wake_columns"),
        "cgrid_blocks": metrics.get("cgrid_blocks"),
        "cgrid_block_rows": metrics.get("cgrid_block_rows"),
        "cgrid_far_ratio": metrics.get("cgrid_far_ratio"),
        "cgrid_wake_quads": metrics.get("cgrid_wake_quads"),
        "cgrid_nose_guides": metrics.get("cgrid_nose_guides"),
        "cgrid_core_quads": metrics.get("cgrid_core_quads"),
        "cgrid_core_sj": metrics.get("cgrid_core_sj"),
        "cgrid_top_gap_ratio": metrics.get("cgrid_top_gap_ratio"),
        "cgrid_element_dy1_mm": metrics.get("cgrid_element_dy1_mm"),
        "min_angle_deg": metrics.get("min_angle_deg"),
        "quads_below_15deg": metrics.get("quads_below_15deg"),
        "worst_cell": metrics.get("worst_cell"),
        "passed": passed, "gates": gates, "failed_gates": failed_gates,
        "warnings": metrics.get("warnings") or [],
        "preview_ok": preview_ok,
        "size_mb": round(msh.stat().st_size / 1e6, 2),
    }


def _result_valid(result: dict | None) -> bool:
    """A finished job needs a real .msh with cells in it and a full report."""
    if not isinstance(result, dict):
        return False
    msh = result.get("msh")
    if not msh:
        return False
    path = Path(msh)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
    except OSError:
        return False
    cells = sum(int(result.get(key) or 0) for key in ("quads", "triangles"))
    return cells > 0


def run_job(job: Job, payload: dict) -> None:
    try:
        job.begin()
        job.say("reading coordinates", 0.05)
        specs = build_elements(payload)

        s, per_element = resolve_sizing(payload, specs)
        job.say(f"y+ {s.y_plus:.2f} → dy1 {s.dy1_mm:.5f} mm · Re {s.re_chord:,.0f}", 0.1)
        if len(per_element) > 1:
            # Re is per chord, so every element gets its own wall-normal sizing.
            job.say("per-element sizing: " + " · ".join(
                f"E{i + 1} c {float(spec.chord_mm):.0f} mm Re {size.re_chord:,.0f} "
                f"dy1 {size.dy1_mm:.5f} mm y+ {size.y_plus:.2f}"
                for i, (spec, size) in enumerate(zip(specs, per_element))), 0.12)

        plan = output.resolve(payload)
        outdir, base = plan.mesh_dir, plan.base
        job.outdir, job.base = outdir, base

        params = mesh_params(payload, s.dy1_mm,
                             tuple(size.dy1_mm for size in per_element)
                             if len(per_element) > 1 else None).__dict__.copy()
        result = None
        for attempt in range(2):
            pts = placement.place(specs,
                                  stack_aoa_deg=float(payload["elements"][0].get("stack_aoa", 0.0)))
            chord = float(np.ptp(pts[0][:, 0]))
            le = pts[0][int(np.argmin(pts[0][:, 0]))]

            # overlapping elements make gmsh grind for minutes on a degenerate domain:
            # refuse early with the measured gap instead
            for a, b in itertools.combinations(range(len(pts)), 2):
                gap = placement.gap_between(pts[a], pts[b])
                if gap < 0.002 * chord:
                    # offsets and AoA both default to 0 now, so a freshly uploaded
                    # second element sits exactly on the first: say what to change
                    raise ValueError(
                        f"elements {a + 1} and {b + 1} overlap (closest clearance {gap:.1f} mm). "
                        f"Both default to offset 0 and AoA 0 — set element {b + 1}'s "
                        f"offset y to about {-1.1 * (1 + b - a):.2f} × main chord "
                        f"(or raise its offset x) to build a stack")
            doc = {
                "_meta": {"chord_mm": chord, "le": [float(le[0]), float(le[1])],
                          "element_te": [(0.5 * (e[0] + e[-1])).tolist() for e in pts],
                          "elements": len(pts), "station": float(payload.get("station", 0.25)),
                          "sizing": s.as_dict(),
                          "sizing_per_element": [size.as_dict() for size in per_element]},
                **params,
            }
            (outdir / f"{base}_params.json").write_text(json.dumps(doc, indent=2))

            # Validate the effective parameters BEFORE anything request-shaped
            # reaches generated source or a subprocess: script_emit interpolates
            # params into the case script, so an invalid-but-interpolatable
            # value (e.g. a crafted msh_version) must die here, not inside the
            # child after its source has already been parsed and started.
            # Mirror mesher.build's promotion so validation checks the EFFECTIVE
            # topology: quad/tri with geometry layers becomes cgrid_quad/cgrid,
            # whose constraints (fan columns, guides, layers, domain, MSH
            # version) must hold before anything is emitted or executed.
            effective = mesher.MeshParams(**params)
            if effective.layered_core and effective.topology in ("tri", "quad"):
                effective = mesher.dataclasses.replace(
                    effective,
                    topology="cgrid_quad" if effective.topology == "quad" else "cgrid")
            effective.validate()
            script = script_emit.emit(outdir / f"{base}.py", name=base, params=params, elements=pts)
            job.say(f"wrote {script.name} + params.json", 0.2)

            msh, metrics = _run_script(job, script, outdir, base)
            result = _finish(job, msh, outdir, base, doc, metrics)
            if plan.want_fluent and result.get("msh"):
                native = _to_fluent(Path(result["msh"]), plan.fluent_msh, job)
                if native is not None:
                    result["fluent_msh"] = str(native)
            if int(metrics.get("inverted") or 0) == 0:
                break
            if attempt == 0:
                job.say(f"{metrics['inverted']} inverted cell(s) — refitting with a finer wall "
                        f"discretisation and meshing again", 0.55)
                for spec in specs:
                    spec.n_per_surface = int(spec.n_per_surface * 1.6)
                    spec.foil = None
                msh.unlink(missing_ok=True)
        job.result = result
        inverted = int((result or {}).get("inverted") or 0)
        if inverted:
            # a mesh with inverted cells is not a deliverable: report failure, keep artifacts
            job.complete("error", (f"{inverted} inverted cell(s) survived refinement — reduce "
                                   f"growth rate, add wall resolution, or lower max size"))
            job.say(f"ERROR: {job.error}", 1.0)
            return
        if not _result_valid(result):
            job.complete("error", "mesh report is incomplete: no cells or no .msh artifact")
            job.say(f"ERROR: {job.error}", 1.0)
            return
        if result.get("passed") is not True:
            # distinct from "done with warnings": the mesh exists but a quality gate rejected it
            failed = result.get("failed_gates") or []
            detail = ", ".join(failed) if failed else "no passing verdict in the report"
            job.complete("error", f"quality gates failed ({detail}) — mesh is not a deliverable")
            job.say(f"ERROR: {job.error}", 1.0)
            return
        job.say("done", 1.0)
        job.complete("done")
    except Exception as exc:
        job.complete("error", str(exc))
        job.say(f"ERROR: {exc}")
        job.log.extend(traceback.format_exc().splitlines()[-6:])
    finally:
        if job.finished is None:
            job.finished = time.time()
        _persist(job)


def _validate_element_count(payload: dict) -> None:
    mesher.topology.validate_element_count(
        payload.get("mesh", {}).get("topology", "quad"), len(payload.get("elements") or []))


def start_mesh(payload: dict) -> Job:
    _validate_element_count(payload)
    job = new_job("mesh")
    threading.Thread(target=run_job, args=(job, payload), daemon=True).start()
    return job


def start_batch(payload: dict) -> Job:
    _validate_element_count(payload)
    job = new_job("batch")
    threading.Thread(target=_run_batch, args=(job, payload), daemon=True).start()
    return job


KNOBS = ("stack_aoa", "last_aoa")
MAX_CASES = 200


def _sweep_values(start: float, stop: float, step: float, cap: int = MAX_CASES) -> list[float]:
    """The knob values a sweep visits: ``start`` first, never past ``stop``.

    The old ``round((stop-start)/step)`` overshoots — 0..10 step 6 produced
    0, 6, 12 — so take whole steps only. A reverse range (stop < start) walks
    downwards with the same magnitude. The count is capped before any case is
    allocated: 500 cases used to start 500 gmsh runs with no guard.
    """
    for name, value in (("start", start), ("stop", stop), ("step", step)):
        if not np.isfinite(value):
            raise ValueError(f"batch {name} must be a finite number")
    if step == 0:
        raise ValueError("batch step must be non-zero")
    sign = 1.0 if stop >= start else -1.0
    span = abs(stop - start)
    count = int(np.floor(span / abs(step) + 1e-9)) + 1
    if count > cap:
        raise ValueError(f"sweep would run {count} cases; the limit is {cap} — "
                         f"raise the step or narrow start..stop")
    return [start + i * sign * abs(step) for i in range(count)]


def _run_batch(job: Job, payload: dict) -> None:
    """Sweep stack AoA or last-element AoA, one folder per case."""
    import csv

    try:
        job.begin()
        b = payload["batch"]
        knob = str(b.get("knob", "stack_aoa"))
        if knob not in KNOBS:
            raise ValueError(f"unknown sweep knob {knob!r}; expected one of {KNOBS}")
        start = float(b.get("start", 0.0))
        stop = float(b.get("stop", 10.0))
        step = abs(float(b.get("step", 2.5)))
        values = _sweep_values(start, stop, step)
        root = Path(payload["output"]["dir"]).expanduser()
        base = (payload["output"].get("base_name") or "case").strip() or "case"
        root.mkdir(parents=True, exist_ok=True)
        want_fluent = bool(b.get("fluent"))
        mesh_dir, fluent_dir = output.sweep_dirs(root, knob, start, stop, step)
        # the batch job needs its own outdir, or the UI's manifest link has nothing to hang on
        job.outdir, job.base = mesh_dir, base
        job.say(f"sweep folder {mesh_dir.name}" + (" (+ fluent)" if want_fluent else ""), 0.01)

        rows = []
        for i, val in enumerate(values):
            sub = payload.copy()
            sub["elements"] = [dict(e) for e in payload["elements"]]
            if knob == "stack_aoa":
                sub["elements"][0]["stack_aoa"] = val
            else:
                sub["elements"][-1]["aoa_deg"] = val
            name = output.case_name(base, i, knob, val)
            sub["output"] = {"mesh_dir": str(mesh_dir), "fluent_dir": str(fluent_dir),
                             "base_name": name, "fluent": want_fluent}
            job.say(f"[{i+1}/{len(values)}] {name}", i / max(len(values), 1))

            cj = Job(id=f"{job.id}-{i}", kind="case")
            run_job(cj, sub)
            if cj.status != "done":
                job.log.extend(cj.log[-12:])
                raise RuntimeError(f"case {name} failed: {cj.error}")
            r = cj.result
            # C-grid reports SICN on the real core triangles; the legacy per-quad value
            # is meaningless for the ultra-thin layer quads and would look alarming.
            rows.append({"case": name, "knob": knob, "value": val, "nodes": r["nodes"],
                         "quads": r["quads"], "triangles": r["triangles"],
                         "min_sj": r.get("min_sj"),
                         "min_sicn": r.get("min_core_sicn") if r.get("min_core_sicn") is not None else r["min_sicn"],
                         "gates_pass": r.get("passed"), "msh": r["msh"],
                         "fluent_msh": r.get("fluent_msh")})

        manifest = mesh_dir / f"{output._safe(base)}_manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        job.result = {"manifest": str(manifest), "cases": rows,
                      "dir": str(mesh_dir), "fluent_dir": str(fluent_dir) if want_fluent else None}
        job.say(f"sweep complete: {len(rows)} cases", 1.0)
        job.complete("done")
    except Exception as exc:
        job.complete("error", str(exc))
        job.say(f"ERROR: {exc}")
    finally:
        if job.finished is None:
            job.finished = time.time()
        _persist(job)