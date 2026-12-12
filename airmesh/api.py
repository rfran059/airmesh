"""FastAPI app: upload -> size -> mesh -> preview, plus parametric batch."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import gmsh_open, io_airfoil as io
from . import runner, sizing, sizefield
from .processes import headless_kwargs

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
RUNS = ROOT / "runs"
UPLOADS = RUNS / "uploads"
# A crop render is a gmsh read + matplotlib draw on a small mesh: 30 s is already
# generous, and without a timeout a wedged child pinned an entire server thread.
PREVIEW_TIMEOUT_S = 30
for d in (RUNS, UPLOADS):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="airmesh", version="0.1.0", docs_url="/api/docs")
STARTED = time.time()
# Restore finished jobs so the artifact buttons keep working across a server restart.
runner.load_history()


def _safe_filename(name: str | None, fallback: str = "airfoil.txt") -> str:
    """Basename only: a browser-supplied name must not escape the upload folder."""
    base = Path(name or fallback).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return base[:120] or fallback


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    """Report gmsh presence. Never calls gmsh here: initialize() sets a signal
    handler and is illegal off the main thread (FastAPI runs sync endpoints in a
    threadpool), so the version comes from package metadata instead."""
    from importlib.metadata import version

    try:
        gmsh_version = version("gmsh")
    except Exception:
        gmsh_version = "missing"
    # A server left running across an edit hands the new code old kwargs, which surfaces
    # to the user as "MeshParams.__init__() got an unexpected keyword argument".
    stale = sorted(p.name for p in Path(__file__).resolve().parent.glob("*.py")
                   if p.stat().st_mtime > STARTED)
    return {"ok": gmsh_version != "missing", "gmsh": gmsh_version, "runs": str(RUNS),
            "stale": stale}


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)) -> dict:
    if not 1 <= len(files) <= 5:
        raise HTTPException(400, "upload 1 to 5 coordinate files")
    batch = Path(tempfile.mkdtemp(dir=UPLOADS))
    out = []
    for f in files:
        dest = batch / _safe_filename(f.filename)
        dest.write_bytes(await f.read())
        try:
            foil = io.load(dest)
        except Exception as exc:
            raise HTTPException(400, f"{dest.name}: {exc}") from exc
        t, xc = io.max_thickness(foil)
        # The wall density the operator should start from is the file's own: one station
        # per imported point on the denser of the two surfaces. The loaded contour is
        # rotated TE-first, so the leading-edge index splits it into upper (TE->LE) and
        # lower (LE->TE) and the nose point is shared by both.
        le = foil._leading_index()
        n_per_surface = max(4, le + 1, len(foil.coords) - le)
        out.append({
            "name": foil.name, "path": str(dest), "chord": round(foil.chord, 4),
            "points": int(len(foil.coords)), "points_in": foil.points_in,
            "n_per_surface": n_per_surface,
            "closed_te": foil.closed_te, "te_gap": round(foil.te_gap, 5),
            "thickness_pct": round(100 * t / foil.chord, 2), "thickness_x": round(xc, 3),
            "notes": foil.notes,
        })
    return {"files": out}


@app.get("/api/sizing")
def get_sizing(U: float = 30.0, rho: float = 1.225, T_c: float = 15.0, chord_mm: float = 240.5,
              mode: str = "yplus", y_plus: float = 1.0, dy1_mm: float | None = None,
              dy1s: str | None = None,
              layers: int = 16, growth: float = 1.2,
              surface_spacing_mm: float | None = None,
              chords: str | None = None) -> dict:
    try:
        flow = sizing.Flow(U=U, rho=rho, T_c=T_c, chord_mm=chord_mm)
        requested = [float(v) for v in chords.split(",") if v.strip()] if chords else []
        # In height mode the first-layer height is typed per element, so the panel can
        # print one y+ per element instead of the same number N times.
        per_dy1 = [float(v) for v in dy1s.split(",") if v.strip()] if dy1s else None
        if per_dy1 is not None and len(per_dy1) != len(requested or [chord_mm]):
            raise HTTPException(400, "dy1s needs one height per chord")
        s = sizing.solve(flow, mode=mode, y_plus=y_plus, dy1_mm=dy1_mm, layers=layers,
                         growth=growth, surface_spacing_mm=surface_spacing_mm)
        # Each element sizes at its own chord Reynolds number; the panel lists both.
        per = sizing.solve_elements(
            sizing.Flow(U=U, rho=rho, T_c=T_c), requested or [chord_mm],
            mode=mode, y_plus=y_plus,
            dy1_mm=(per_dy1 if mode == "height" and per_dy1 is not None else dy1_mm),
            layers=layers,
            growth=growth, surface_spacing_mm=surface_spacing_mm)
        d = s.as_dict()
        d["mu"] = flow.viscosity()
        d["nu"] = flow.viscosity() / rho
        d["elements"] = [dict(size.as_dict(), chord_mm=round(chord, 4))
                         for chord, size in zip(requested or [chord_mm], per)]
    except HTTPException:
        raise
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        # malformed query values (chords=1,,x) must answer 400 JSON, not a 500 traceback
        raise HTTPException(400, f"sizing: {exc}") from exc
    return d


@app.post("/api/mesh")
def post_mesh(payload: dict[str, Any]) -> dict:
    try:
        return {"job": runner.start_mesh(payload).id}
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/sizemap")
def post_sizemap(payload: dict[str, Any]) -> FileResponse:
    """Render the background-size field for the payload, without meshing it."""
    from . import placement

    if not payload.get("elements"):
        raise HTTPException(400, "no elements")
    try:
        specs = runner.build_elements(payload)
        elements = placement.place(specs)
        s = runner.resolve_dy1(payload)
    except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc

    m = payload.get("mesh", {})
    if m.get("topology") in ("cgrid", "cgrid_quad", "cgrid_blocks"):
        raise HTTPException(400, "C-grid uses explicit layer and wake blocks; generate the mesh to inspect them")
    out = Path(tempfile.mkdtemp(prefix="sizemap_")) / "sizemap.png"
    try:
        sizefield.render(
            out, elements,
            max_size_mm=float(m.get("max_size_mm", 30.0)),
            dy1_mm=float(s.dy1_mm),
            layers=int(payload.get("sizing", {}).get("layers", 16)),
            growth=float(payload.get("sizing", {}).get("growth", 1.2)),
            core_far_mult=float(m.get("core_far_mult", 0.0)),
            channel_size_mm=float(m.get("channel_size_mm", 0.0)),
            channel_length_c=float(m.get("channel_length_c", 1.0)),
            wake=bool(m.get("wake")),
            wake_width_c=float(m.get("wake_width_c", 0.25)),
            wake_length_c=float(m.get("wake_length_c", 2.0)),
            wake_ratio=float(m.get("wake_ratio", 0.25)),
            inlet_c=float(m.get("inlet_c", 2.0)), outlet_c=float(m.get("outlet_c", 4.0)),
            top_c=float(m.get("top_c", 2.0)), bottom_c=float(m.get("bottom_c", 2.0)),
        )
    except (ValueError, TypeError, ZeroDivisionError, KeyError) as exc:
        # a growth of exactly 1 or a malformed mesh block is user input, not a server fault
        raise HTTPException(400, f"size map: {exc}") from exc
    return FileResponse(out, media_type="image/png")


@app.post("/api/upload-outline")
async def upload_outline(file: UploadFile = File(...)) -> dict:
    """Parse one optional outline file for the visual-only placement overlay.

    Kept separate from /api/upload: an outline is never appended to the meshed
    element list, so it cannot affect placement, the domain or a sweep.
    """
    batch = Path(tempfile.mkdtemp(dir=UPLOADS))
    dest = batch / _safe_filename(file.filename, "outline.txt")
    dest.write_bytes(await file.read())
    try:
        foil = io.load(dest)
    except Exception as exc:
        raise HTTPException(400, f"{dest.name}: {exc}") from exc
    return {"name": foil.name, "path": str(dest), "chord": round(foil.chord, 4),
            "points": int(len(foil.coords)), "points_in": foil.points_in,
            "closed_te": foil.closed_te}


@app.post("/api/placement-preview")
def post_placement_preview(payload: dict[str, Any]) -> FileResponse:
    """Coordinate-only placement preview: same placement + domain rule as the
    mesher, no gmsh build. An optional outline is drawn by itself and only here;
    with no elements it is the whole preview, so a reference section can be
    inspected before any coordinates are loaded.
    """
    from . import placement, placement_preview, thin_airfoil

    specs = runner.build_elements(payload) if payload.get("elements") else []
    try:
        stack_aoa = float((payload.get("elements") or [{}])[0].get("stack_aoa", 0.0))
        elements = placement.place(specs, stack_aoa_deg=stack_aoa) if specs else []
        outline = estimate = None
        o = payload.get("outline") or {}
        if o.get("path"):
            outline, line = placement_preview.reference_geometry(
                o["path"],
                chord_mm=float(o.get("chord_mm") or (specs[0].chord_mm if specs else 100.0)),
                dx_mm=float(o.get("dx_mm", 0.0)),
                dy_mm=float(o.get("dy_mm", 0.0)),
                aoa_deg=float(o.get("aoa_deg", 0.0)),
                mirror=o.get("mirror", "auto"),
            )
            estimate = thin_airfoil.section_lift(line)
            if o.get("camber") is True:
                outline = line
        if not elements and outline is None:
            raise ValueError("no elements or outline to preview")
        svg, meta = placement_preview.svg(elements, mesh=payload.get("mesh", {}),
                                          outline=outline)
    except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc

    meta["thin_airfoil"] = estimate
    meta["camber"] = bool(outline is not None and o.get("camber") is True)
    meta["svg"] = svg
    return meta


@app.post("/api/batch")
def post_batch(payload: dict[str, Any]) -> dict:
    if not payload.get("batch"):
        raise HTTPException(400, "batch settings missing")
    try:
        return {"job": runner.start_batch(payload).id}
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/jobs/{jid}")
def get_job(jid: str) -> dict:
    job = runner.JOBS.get(jid)
    if job is None:
        raise HTTPException(404, "unknown job")
    return job.snapshot()


@app.get("/api/file/{jid}/{name:path}")
def get_file(jid: str, name: str) -> FileResponse:
    job = runner.JOBS.get(jid)
    if job is None or job.outdir is None:
        raise HTTPException(404, "unknown job")
    target = (job.outdir / name).resolve()
    if not target.is_relative_to(job.outdir.resolve()) or not target.exists():
        raise HTTPException(404, "no such artifact")
    return FileResponse(target)


@app.get("/api/preview/{jid}")
def get_preview(jid: str, station: float = 1.0, window: float = 0.0,
                element: int = 0) -> FileResponse:
    """Render through preview_cli in a child process: gmsh may not be initialised
    inside the server process (signal handler, main-thread only).

    ``window`` = 0 means "size it from the inflation thickness" (~2.5x the stack).
    """
    job = runner.JOBS.get(jid)
    if job is None or not job.result.get("msh"):
        raise HTTPException(404, "no mesh for this job")
    msh = Path(job.result["msh"])
    meta = job.result.get("_meta") or json.loads(
        Path(job.result["params_json"]).read_text())["_meta"]
    chord = float(meta["chord_mm"])
    # preview a chosen element: station 1.0 is its trailing edge
    le_x = float(meta["le"][0])
    le_list = job.result.get("element_le_x") or []
    ch_list = job.result.get("element_chord") or []
    if le_list and 0 <= element < len(le_list):
        le_x = float(le_list[element])
        chord = float(ch_list[element]) or chord
    if window <= 0:
        total_mm = float(meta.get("sizing", {}).get("total_mm") or 0.5)
        window = min(0.05, max(0.004, 3.0 * total_mm / chord))
    prevdir = msh.parent / "previews"
    prevdir.mkdir(exist_ok=True)
    png = prevdir / f"_crop_{jid}_{element}_{station:.5f}_{window:.6f}.png"
    cmd = [sys.executable, "-m", "airmesh.preview_cli", "--msh", str(msh), "--out", str(png),
           "--kind", "crop", "--station", str(station), "--window", str(window),
           "--chord", str(chord), "--le-x", str(le_x)]
    te = meta.get("element_te") or []
    if 0 <= element < len(te):
        cmd += ["--te", *map(str, te[element])]
    dy1 = float(meta.get("sizing", {}).get("dy1_mm") or 0) or None
    if dy1:
        cmd += ["--dy1", str(dy1)]
    total = float(meta.get("sizing", {}).get("total_mm") or 0) or None
    if total:
        cmd += ["--total", str(total)]
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                              timeout=PREVIEW_TIMEOUT_S, **headless_kwargs())
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, f"preview timed out after {PREVIEW_TIMEOUT_S:g} s") from exc
    if proc.returncode != 0 or not png.exists():
        raise HTTPException(500, f"preview failed: {(proc.stderr or '').strip()[-300:]}")
    return FileResponse(png, media_type="image/png")


_LAST_OPEN: dict[str, float] = {}
_OPEN_LOCK = threading.Lock()
_LOCAL_NAMES = {"localhost"}


def _loopback_host(netloc: str | None) -> bool:
    """Accept localhost / 127.0.0.0-8 / ::1, including a :port suffix."""
    if not netloc:
        return False
    host = netloc.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return False
        host = host[1:end]
    elif host.count(":") == 1:
        host = host.rsplit(":", 1)[0]
    if host in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_port(netloc: str) -> int | None:
    """Port from a Host/Origin netloc, or None when absent/invalid."""
    tail = netloc.rsplit("]", 1)[-1] if netloc.startswith("[") else netloc
    if ":" not in tail:
        return None
    try:
        return int(tail.rsplit(":", 1)[1])
    except ValueError:
        return None


def _require_local(request: Request) -> None:
    """Native actions are for the loopback UI only.

    Checking Host blocks DNS-rebinding; Origin / Sec-Fetch-Site block a page on
    another site from POSTing to the local server.
    """
    host = request.headers.get("host")
    if not _loopback_host(host):
        raise HTTPException(403, "Gmsh launch is limited to the local UI")
    origin = request.headers.get("origin")
    if origin:
        if origin == "null":
            raise HTTPException(403, "cross-origin Gmsh launch is not allowed")
        try:
            parsed = urlsplit(origin)
            origin_port = parsed.port
        except ValueError as exc:
            raise HTTPException(403, "malformed origin") from exc
        if parsed.scheme not in ("http", "https") or not _loopback_host(parsed.netloc):
            raise HTTPException(403, "cross-origin Gmsh launch is not allowed")
        host_port = _host_port(host or "")
        if origin_port is not None and host_port is not None and origin_port != host_port:
            raise HTTPException(403, "origin port does not match the local UI")
    if (request.headers.get("sec-fetch-site") or "").lower() == "cross-site":
        raise HTTPException(403, "cross-site Gmsh launch is not allowed")


@app.post("/api/open-gmsh/{jid}")
def post_open_gmsh(jid: str, request: Request) -> dict:
    """Open the mesh artifact of a *finished* job in the local Gmsh GUI.

    The client supplies only a job id: the path always comes from the server's
    job registry and must still live inside that job's output folder.
    """
    _require_local(request)
    job = runner.JOBS.get(jid)
    if job is None:
        raise HTTPException(404, "unknown job")
    if job.kind != "mesh" or job.status != "done" or job.error:
        raise HTTPException(409, "open in Gmsh needs a finished mesh job")
    if job.outdir is None or not job.result.get("msh"):
        raise HTTPException(409, "this job has no mesh artifact")

    root = job.outdir.resolve()
    target = Path(job.result["msh"]).resolve()
    if target.suffix.lower() != ".msh" or not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(404, "no such artifact")

    now = time.monotonic()
    with _OPEN_LOCK:
        if now - _LAST_OPEN.get(jid, 0.0) < gmsh_open.MIN_INTERVAL_S:
            raise HTTPException(429, "Gmsh is already opening for this job")
        _LAST_OPEN[jid] = now
    try:
        info = gmsh_open.launch(target)
    except (OSError, ValueError, RuntimeError) as exc:
        with _OPEN_LOCK:
            _LAST_OPEN.pop(jid, None)
        raise HTTPException(503, f"could not start Gmsh: {exc}") from exc
    return {"ok": True, "job": jid, "artifact": target.name, "launcher": info["method"]}


@app.post("/api/export-fluent/{jid}")
def post_export_fluent(jid: str, request: Request) -> dict:
    """Write the Fluent 2D export for a finished job, on demand.

    The mesh is read back from this job's own .msh, so nothing is re-meshed and
    the client never supplies a path. Converting here (rather than during the
    build) keeps a Fluent copy out of every run unless it was asked for.
    """
    _require_local(request)
    job = runner.JOBS.get(jid)
    if job is None:
        raise HTTPException(404, "unknown job")
    if job.kind != "mesh" or job.status != "done" or job.error:
        raise HTTPException(409, "Fluent export needs a finished mesh job")
    if job.outdir is None or not job.result.get("msh"):
        raise HTTPException(409, "this job has no mesh artifact")

    root = job.outdir.resolve()
    msh = Path(job.result["msh"]).resolve()
    if msh.suffix.lower() != ".msh" or not msh.is_relative_to(root) or not msh.is_file():
        raise HTTPException(404, "no such artifact")
    out = msh.with_name(msh.stem + "_fluent.msh")
    if msh.parent.name == "mesh":          # standard layout: mesh/ and fluent/ are siblings
        out = msh.parent.parent / "fluent" / f"{msh.stem}_fluent.msh"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_relative_to(root) and out.exists() and out.stat().st_mtime >= msh.stat().st_mtime:
        job.result["fluent_msh"] = str(out)
        return {"ok": True, "job": jid, "artifact": out.name, "cached": True}

    proc = subprocess.run([sys.executable, "-m", "airmesh.fluent_cli",
                           "--msh", str(msh), "--out", str(out)],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=300, **headless_kwargs())
    if proc.returncode != 0 or not out.is_file():
        tail = (proc.stderr or "").strip().splitlines()[-1:] or ["conversion failed"]
        raise HTTPException(500, f"Fluent export failed: {tail[0]}")
    job.result["fluent_msh"] = str(out)
    return {"ok": True, "job": jid, "artifact": out.name, "cached": False}


@app.get("/api/fs")
def list_dir(path: str | None = None) -> dict:
    try:
        base = Path(path).expanduser() if path else Path.home() / "hermes workspace"
    except (OSError, ValueError) as exc:
        raise HTTPException(400, f"invalid path: {exc}") from exc
    if not base.exists():
        if path:
            raise HTTPException(400, f"no such folder: {base}")
        base = Path.home()
    # It must be a directory: opening a file as a folder used to raise NotADirectoryError
    # straight out of the handler.
    if not base.is_dir():
        raise HTTPException(400, f"not a folder: {base}")
    try:
        dirs = sorted(p.name for p in base.iterdir()
                      if p.is_dir() and not p.name.startswith("."))
    except OSError as exc:
        raise HTTPException(400, f"cannot read {base}: {exc}") from exc
    return {"path": str(base), "parent": str(base.parent), "dirs": dirs,
            "writable": _writable(base)}


def _writable(p: Path) -> bool:
    """Probe write access with a unique throwaway file, cleaned up even on failure."""
    probe = None
    try:
        fd, probe = tempfile.mkstemp(prefix=".airmesh_probe_", dir=p)
        os.close(fd)
        return True
    except (OSError, ValueError):
        return False
    finally:
        if probe:
            try:
                os.unlink(probe)
            except OSError:
                pass


app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
