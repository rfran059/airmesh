"""FastAPI app: upload -> size -> mesh -> preview, plus parametric batch."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import gmsh_open, io_airfoil as io
from . import output as _output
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


def _store_upload(batch: Path, filename: str | None, data: bytes,
                  fallback: str = "airfoil.txt") -> tuple[Path, str]:
    """Write one upload under ``batch`` without ever overwriting a sibling.

    Two files named ``wing.dat`` in one request (or one already on disk) would
    otherwise collapse onto one path and the first would silently vanish.  The
    sanitised display name is preserved in the response metadata; only the
    stored filename gains a short unique suffix when it would collide.
    """
    display = _safe_filename(filename, fallback)
    dest = batch / display
    # Exclusive creation with retry: a collision on the generated name must
    # never overwrite an existing upload (check-then-write races included).
    for _attempt in range(8):
        try:
            with open(dest, "xb") as fh:
                fh.write(data)
            return dest, display
        except FileExistsError:
            dest = batch / f"{dest.stem}_{uuid.uuid4().hex[:8]}{dest.suffix}"
    raise FileExistsError(f"could not allocate a unique upload name for {display!r}")


# --------------------------------------------------------------------------
# artifact registry (job.artifacts: logical name -> absolute path)
# --------------------------------------------------------------------------
# The registry is the ONLY download source. Legacy pre-registry history rows
# are migrated explicitly at restore time in runner.load_history(); there is
# deliberately no runtime fallback to job.result here.


def _job_artifacts(job) -> dict[str, Any]:
    """The job's published artifacts — the registry is authoritative.

    An existing `artifacts` dict (even empty, e.g. a running or rejected job)
    is returned as-is: falling back to `job.result` then would expose staged,
    not-yet-published paths. Legacy migration from result keys happens once,
    explicitly, in runner.load_history() at restore time.
    """
    arts = getattr(job, "artifacts", None)
    if isinstance(arts, dict):
        return dict(arts)
    return {}


def _register_artifact(job, name: str, path: str | Path) -> None:
    """Publish ``name`` -> ``path`` on the job's registry (creating it if absent)."""
    arts = getattr(job, "artifacts", None)
    if not isinstance(arts, dict):
        arts = {}
        try:
            job.artifacts = arts
        except (AttributeError, TypeError):      # a slotted/immutable Job
            return
    arts[name] = str(path)


def _publish_fluent(job, path: Path) -> None:
    """Transactionally register the Fluent copy: persist candidate, THEN commit.

    Per-job registration lock serializes concurrent exports. The candidate
    state is built detached and persisted strict (via _persist's state
    override) WITHOUT touching the live job; commit_public installs it only
    after durability succeeds. A persistence failure therefore never becomes
    visible to snapshots/downloads and never poisons the cache — there is
    no intermediate state to roll back.

    IndeterminateCommitError (history replace landed, directory sync or
    reconciliation failed) propagates UNTOUCHED: callers must not remove
    candidate artifacts or restore shared bytes — committed history may
    already reference them.
    """
    from . import runner as _r
    _IND = getattr(_r, "IndeterminateCommitError", None)
    _DUR = getattr(_r, "DurableCommittedError", None)
    lock = getattr(job, "_fluent_lock", None)
    if lock is None:                       # foreign job-like objects only
        import threading as _th
        lock = _th.RLock()
        try:
            job._fluent_lock = lock
        except (AttributeError, TypeError):
            pass
    with lock:
        candidate_result = dict(getattr(job, "result", None) or {})
        candidate_result["fluent_msh"] = str(path)
        candidate_artifacts = dict(getattr(job, "artifacts", None) or {})
        candidate_artifacts["fluent_msh"] = str(path)
        try:
            runner._persist(job, strict=True,
                            state={"result": candidate_result,
                                   "artifacts": candidate_artifacts})
        except BaseException as exc:
            if _IND is not None and isinstance(exc, _IND):
                # Indeterminate: history may already reference the candidate.
                # Mark the JOB pending so the runner finalizer (same lock)
                # can never overwrite the committed row with stale state.
                try:
                    job._registration_pending = True
                except (AttributeError, TypeError):
                    pass
                raise
            raise HTTPException(500, f"Fluent export could not be recorded: {exc}") from exc
        # === DURABLE COMMIT POINT ===
        # Strict persistence succeeded: durable history now references the
        # candidate. Pending state is set HERE, before any fallible live
        # synchronization, and cleared only after it succeeds. From this
        # point NO pre-commit artifact rollback may ever run, whatever
        # exception (incl. BaseException) live sync raises: the committed
        # state is carried by JOB-LEVEL pending + DurableCommittedError.
        try:
            job._registration_pending = True
        except (AttributeError, TypeError):
            pass
        try:
            commit = getattr(job, "commit_public", None)
            if callable(commit):
                commit(candidate_result, candidate_artifacts, getattr(job, "outdir", None))
            else:
                _register_artifact(job, "fluent_msh", path)
                try:
                    job.result["fluent_msh"] = str(path)
                except (TypeError, AttributeError, KeyError):
                    pass
            # Live view adopted the durable candidate: clear pending.
            try:
                job._registration_pending = False
            except (AttributeError, TypeError):
                pass
        except BaseException as _cpe:
            if isinstance(_cpe, BaseException) and not isinstance(_cpe, Exception):
                # BaseException (KeyboardInterrupt/SystemExit) during live
                # sync AFTER strict persistence: still post-commit. Mark
                # pending and re-raise by type — never pre-commit rollback.
                try:
                    job._registration_pending = True
                except (AttributeError, TypeError):
                    pass
                if _DUR is not None:
                    raise _DUR(f"live-state sync interrupted after durable "
                               f"Fluent registration: {_cpe!r}") from _cpe
                raise
            # Live view diverged: mark the JOB pending (finalizer-safe) at
            # the durable-commit point itself, and carry the state by TYPE.
            try:
                job._registration_pending = True
            except (AttributeError, TypeError):
                pass
            if _DUR is not None:
                raise _DUR(f"live-state sync failed after durable Fluent "
                           f"registration: {_cpe}") from _cpe
            raise


def _artifact_table(job) -> dict[str, Path]:
    """Path-only compatibility view derived from ONE authorization traversal
    (see _authorized_artifacts). Kept for callers/tests that need paths;
    security consumers use the (path, identity) pairs directly so no
    intermediate authorization state is ever shared between requests."""
    return {k: v[0] for k, v in _authorized_artifacts(job).items()}


def _authorized_artifacts(job) -> dict[str, tuple[Path, tuple]]:
    """ONE authorization traversal returning request-local (path, identity)
    pairs. Nothing is stored on the job: concurrent requests cannot
    overwrite each other's identities, and path/identity always come from
    the same validation lstat. Fail-closed: entries without a validated
    identity are absent.

    Publication containment is enforced here too: a registered path whose
    resolution escapes the job's trusted roots (its mesh dir, or the sibling
    fluent/ dir in the standard layout) is dropped — so a symlink planted
    over a published file cannot redirect a download outside the plan.
    """
    # Persisted plan boundary: downloads authorize against the roots stored
    # with the job at publish time, NOT a re-derivation from the current
    # filesystem. A mesh/ dir replaced by a symlink after publication does
    # not become trusted — the stored lexical roots are the authority, and
    # resolved artifact paths must still fall inside them.
    stored = getattr(job, "plan_roots", None)
    if stored:
        roots = [Path(p) for p in stored]
    elif job.outdir is not None:
        # Pre-persistence jobs (created before plan_roots existed, incl. test
        # fixtures): derive boundaries from outdir, anchored lexically via
        # trusted_roots — never resolved through descendants. Restored
        # history rows always carry stored roots (validated at restore).
        from .output import trusted_roots
        roots = trusted_roots(job.outdir)
    else:
        return {}                                      # fail closed: no trusted root, nothing served
    # Owned boundary anchored to the STORED lexical mesh root (first stored
    # plan root), not today's resolved outdir: if the mesh dir was replaced
    # by a redirect after publication, resolved checks move with it and
    # would launder the boundary. Stored roots are the authority.
    if stored:
        _mesh_root = Path(stored[0])
    elif job.outdir is not None:
        _mesh_root = Path(job.outdir)
    else:
        _mesh_root = None
    owned_dir = (_mesh_root / ".jobs" / str(getattr(job, "id", ""))) \
        if _mesh_root is not None else None
    pairs: dict[str, tuple[Path, tuple]] = {}
    for name, raw in _job_artifacts(job).items():
        _validated_identity = None
        path = Path(str(raw))
        if not path.is_absolute() and roots:
            path = roots[0] / path
        # Per-entry guard: a looping/unresolvable registered path drops
        # only its own entry, never the whole table or the request.
        # LEAF BINDING: a registered OWNED path whose lexical leaf is a
        # redirect entry is rejected before resolution — following it to
        # another file inside the same owned dir would serve/convert an
        # unregistered file under a registered name.
        try:
            registered_owned = any(part.lower() == ".jobs" for part in path.parts)
            if registered_owned and _output.is_symlink_entry(path):
                continue
            _lex_path = path
            path = path.resolve()
        except (OSError, ValueError, RuntimeError):
            continue
        # Resolved owned path must agree with the intended lexical owned
        # path via the ONE shared validator (restore uses the same routine):
        # lexical equality with <mesh root>/.jobs/<jid>/<basename>, redirect
        # leaves rejected, resolved == unmodified lexical destination.
        # For PERSISTED jobs (stored plan roots present), EVERY deliverable
        # registration must satisfy this — a registration pointing at an
        # operator-facing shared filename is mutable and must never be
        # served/converted as this job's immutable artifact.
        if owned_dir is not None and (registered_owned or stored):
            _mesh_root_path = _mesh_root if _mesh_root is not None else owned_dir.parent.parent
            if not _output.registry_owned_ok(_lex_path, _mesh_root_path, getattr(job, "id", "")):
                continue
        # Identity capture (ALL entries): the identity from THIS entry's
        # validation lstat is carried to consumers. Regular-file +
        # exclusive-link required; no identity, no entry (fail-closed — a
        # file appearing after authorization has no authorized identity).
        try:
            _lst = os.lstat(_lex_path)
            import stat as _stata
            if not _stata.S_ISREG(_lst.st_mode) \
                    or _lst.st_nlink != 1 or not _lst.st_ino:
                continue
            _validated_identity = (_lst.st_dev, _lst.st_ino)
        except OSError:
            continue
        if roots and not any(path.is_relative_to(r) for r in roots):
            continue                                   # symlink escape / stale staging path
        # Job-owned entries must ALSO resolve inside THIS job's own directory.
        if owned_dir is not None and (registered_owned
                or any(part.lower() == ".jobs" for part in path.parts)) \
                and not path.is_relative_to(owned_dir):
            continue
        _pair = (path, _validated_identity)
        pairs[str(name).replace("\\", "/")] = _pair
        pairs.setdefault(path.name, _pair)
        for root in roots:
            try:
                pairs.setdefault(path.relative_to(root).as_posix(), _pair)
            except ValueError:
                pass
    return pairs


def _artifact_identity_table(job) -> dict[str, tuple[Path, tuple]]:
    """Compatibility alias: the single request-local authorization traversal."""
    return _authorized_artifacts(job)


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
        dest, display = _store_upload(batch, f.filename, await f.read())
        try:
            foil = io.load(dest, name=Path(display).stem)
        except Exception as exc:
            raise HTTPException(400, f"{display}: {exc}") from exc
        t, xc = io.max_thickness(foil)
        # The wall density the operator should start from is the file's own: one station
        # per imported point on the denser of the two surfaces. The loaded contour is
        # rotated TE-first, so the leading-edge index splits it into upper (TE->LE) and
        # lower (LE->TE) and the nose point is shared by both.
        le = foil._leading_index()
        n_per_surface = max(4, le + 1, len(foil.coords) - le)
        out.append({
            "name": foil.name, "upload_name": display, "path": str(dest),
            "chord": round(foil.chord, 4),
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
    dest, display = _store_upload(batch, file.filename, await file.read(), "outline.txt")
    try:
        foil = io.load(dest, name=Path(display).stem)
    except Exception as exc:
        raise HTTPException(400, f"{display}: {exc}") from exc
    return {"name": foil.name, "upload_name": display, "path": str(dest),
            "chord": round(foil.chord, 4),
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
                                          outline=outline,
                                          stacked=bool(payload.get("stacked")))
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
def get_file(jid: str, name: str):
    """Serve one *registered* artifact of a job.

    The registry (``job.artifacts``) is the only source of truth: a name that
    exists on disk under outdir but was never published is a 404, so a stray or
    attacker-planted file is not downloadable.  The job id is a path segment
    only; it never widens the lookup beyond the registry.

    DESCRIPTOR-BOUND SERVING: the identity observed during registry
    authorization is carried here; the opened descriptor must match THAT
    identity (not merely a fresh lstat), be a regular file with exactly
    one link, and the pathname must still name it. Bytes stream from the
    descriptor in bounded chunks with guaranteed close on completion,
    disconnect, or construction failure.
    """
    job = runner.JOBS.get(jid)
    if job is None:
        raise HTTPException(404, "unknown job")
    _entry = _artifact_identity_table(job).get(name.replace("\\", "/"))
    if _entry is None:
        raise HTTPException(404, "no such artifact")
    target, _auth_ident = _entry
    import os as _os
    _flags = _os.O_RDONLY
    if hasattr(_os, "O_NOFOLLOW"):
        _flags |= _os.O_NOFOLLOW
    if hasattr(_os, "O_NONBLOCK"):
        _flags |= _os.O_NONBLOCK
    try:
        _fd = _os.open(target, _flags)
    except OSError:
        raise HTTPException(404, "no such artifact")
    _fh = None
    try:
        import stat as _stat_g
        _st = _os.fstat(_fd)
        _opened_ident = (_st.st_dev, _st.st_ino)
        if not _stat_g.S_ISREG(_st.st_mode) or not _st.st_ino or _st.st_nlink != 1:
            raise HTTPException(404, "no such artifact")
        if _auth_ident is None or _opened_ident != _auth_ident:
            raise HTTPException(404, "no such artifact")
        if _output.lstat_identity(target) != _opened_ident \
                or _output.is_symlink_entry(target):
            raise HTTPException(404, "no such artifact")
        _fh = _os.fdopen(_fd, "rb")
        _fd = None

        def _chunks(_f=_fh):
            try:
                while True:
                    _b = _f.read(65536)
                    if not _b:
                        break
                    yield _b
            finally:
                try:
                    _f.close()
                except OSError:
                    pass

        from starlette.responses import StreamingResponse as _SR
        from starlette.background import BackgroundTask as _BT
        _resp = _SR(_chunks(), media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{target.name}"'},
                    background=_BT(_fh.close))
        return _resp
    except BaseException:
        if _fd is not None:
            try:
                _os.close(_fd)
            except OSError:
                pass
        if _fh is not None:
            try:
                _fh.close()
            except OSError:
                pass
        raise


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

    The export lands where the job's output plan puts it (``fluent/`` beside
    ``mesh/`` in the standard layout, otherwise beside the .msh).  It is written
    to a temporary name in that directory and published with ``os.replace`` so a
    killed conversion can never leave a half-written .msh that a later request
    would serve as cached.
    """
    _require_local(request)
    job = runner.JOBS.get(jid)
    if job is None:
        raise HTTPException(404, "unknown job")
    if job.kind != "mesh" or job.status != "done" or job.error:
        raise HTTPException(409, "Fluent export needs a finished mesh job")
    if job.outdir is None:
        raise HTTPException(409, "this job has no mesh artifact")
    # The WHOLE export transaction (cache decision, shared snapshot,
    # conversion, publication, registration, retirement) runs under the
    # job's registration lock: two exports of one job can never interleave
    # snapshots/rollbacks, and a cache hit can never re-register a file a
    # concurrent refresh just retired. Runner publication of this job
    # happens before it is exportable (status done), so no other writer
    # races the shared destination from this job.
    _lock = getattr(job, "_fluent_lock", None)
    if _lock is None:
        import threading as _th
        _lock = _th.RLock()
        try:
            job._fluent_lock = _lock
        except (AttributeError, TypeError):
            pass
    with _lock:
        # A pending (unreconciled) registration from an earlier indeterminate
        # or post-commit failure blocks new transactions: building a
        # candidate from stale live state would overwrite the durable row
        # that reconciliation must preserve. Restart (load_history)
        # reconciles live state from durable history and clears this.
        if getattr(job, "_registration_pending", False):
            raise HTTPException(
                409, "a Fluent registration is pending reconciliation; "
                     "restart the server to reconcile before exporting again")
        return _export_fluent_locked(job, jid)


def _shared_dest_lock(dest: Path, canonical_key=None):
    """Delegate to output.shared_dest_lock (single process-wide registry)."""
    from .output import shared_dest_lock
    return shared_dest_lock(dest, canonical_key=canonical_key)


def _export_fluent_locked(job, jid: str) -> dict:
    # Source mesh comes EXCLUSIVELY from the validated registry
    # (_artifact_table applies containment): a mesh path in job.result that
    # was never registered is not convertible, even if it exists on disk.
    # Authorized identity captured at authorization time, carried into the
    # transaction (single traversal: mesh AND fluent pairs together).
    _auth = _authorized_artifacts(job)
    _msh_entry = _auth.get("msh")
    if _msh_entry is None:
        raise HTTPException(404, "no such artifact")
    msh, _auth_msh_identity = _msh_entry
    if msh.suffix.lower() != ".msh":
        raise HTTPException(404, "no such artifact")
    _fluent_entry = _auth.get("fluent_msh")

    # Destinations derive from the JOB's output plan (job.outdir), never from
    # the owned mesh's immediate parent: published meshes live under
    # mesh/.jobs/<jid>/, so parent-based derivation would miss the standard
    # fluent/ sibling. The registered copy is job-owned; the plan filename
    # is the operator-facing shared copy published alongside it.
    from . import output as _output
    trusted = [Path(p) for p in job.plan_roots] if getattr(job, "plan_roots", None) \
        else _output.trusted_roots(job.outdir)
    # Owned boundary anchored to the STORED lexical mesh root (same anchor
    # downloads use), never today's resolved outdir.
    _mesh_root = Path(job.plan_roots[0]) if getattr(job, "plan_roots", None) \
        else Path(job.outdir)
    owned_dir = _mesh_root / ".jobs" / jid
    # Fresh conversions publish to a NEW immutable owned path (uuid-suffixed):
    # a failed refresh can never overwrite the bytes the current registration
    # serves. The previous owned file is removed only after the new
    # registration is durable.
    owned_out = owned_dir / f"{msh.stem}_fluent_{uuid.uuid4().hex[:8]}.msh"
    # Shared destination from the PERSISTED PLAN: when stored roots carry a
    # distinct Fluent root (roots[1]), it is authoritative — never inferred
    # from directory names. Name-based derivation is only the documented
    # legacy fallback for single-root registrations.
    _fluent_root = None
    if getattr(job, "plan_roots", None) and len(job.plan_roots) > 1:
        _fluent_root = Path(job.plan_roots[1])
    if _fluent_root is not None:
        shared_out = _fluent_root / f"{msh.stem}_fluent.msh"
    else:
        # Single-root legacy registrations: the stored root IS the whole
        # persisted authority. Publish WITHIN it (never infer an
        # unauthorized sibling): <root>/<stem>_fluent.msh.
        _od_lex = Path(job.plan_roots[0]) if getattr(job, "plan_roots", None) \
            else Path(job.outdir)
        shared_out = _od_lex / f"{msh.stem}_fluent.msh"
    # Containment BEFORE any mkdir/write, roots anchored lexically at the
    # plan (see output.trusted_roots): a redirected fluent/ or .jobs/ parent
    # is rejected here, not written through. The shared destination gets the
    # SAME reserved-namespace rejection publish() applies — asserted here,
    # before it is even read for the rollback snapshot.
    # Lexical binding: canonical key captured from the INTENDED path before
    # any resolution of the leaf; assert_contained's result is validated
    # against it but never replaces the intended destination identity.
    _intended_shared = shared_out
    _canon_expected = _output.lexical_canonical(_intended_shared)
    try:
        owned_out = _output.assert_owned(owned_out, trusted, owned_dir)
        _resolved_shared = _output.assert_contained(shared_out, trusted)
        if any(part.lower() == ".jobs" for part in _resolved_shared.parts):
            raise ValueError(f"refusing to publish into the job-owned namespace: {_resolved_shared}")
        # Leaf-redirect rejection: the resolved shared leaf must be the
        # INTENDED operator filename AND the resolved destination must be
        # the intended destination itself (same-basename redirects to a
        # different directory are drift, caught by canonical comparison).
        if _resolved_shared.name != f"{msh.stem}_fluent.msh" \
                or _output.lexical_canonical(_resolved_shared) != _canon_expected:
            raise ValueError(f"shared destination leaf drifted: {_resolved_shared.name}")
        # Deliberately do NOT assign shared_out = _resolved_shared: the
        # transaction binds to the intended LEXICAL destination throughout.
        # Resolution drift between that path and its resolved form is
        # contained-parent behaviour already validated above; every later
        # primitive revalidates containment + canonical key against the
        # lexical path before touching bytes.
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    # Fresh candidate must not pre-exist (no-clobber allocation).
    if owned_out.exists():
        raise HTTPException(409, "export candidate already exists; retry")

    # The transaction binds to the ORIGINAL canonical key captured from the
    # intended lexical destination above — never recaptured here. Lock with
    # that immutable key and revalidate against it after acquisition.
    _canon_shared = _canon_expected
    with _shared_dest_lock(shared_out, canonical_key=_canon_shared):
        if _output.lexical_canonical(shared_out) != _canon_shared:
            raise HTTPException(400, "export destination changed before transaction start")
        return _export_fluent_txn(job, jid, msh, trusted, owned_dir, owned_out, shared_out,
                                  _canon_shared, auth_msh_identity=_auth_msh_identity,
                                  auth_fluent_entry=_fluent_entry)


def _verify_pair(descriptor_path, expected_identity, keep_open=False):
    """Descriptor-bound verification helper for cache evaluation: open
    non-following/nonblocking, require regular + exclusive + identity ==
    expected + pathname binding. Returns bool, or (fd, fstat) when
    keep_open — the caller owns the descriptor through the decision."""
    if expected_identity is None:
        return None if keep_open else False
    _fl = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        _fl |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        _fl |= os.O_NONBLOCK
    try:
        _fd = os.open(descriptor_path, _fl)
    except OSError:
        return None if keep_open else False
    try:
        import stat as _stat_v
        _st = os.fstat(_fd)
        _ok = bool(_stat_v.S_ISREG(_st.st_mode) and _st.st_ino and _st.st_nlink == 1
                and (_st.st_dev, _st.st_ino) == tuple(expected_identity)
                and not _output.is_symlink_entry(descriptor_path)
                and _output.lstat_identity(descriptor_path) == (_st.st_dev, _st.st_ino))
    except OSError:
        _ok = False
        _st = None
    if keep_open:
        if _ok:
            return (_fd, _st)
        os.close(_fd)
        return None
    os.close(_fd)
    return _ok


def _export_fluent_txn(job, jid, msh, trusted, owned_dir, owned_out, shared_out,
                       canon_shared=None, auth_msh_identity=None,
                       auth_fluent_entry=None) -> dict:
    from . import output as _output
    if canon_shared is not None and _output.lexical_canonical(shared_out) != canon_shared:
        raise HTTPException(400, "export destination changed during transaction")
    # Cache hit ONLY on registered provenance: the registered entry must be
    # a lexical (non-redirected) regular file inside this job's owned dir,
    # nonempty, and at least as new as the mesh — and must not alias the
    # mesh or any other registered artifact.
    registered = _job_artifacts(job).get("fluent_msh")
    reg_path = None
    reg_lexical = None
    if registered:
        rp = Path(str(registered))
        if not rp.is_absolute():
            rp = Path(job.outdir).resolve() / rp
        reg_lexical = rp
        # Per-entry guard: a looping registered path can only forfeit the
        # cache, never abort an otherwise valid mesh export.
        try:
            reg_path = rp.resolve()
        except (OSError, ValueError, RuntimeError):
            reg_path = None
    _others = set()
    for _k, _v in _job_artifacts(job).items():
        if _k == "fluent_msh":
            continue
        _p = Path(str(_v))
        if not _p.is_absolute():
            _p = Path(job.outdir).resolve() / _p
        try:
            _others.add(_p.resolve())
        except (OSError, ValueError, RuntimeError):
            continue
    # Identity of the prior fluent registration from the SINGLE
    # AUTHORIZATION TRAVERSAL (never a fresh lookup): a replacement after
    # authorization cannot become the accepted cache candidate, and an
    # absent authorization is a cache miss. PINNED for the whole
    # conversion so the inode cannot be recycled before removal.
    _prior_fluent_identity = auth_fluent_entry[1] if auth_fluent_entry is not None else None
    if auth_fluent_entry is not None:
        reg_path = auth_fluent_entry[0]
        reg_lexical = reg_path
    _retire_journal = _output.InstallJournal()
    _retire_pinned = False
    if reg_path is not None and _prior_fluent_identity is not None:
        _retire_journal.installed_path = reg_path
        _retire_journal.installed_identity = _prior_fluent_identity
        try:
            _retire_pinned = bool(_retire_journal.pin(reg_path))
        except Exception:
            _retire_pinned = False
    _fluent_alias_ok = not any(
        _output.same_file(reg_path, _o) for _o in _others) if reg_path else False
    try:
        # CACHE AUTHORIZATION (descriptor-bound): the ONE shared validator
        # (exact lexical owned path) AND descriptor verification of BOTH
        # the authorized mesh (auth identity) and the cached Fluent file
        # (retirement-pin identity) — regular, exclusive, pathname-bound,
        # nonempty, fresh. Any substitution during evaluation is a cache
        # miss (fresh conversion through the private snapshot), never an
        # acceptance of unverified bytes.
        _cache_ok = False
        from contextlib import ExitStack as _ESc
        _cache_stack = _ESc()
        try:
            if reg_path is not None and reg_lexical is not None and _retire_pinned:
                _mesh_root_c = Path(job.plan_roots[0]) if getattr(job, "plan_roots", None) \
                    else Path(job.outdir)
                if _output.registry_owned_ok(reg_lexical, _mesh_root_c, jid):
                    _mv = _verify_pair(msh, auth_msh_identity, keep_open=True)
                    if _mv is not None:
                        _cache_stack.callback(os.close, _mv[0])   # owned from acquisition
                    _fv = _verify_pair(reg_lexical, _prior_fluent_identity, keep_open=True) \
                        if _mv is not None else None
                    if _fv is not None:
                        _cache_stack.callback(os.close, _fv[0])
                    if _mv is not None and _fv is not None:
                        # RE-FSTAT both retained descriptors immediately
                        # before acceptance: an in-place change or a new
                        # hard link after _verify_pair must flip the
                        # decision to a cache miss. Freshness/size/link
                        # derive from the REVALIDATED metadata.
                        _mst2 = os.fstat(_mv[0])
                        _fst2 = os.fstat(_fv[0])
                        _mst_c, _fst_c = _mv[1], _fv[1]
                        _stable = (
                            (_mst2.st_dev, _mst2.st_ino) == (_mst_c.st_dev, _mst_c.st_ino)
                            and (_fst2.st_dev, _fst2.st_ino) == (_fst_c.st_dev, _fst_c.st_ino)
                            and _mst2.st_nlink == 1 and _fst2.st_nlink == 1
                            and _mst2.st_size == _mst_c.st_size
                            and _fst2.st_size == _fst_c.st_size
                            and getattr(_mst2, "st_mtime_ns", None) == getattr(_mst_c, "st_mtime_ns", None)
                            and getattr(_mst2, "st_ctime_ns", None) == getattr(_mst_c, "st_ctime_ns", None)
                            and getattr(_fst2, "st_mtime_ns", None) == getattr(_fst_c, "st_mtime_ns", None)
                            and getattr(_fst2, "st_ctime_ns", None) == getattr(_fst_c, "st_ctime_ns", None))
                        _cache_ok = bool(
                            _stable
                            and reg_lexical == reg_path
                            and _fst2.st_size > 0
                            and _fst2.st_mtime >= _mst2.st_mtime
                            and not _output.is_symlink_entry(reg_lexical)
                            and _output.lstat_identity(reg_lexical)
                                == (_fst2.st_dev, _fst2.st_ino)
                            and not _output.is_symlink_entry(msh)
                            and _output.lstat_identity(msh)
                                == (_mst2.st_dev, _mst2.st_ino))
        except Exception:
            _cache_ok = False
        if (_cache_ok and reg_path is not None and reg_lexical == reg_path
                and reg_path.is_relative_to(owned_dir) and reg_path not in _others
                and _fluent_alias_ok):
            # Cached registration: same durable-commit protocol as a fresh
            # export. IndeterminateCommitError gets the controlled response;
            # pre-commit failures touch nothing. The ExitStack closes the
            # verification descriptors on EVERY exit (hit, ordinary
            # failure, indeterminate, post-commit sync failure).
            from . import runner as _r
            _IND = getattr(_r, "IndeterminateCommitError", None)
            _DUR = getattr(_r, "DurableCommittedError", None)
            try:
                try:
                    _publish_fluent(job, reg_path)
                except BaseException as _ce:
                    if _IND is not None and isinstance(_ce, _IND):
                        raise HTTPException(
                            500, "Fluent export recorded but durability is uncertain; "
                                 "artifacts preserved for reconciliation") from _ce
                    if _DUR is not None and isinstance(_ce, _DUR):
                        raise HTTPException(
                            500, "Fluent export recorded; live-state sync failed "
                                 "after durable commit — artifacts preserved") from _ce
                    raise
            finally:
                _cache_stack.close()
            return {"ok": True, "job": jid, "artifact": reg_path.name, "cached": True}

        _cache_stack.close()

        # Convert PRIVATELY (system temp dir), then publish through the contained
        # atomic helper. The temp file never lives in a plan directory, so no
        # redirected parent can be written through during conversion. ONE
        # try/finally owns the stage dir: every exit path (timeout, launch
        # failure, nonzero, empty output, publish failure) removes it.
        # Snapshot the shared destination's prior bytes BEFORE overwriting it, so
        # a later failure (shared publish or durable registration) can restore
        # exactly what was there. The owned candidate is a fresh uuid path, so
        # removing it on failure restores the pre-export state completely.
        # Validation BEFORE any read; staging dir created INSIDE the cleanup
        # scope so a validation failure leaks nothing. ONE outer scope covers
        # allocation, snapshot, conversion, publication, and rollback — every
        # exit path removes the stage dir; filesystem/resolution failures are
        # translated to controlled HTTP errors.
        import tempfile as _tf
        try:
            stage_dir = Path(_tf.mkdtemp(prefix=f"airmesh-fluent-{jid}-"))
        except OSError as _e:
            raise HTTPException(500, f"Fluent export could not allocate staging: {_e}") from _e
        tmp = stage_dir / owned_out.name
        proc = None
        _owned_published = False
        _shared_published = False
        _durable_committed = False
        _owned_identity = None
        _shared_identity = None
        _shared_journal = _output.InstallJournal()
        try:
            try:
                _canon_shared_chk = _output.lexical_canonical(shared_out)
                if canon_shared is not None and _canon_shared_chk != canon_shared:
                    raise ValueError("shared destination drifted before snapshot")
                _chk = _output.assert_contained(shared_out, trusted)
                if any(part.lower() == ".jobs" for part in _chk.parts):
                    raise ValueError(f"refusing to publish into the job-owned namespace: {_chk}")
                if _chk.name != f"{msh.stem}_fluent.msh":
                    raise ValueError(f"shared destination leaf drifted: {_chk.name}")
                _prior_shared = _output.snapshot_shared(shared_out, trusted, canon_shared)
            except (OSError, RuntimeError) as _e:
                raise HTTPException(500, f"Fluent export could not snapshot destination: {_e}") from _e
            except ValueError as _e:
                raise HTTPException(400, str(_e)) from _e
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise
        _owned_journal = _output.InstallJournal()
        try:
            # PROVENANCE-BOUND CONVERSION INPUT: copy the authorized mesh
            # into private staging through a non-following descriptor whose
            # identity must equal the authorization identity (captured
            # before lock acquisition), with regular-type, exclusive-link
            # and pathname-binding checks. The converter consumes ONLY this
            # private snapshot — a source substituted after authorization
            # can never be converted or published.
            _mesh_snapshot = stage_dir / "source.msh"
            try:
                _sflags = os.O_RDONLY
                if hasattr(os, "O_NOFOLLOW"):
                    _sflags |= os.O_NOFOLLOW
                if hasattr(os, "O_NONBLOCK"):
                    _sflags |= os.O_NONBLOCK
                _mfd = os.open(msh, _sflags)
            except OSError:
                raise HTTPException(404, "no such artifact")
            try:
                import stat as _stat_m
                _mst = os.fstat(_mfd)
                if not _stat_m.S_ISREG(_mst.st_mode) or not _mst.st_ino \
                        or _mst.st_nlink != 1:
                    raise HTTPException(404, "no such artifact")
                if auth_msh_identity is not None \
                        and (_mst.st_dev, _mst.st_ino) != auth_msh_identity:
                    raise HTTPException(404, "no such artifact")
                if _output.is_symlink_entry(msh) \
                        or _output.lstat_identity(msh) != (_mst.st_dev, _mst.st_ino):
                    raise HTTPException(404, "no such artifact")
                _mdup = os.dup(_mfd)
                try:
                    _mfh = os.fdopen(_mdup, "rb")
                except Exception:
                    os.close(_mdup)
                    raise
                _mcopied = 0
                try:
                    with _mfh, open(_mesh_snapshot, "wb") as _sfh2:
                        while True:
                            _mb = _mfh.read(65536)
                            if not _mb:
                                break
                            _mcopied += len(_mb)
                            _sfh2.write(_mb)
                except OSError as _soe:
                    raise HTTPException(
                        500, f"Fluent export staging failed: {_soe}") from _soe
                # Stability: complete copy (byte count == descriptor size)
                # and post-read metadata/pathname still describe the same
                # file — an in-place same-size rewrite mid-copy is refused.
                _mst2 = os.fstat(_mfd)
                if _mcopied != _mst.st_size \
                        or (_mst2.st_dev, _mst2.st_ino) != (_mst.st_dev, _mst.st_ino) \
                        or _mst2.st_size != _mst.st_size or _mst2.st_nlink != 1 \
                        or getattr(_mst2, "st_mtime_ns", None) != getattr(_mst, "st_mtime_ns", None) \
                        or getattr(_mst2, "st_ctime_ns", None) != getattr(_mst, "st_ctime_ns", None) \
                        or _output.is_symlink_entry(msh) \
                        or _output.lstat_identity(msh) != (_mst.st_dev, _mst.st_ino):
                    raise HTTPException(404, "no such artifact")
            finally:
                os.close(_mfd)
            try:
                proc = subprocess.run([sys.executable, "-m", "airmesh.fluent_cli",
                                       "--msh", str(_mesh_snapshot), "--out", str(tmp)],
                                      cwd=str(ROOT), capture_output=True, text=True,
                                      timeout=300, **headless_kwargs())
            except subprocess.TimeoutExpired as exc:
                raise HTTPException(504, {"error": "Fluent export timed out", "timeout_s": 300}) from exc
            except OSError as exc:
                raise HTTPException(500, f"Fluent export failed to start: {exc}") from exc
            if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
                tail = (proc.stderr or "").strip().splitlines()[-1:] or ["conversion failed"]
                raise HTTPException(500, f"Fluent export failed: {tail[0]}")
            try:
                _installed, _owned_identity = _output.publish_no_replace(
                    tmp, owned_out, trusted, owned_dir, return_identity=True,
                    journal=_owned_journal)
                _owned_published = True
                _installed_shared, _shared_identity = _output.publish_shared(
                    owned_out, shared_out, trusted, return_identity=True,
                    expected_canonical=canon_shared, journal=_shared_journal,
                    expected_src_identity=_owned_identity)
                if canon_shared is not None and _output.lexical_canonical(_installed_shared) != canon_shared:
                    raise ValueError("shared publication landed on a different destination")
                _shared_published = True
            except (OSError, ValueError) as exc:
                raise HTTPException(500, f"Fluent export publish failed: {exc}") from exc
            _publish_fluent(job, owned_out)      # raises 500 if durability fails
            _durable_committed = True            # history durably references candidate
        except BaseException as _txe:
            from . import runner as _r
            _IND = getattr(_r, "IndeterminateCommitError", None)
            _DUR = getattr(_r, "DurableCommittedError", None)
            if _IND is not None and isinstance(_txe, _IND):
                # Indeterminate commit: history may already reference the
                # candidate. NEVER remove it, restore shared bytes, or retire
                # the prior copy. The stage dir still cleans up (finally).
                raise HTTPException(
                    500, "Fluent export recorded but durability is uncertain; "
                         "artifacts preserved for reconciliation") from _txe
            if (_DUR is not None and isinstance(_txe, _DUR)) or _durable_committed:
                # Post-commit failure: durable history references the candidate.
                # Rollback is FORBIDDEN (it would strand the committed row).
                # The exception TYPE carries the committed state — set at the
                # durable-commit point itself, never by a late flag.
                raise HTTPException(
                    500, "Fluent export recorded; live-state sync failed "
                         "after durable commit — artifacts preserved") from _txe
            # Precise rollback through contained helpers only: owned removal
            # revalidates both boundaries NOW; shared restore revalidates
            # containment + namespace NOW. Failures surface, never swallowed.
            _rollback_errors = []
            # Pins stay HELD through cleanup (delete-sharing handles permit
            # unlink while preventing inode recycling); journal.close() runs
            # in the finally below after rollback completes.
            if _owned_journal.active() or _owned_published:
                try:
                    _output.remove_owned(
                        _owned_journal.installed_path or owned_out, trusted, owned_dir,
                        expected_identity=_owned_journal.installed_identity
                        if _owned_journal.installed_identity is not None
                        else _owned_identity)
                except (OSError, ValueError, RuntimeError) as _e:
                    _rollback_errors.append(str(_e))
            if _shared_published or _shared_journal.active():
                # Journaled at the mutation instant: rollback runs even when
                # publish_shared raised during post-install verification.
                try:
                    _shared_journal.release_pin()
                    _output.restore_shared(
                        _shared_journal.installed_path or shared_out, trusted,
                        _prior_shared,
                        expected_identity=_shared_journal.installed_identity
                        if _shared_journal.installed_identity is not None
                        else _shared_identity,
                        expected_canonical=canon_shared)
                except (OSError, ValueError, RuntimeError) as _e:
                    _rollback_errors.append(str(_e))
            if _rollback_errors:
                raise HTTPException(500, "Fluent export failed and rollback was incomplete: "
                                         + "; ".join(_rollback_errors))
            raise
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
            _owned_journal.close()
            _shared_journal.close()
        # registration is durable now: retire the superseded owned copy (if any)
        # — ONLY a registration that passes the exact lexical registry validator
        # plus regular/identity/exclusive checks (revalidated immediately before
        # removal). An invalid nested registration is never deleted: capturing
        # its identity does not establish ownership.
        _retire_ok = False
        if reg_path is not None and reg_lexical is not None:
            _mesh_root_r = Path(job.plan_roots[0]) if getattr(job, "plan_roots", None) \
                else Path(job.outdir)
            if _output.registry_owned_ok(reg_lexical, _mesh_root_r, jid):
                try:
                    _rst_r = os.lstat(reg_lexical)
                    import stat as _stat_r
                    _retire_ok = (_stat_r.S_ISREG(_rst_r.st_mode) and _rst_r.st_ino
                                  and _rst_r.st_nlink == 1)
                except OSError:
                    _retire_ok = False
        if _retire_pinned and _retire_ok and reg_path is not None and reg_lexical == reg_path and reg_path != owned_out \
                and reg_path.is_relative_to(owned_dir) and reg_path not in _others \
                and not any(_output.same_file(reg_path, _o) for _o in _others) \
                and _prior_fluent_identity is not None:
            try:
                _output.remove_owned(reg_path, trusted, owned_dir,
                                     expected_identity=_prior_fluent_identity)
            except (OSError, ValueError):
                pass
        return {"ok": True, "job": jid, "artifact": owned_out.name, "cached": False}
    finally:
        try:
            _retire_journal.close()
        except Exception:
            pass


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
