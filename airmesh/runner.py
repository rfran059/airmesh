"""Job manager: turn a request payload into params.json + mesh.py, run it, collect results.

The UI deliberately executes the *generated* script rather than calling the mesher
in-process: what the user downloads is exactly what produced the mesh.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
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
    # logical name -> absolute published path. Populated at publish time only, so a
    # download URL can never point at a private staging file or a rejected artifact.
    artifacts: dict[str, str] = field(default_factory=dict)
    # Lexical publication boundaries persisted at publish time (plan dirs as
    # validated by output.resolve). Downloads authorize against these stored
    # roots, never a re-derivation from the current filesystem.
    plan_roots: list[str] = field(default_factory=list)
    # Stable per-job lock for Fluent registration transactions, created with
    # the job (never lazily — concurrent first registrations must not race).
    _fluent_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    # Job-level registration state shared between the endpoint and the
    # runner finalizer: True while durable history may reference a candidate
    # the LIVE view has not (yet) adopted — after an indeterminate or
    # post-commit endpoint failure. A stale finalizer _persist must never
    # overwrite such a committed row. Guarded by _fluent_lock.
    _registration_pending: bool = field(default=False, repr=False)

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

    def commit_public(self, result: dict, artifacts: dict, outdir,
                      plan_roots=None) -> None:
        """Atomically replace the public result/registry/outdir under the lock.

        Pollers take the same lock in snapshot(), so they can never observe a
        result without its registry (or vice versa) mid-publication. When
        plan_roots is given it is stored with the same commit, so download
        authorization always uses the boundary established at publish time.
        """
        with _LOCK:
            self.result = result
            self.artifacts = dict(artifacts)
            self.outdir = outdir
            if plan_roots is not None:
                self.plan_roots = [str(p) for p in plan_roots]

    def snapshot(self) -> dict:
        """Consistent read for the polling endpoint (writes happen on the job thread)."""
        with _LOCK:
            return {"id": self.id, "kind": self.kind, "status": self.status,
                    "progress": self.progress, "message": self.message,
                    "error": self.error, "result": dict(self.result),
                    "artifacts": dict(self.artifacts),
                    "base": self.base,
                    "log": list(self.log[-160:]),
                    "elapsed": round((self.finished or 0) - self.started, 1) if self.finished else 0.0}


def _lex_key(p) -> str:
    """Lexical identity of a stored path: absolute-normalized without
    resolving symlinks (normpath only), case-folded on Windows."""
    s = os.path.abspath(str(p))
    return s.casefold() if os.name == "nt" else s


class IndeterminateCommitError(OSError):
    """History replace succeeded but the directory durability barrier failed.

    The commit may or may not be durable; callers must reconcile (re-read
    history under the persistence lock) instead of rolling back artifacts
    that committed history may reference.
    """


class DurableCommittedError(RuntimeError):
    """Strict persistence succeeded; a later live-sync step failed.

    Raised AFTER the durable commit point. Callers must NEVER roll back
    artifacts — durable history references them. The exception type itself
    carries the committed state, so no late flag-setting can lose it.
    """


def _write_json_atomic(path: Path, payload) -> None:
    """Exclusive temp + descriptor identity verify + atomic replace.

    One writer for both history files: captures the temp identity from its
    open descriptor, verifies pathname identity before replace, and cleans
    up only a temp whose identity still matches. A substituted temp is
    never installed as evidence and never unlinked."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    created = False
    tmp_identity = None
    _fd = None
    _committed_replace = False
    _replace_attempted = False
    try:
        _fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        created = True
        _st = os.fstat(_fd)
        tmp_identity = (_st.st_dev, _st.st_ino) if _st.st_ino else None
        if tmp_identity is None:
            raise ValueError("temporary file has no usable identity")
        with os.fdopen(_fd, "w", encoding="utf-8") as fh:
            _fd = None
            fh.write(json.dumps(payload, indent=1))
            fh.flush()
            os.fsync(fh.fileno())
        _cur = None
        try:
            _s = os.lstat(tmp)
            _cur = (_s.st_dev, _s.st_ino) if _s.st_ino else None
        except OSError:
            _cur = None
        if _cur != tmp_identity or os.path.islink(tmp):
            raise ValueError("temporary file identity changed during write")
        # COMMIT-POINT ARMING at the replace INSTANT: from here, an
        # exceptional exit is reconciled, never assumed pre-commit — the
        # replace may have taken effect while raising (or the flag
        # assignment below may be interrupted). Only ESTABLISHED
        # non-installation (destination identity provably != temp, or
        # temp still present at its own path) classifies ordinary.
        _replace_attempted = True
        os.replace(tmp, path)
        created = False                      # tmp path consumed by the replace
        _committed_replace = True            # COMMIT POINT reached
        # Directory durability is part of the commit: ANY unsuccessful
        # post-replace outcome (OSError, RuntimeError from barriers,
        # interruption) is indeterminate — the replaced history may
        # reference artifacts; callers reconcile, never roll back.
        try:
            output.fsync_dir(path.parent, strict=True)
        except BaseException as _e:
            raise IndeterminateCommitError(
                f"history committed but directory sync failed: {_e!r}") from _e
    except IndeterminateCommitError:
        raise
    except BaseException as _post:
        if _committed_replace:
            raise IndeterminateCommitError(
                f"history committed but post-replace step failed: {_post!r}") from _post
        if _replace_attempted:
            # Reconcile: identity-bound proof of (non-)installation.
            try:
                _ds = os.lstat(path)
                _dident = (_ds.st_dev, _ds.st_ino) if _ds.st_ino else None
            except OSError:
                _dident = None
            _installed = (_dident is not None and _dident == tmp_identity)
            if not _installed:
                # Temp still at its own path (or destination provably
                # another file): replace did not take effect -> ordinary.
                try:
                    _ts = os.lstat(tmp)
                    _tident = (_ts.st_dev, _ts.st_ino) if _ts.st_ino else None
                except OSError:
                    _tident = None
                if _tident != tmp_identity:
                    raise IndeterminateCommitError(
                        f"history replace outcome unreconciled: {_post!r}") from _post
            else:
                raise IndeterminateCommitError(
                    f"history replace landed but raised: {_post!r}") from _post
        raise
    finally:
        if _fd is not None:
            try:
                os.close(_fd)
            except OSError:
                pass
        if created and tmp_identity is not None:
            try:
                _s = os.lstat(tmp)
                if (_s.st_dev, _s.st_ino) == tmp_identity and not os.path.islink(tmp):
                    tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _write_history_atomic(rows: list) -> None:
    _write_json_atomic(HISTORY, rows)


def _persist(job: "Job", strict: bool = False, state: dict | None = None) -> bool:
    """Mirror a finished job to disk; never let bookkeeping fail a run.

    Written to a sibling temp file and swapped in with ``os.replace`` so a crash
    mid-write (or a concurrent batch sibling) cannot leave a truncated jobs.json
    that would lose every artifact button after the next restart.

    With ``strict=True`` (on-demand registrations whose durability is part of
    the API contract) failure is reported to the caller instead of swallowed.
    ``state`` overrides the persisted result/artifacts (candidate-state
    persistence for transactional registration: the live job is untouched
    until the candidate is durable).
    """
    _want_row = {
        "id": job.id, "kind": job.kind,
        "status": (state or {}).get("status", job.status),
        "error": job.error,
        "result": dict(state["result"]) if state else dict(job.result),
        "outdir": str(job.outdir) if job.outdir else None, "base": job.base,
        "plan_roots": [str(p) for p in job.plan_roots],
        "artifacts": ({str(k): str(v) for k, v in state["artifacts"].items()}
                      if state else {str(k): str(v) for k, v in job.artifacts.items()}),
        "started": job.started,
        "finished": (state or {}).get("finished", job.finished),
    }
    try:
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        with _PERSIST_LOCK:
            rows = []
            if HISTORY.is_file():
                rows = json.loads(HISTORY.read_text(encoding="utf-8") or "[]")
                if not isinstance(rows, list):
                    rows = []
            rows = [row for row in rows
                    if isinstance(row, dict) and row.get("id") != job.id]
            rows.append(dict(_want_row))
            try:
                _write_history_atomic(rows[-_HISTORY_KEEP:])
            except IndeterminateCommitError:
                # Reconcile INSIDE the SAME lock hold: no second writer can
                # replace or prune history between the failed barrier and
                # this reread. Full-row equality + barrier retry, then out.
                # EVERY unsuccessful reconciliation outcome (read/parse/
                # barrier failures of any type) is indeterminate.
                try:
                    cur = json.loads(HISTORY.read_text(encoding="utf-8") or "[]")
                except BaseException as _re:
                    if strict:
                        raise IndeterminateCommitError(
                            "history replace landed but reconciliation "
                            "read failed") from _re
                    return False
                landed = isinstance(cur, list) and any(
                    isinstance(r, dict) and r == _want_row for r in cur)
                if landed:
                    try:
                        output.fsync_dir(HISTORY.parent, strict=True)
                    except BaseException as _be:
                        if strict:
                            raise IndeterminateCommitError(
                                "history candidate visible but directory "
                                "durability barrier still failing") from _be
                        return False
                    return True
                if strict:
                    raise
                return False
        return True
    except (OSError, ValueError, TypeError):
        if strict:
            raise
        return False


def _persist_migrated(jid: str, artifacts: dict, plan_roots: list, result: dict,
                      outdir=None) -> None:
    """Write a migrated legacy row back to history (owned registry + roots).

    Preserves every other row; atomic temp+replace like _persist. Idempotent:
    the row now carries `artifacts`, so the next restart restores it directly
    without re-copying from shared filenames.

    Indeterminate outcome handling: if the replace landed but the directory
    barrier failed, reconcile EXACTLY (full intended row under
    _PERSIST_LOCK) and retry the barrier under the same lock hold. Persistent
    failure raises IndeterminateCommitError and the CALLER preserves owned
    artifacts while deferring live registration — visibility alone is never
    treated as durable success.
    """
    with _PERSIST_LOCK:
        rows = []
        if HISTORY.is_file():
            rows = json.loads(HISTORY.read_text(encoding="utf-8") or "[]")
            if not isinstance(rows, list):
                rows = []
        matches = 0
        want_row = None
        for row in rows:
            if isinstance(row, dict) and row.get("id") == jid:
                matches += 1
                row["artifacts"] = dict(artifacts)
                row["plan_roots"] = [str(p) for p in plan_roots]
                row["result"] = dict(result)
                if outdir is not None:
                    row["outdir"] = str(outdir)
                want_row = dict(row)
        if matches != 1:
            raise ValueError(f"migration writeback matched {matches} history rows for {jid!r}")
        try:
            _write_history_atomic(rows)
        except IndeterminateCommitError as _ice:
            # EVERY unsuccessful post-replace reconciliation outcome —
            # reread failure, parse failure, missing exact row, retry-barrier
            # failure — is indeterminate. It must never escape as an
            # ordinary OSError: load_history would treat that as a failed
            # writeback and DELETE owned files history may reference.
            try:
                cur = json.loads(HISTORY.read_text(encoding="utf-8") or "[]")
                landed = isinstance(cur, list) and any(
                    isinstance(r, dict) and r == want_row for r in cur)
                if not landed:
                    raise IndeterminateCommitError(
                        "migration writeback landed but exact row not found") from _ice
                output.fsync_dir(HISTORY.parent, strict=True)   # retry under lock
            except IndeterminateCommitError:
                raise
            except BaseException as _re:
                raise IndeterminateCommitError(
                    f"migration writeback landed but reconciliation failed: {_re!r}") from _ice
            return


def _provenance_path() -> Path:
    return HISTORY.parent / "migration-provenance.json"


def _load_provenance(strict: bool = False) -> dict:
    """Load the migration provenance ledger.

    Absent file = empty ledger (first ever migration). Existing-but-empty,
    unreadable, malformed, or wrongly-shaped ledger: strict mode raises
    (fail closed, never replace evidence); non-strict returns {} for
    read-only callers. Stored per-job records must be key-> [identity,
    digest] pairs; null/malformed entries are corruption, not absence.
    """
    p = _provenance_path()
    if not p.exists():
        return {}
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        if strict:
            raise
        return {}
    if not text.strip():
        if strict:
            raise ValueError("migration provenance ledger is empty (corrupt)")
        return {}
    try:
        data = json.loads(text)
    except ValueError:
        if strict:
            raise
        return {}
    if not isinstance(data, dict):
        if strict:
            raise ValueError("migration provenance ledger is corrupt")
        return {}
    if strict and not data:
        raise ValueError("migration provenance ledger is empty (corrupt)")
    for _jid, _rec in data.items():
        _valid = isinstance(_rec, dict) and bool(_rec) and all(
            isinstance(_v, list) and len(_v) == 2
            and isinstance(_v[0], list) and len(_v[0]) == 2
            and all(type(_n) is int and _n >= 0 for _n in _v[0])
            and isinstance(_v[1], str) and len(_v[1]) == 64
            and all(c in "0123456789abcdef" for c in _v[1].lower())
            for _v in _rec.values())
        if not _valid:
            if strict:
                raise ValueError(f"migration provenance record for {_jid!r} is corrupt")
            return {}
    return data


def _record_provenance(jid: str, identities: dict) -> None:
    """Durably bind a legacy job id to the source digests first seen for
    it, BEFORE any owned publication. A retry after failure must present
    the same digests — bytes swapped or rewritten in place meanwhile are
    never certified. A corrupt/unreadable ledger fails closed (migration
    refused) rather than being silently replaced."""
    data = _load_provenance(strict=True)
    prev = data.get(jid)
    if prev is not None:
        for _k, _v in identities.items():
            if _k in prev and prev[_k] != _v:
                raise ValueError(f"migration provenance changed for {jid}")
        merged = {**prev, **identities}
    else:
        merged = dict(identities)
    if prev != merged:
        data[jid] = merged
        _write_json_atomic(_provenance_path(), data)
    else:
        # Retry with identical evidence (possibly after an indeterminate
        # ledger installation whose directory barrier never completed):
        # re-establish the strict directory barrier BEFORE owned
        # publication may proceed.
        output.fsync_dir(_provenance_path().parent, strict=True)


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
    # Preflight: a legacy row must not share its id with ANY other history
    # row. Migration publishes into .jobs/<jid>/ before writeback can fail;
    # with a duplicate modern row present, that publish could overwrite the
    # modern job's owned bytes. Uniqueness is established before any write.
    _id_counts: dict[str, int] = {}
    for _r in rows if isinstance(rows, list) else []:
        if isinstance(_r, dict) and isinstance(_r.get("id"), str):
            # filesystem-equivalent identity: Windows dirs are case-insensitive
            _k = _r["id"].casefold() if os.name == "nt" else _r["id"]
            _id_counts[_k] = _id_counts.get(_k, 0) + 1
    # Cross-row source ambiguity: two legacy rows referencing the SAME
    # shared source path cannot both own its current bytes (a later run may
    # have overwritten the earlier job's mesh). Such rows never migrate.
    # Sources are resolved with the SAME routine migration uses (relative
    # paths against each row's effective outdir) inside a per-row guard —
    # a malformed/NUL/looping path marks only its row invalid.
    def _effective_outdir(row_):
        """The one outdir derivation used by preflight AND migration.

        Authority must be independently established: an explicit outdir or
        validated persisted roots. NEVER derived from an artifact's parent
        (the artifact being authorized cannot supply its own trust root) —
        returns None when neither exists, and such rows are quarantined.
        """
        _od = row_.get("outdir")
        if isinstance(_od, str) and _od:
            return Path(_od)
        _roots = row_.get("plan_roots")
        if isinstance(_roots, list) and _roots and isinstance(_roots[0], str):
            return Path(_roots[0])
        return None

    def _legacy_source(row_, key_):
        try:
            _res = row_.get("result") or {}
            if not isinstance(_res, dict):
                return None
            _v = _res.get(key_)
            if not (isinstance(_v, str) and _v):
                return None
            _p = Path(_v)
            if not _p.is_absolute():
                _base_dir = _effective_outdir(row_)
                if _base_dir is None:
                    return None      # no independently established boundary
                _p = _base_dir / _p
            return str(_p.resolve())
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError):
            return None   # malformed: row skipped by its own validation later

    def _legacy_source_lexical(row_, key_):
        """Original (pre-resolution) source path for a legacy row+key, or
        None. Dual-registration validation needs the LEXICAL entries: a
        redirected registration resolving to the mesh's second hard link
        must be distinguishable from a genuine second directory entry."""
        try:
            _res = row_.get("result") or {}
            if not isinstance(_res, dict):
                return None
            _v = _res.get(key_)
            if not (isinstance(_v, str) and _v):
                return None
            _p = Path(_v)
            if not _p.is_absolute():
                _base_dir = _effective_outdir(row_)
                if _base_dir is None:
                    return None
                _p = _base_dir / _p
            return _p
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError):
            return None

    _source_owners: dict[str, set] = {}
    _preflight_identities: dict[str, object] = {}
    _preflight_lexical: dict[tuple, Path] = {}
    for _r in rows if isinstance(rows, list) else []:
        if not isinstance(_r, dict):
            continue
        _is_modern = "artifacts" in _r
        # Modern rows: index EVERY registered path (any logical key —
        # restoration and the API accept arbitrary keys, so ambiguity
        # detection must too). Legacy rows keep their source-key allowlist.
        if _is_modern:
            _arts_all = _r.get("artifacts") or {}
            _modern_keys = list(_arts_all.keys()) if isinstance(_arts_all, dict) else []
        else:
            _modern_keys = []
        for _key in (["msh", "fluent_msh", "manifest", "overview", "crop"]
                     if not _is_modern else _modern_keys):
            if _is_modern:
                _arts = _r.get("artifacts") or {}
                _v = _arts.get(_key) if isinstance(_arts, dict) else None
                if not (isinstance(_v, str) and _v):
                    continue
                _p = Path(_v)
                if not _p.is_absolute():
                    _od = _r.get("outdir")
                    _roots = _r.get("plan_roots")
                    if isinstance(_od, str) and _od:
                        _p = Path(_od) / _p
                    elif isinstance(_roots, list) and _roots and isinstance(_roots[0], str):
                        _p = Path(_roots[0]) / _p
                    else:
                        continue
                try:
                    _src_s = str(_p.resolve())
                except (OSError, ValueError, RuntimeError):
                    continue
            else:
                _src_s = _legacy_source(_r, _key)
                if not _src_s:
                    continue
            # Canonical path AND filesystem identity: hard-link aliases
            # under different names share one identity key. Modern rows are
            # indexed too: a legacy row sharing a modern job's source path
            # or file identity is ambiguous and never migrates.
            _source_owners.setdefault(_src_s, set()).add(str(_r.get("id")))
            try:
                _ident = output.file_identity(Path(_src_s))
            except Exception:
                _ident = None
            if _ident is not None:
                _source_owners.setdefault(f"ino:{_ident}", set()).add(str(_r.get("id")))
                if not _is_modern:
                    _preflight_identities[(_src_s, str(_r.get("id")), _key)] = _ident
                    _lex = _legacy_source_lexical(_r, _key)
                    if _lex is not None:
                        _preflight_lexical[(_src_s, str(_r.get("id")), _key)] = _lex
        # Modern SHARED publications: a modern job also publishes
        # operator-facing shared filenames (mesh/manifest/previews and the
        # Fluent copy) derived from its persisted plan roots. A legacy row
        # pointing at such a shared destination may hold the MODERN job's
        # bytes (the modern owned copy is a different inode, invisible to
        # the indexes above) — index those destinations (path + current
        # identity) against the modern job id so ownership ambiguity
        # quarantines the legacy row instead of certifying wrong bytes.
        if _is_modern:
            _mroots = _r.get("plan_roots")
            if isinstance(_mroots, list) and _mroots \
                    and all(isinstance(x, str) and x for x in _mroots):
                _arts_m = _r.get("artifacts") or {}
                if isinstance(_arts_m, dict):
                    _mesh_root_m = Path(_mroots[0])
                    _fluent_root_m = Path(_mroots[1]) if len(_mroots) > 1 else None
                    for _mk, _mv in _arts_m.items():
                        if not (isinstance(_mv, str) and _mv):
                            continue
                        _base_m = Path(_mv).name
                        if not _base_m:
                            continue
                        _shared_cands = []
                        if _mk == "fluent_msh":
                            # Owned fluent basenames carry a uuid suffix;
                            # the shared publication name is <stem>_fluent.msh
                            # (stem derived from the registered mesh name).
                            _msh_v = _arts_m.get("msh")
                            _stem_f = Path(_msh_v).stem if isinstance(_msh_v, str) and _msh_v else ""
                            _fluent_name = f"{_stem_f}_fluent.msh" if _stem_f else _base_m
                            if _fluent_root_m is not None:
                                _shared_cands.append(_fluent_root_m / _fluent_name)
                            else:
                                _shared_cands.append(_mesh_root_m / _fluent_name)
                        else:
                            # Mesh + manifest publish at the mesh root under
                            # their basenames; crop/overview previews publish
                            # under <mesh root>/previews/ (same layout rules
                            # as publication).
                            if _mk in ("crop", "overview"):
                                _shared_cands.append(_mesh_root_m / "previews" / _base_m)
                            else:
                                _shared_cands.append(_mesh_root_m / _base_m)
                        for _cand in _shared_cands:
                            try:
                                _cand_s = str(_cand.resolve())
                            except (OSError, ValueError, RuntimeError):
                                continue
                            _source_owners.setdefault(_cand_s, set()).add(str(_r.get("id")))
                            try:
                                _cident = output.file_identity(Path(_cand_s))
                            except Exception:
                                _cident = None
                            if _cident is not None:
                                _source_owners.setdefault(f"ino:{_cident}", set()).add(str(_r.get("id")))
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        # ONE guard around the whole row: type validation, migration,
        # timestamps, and filesystem probes. A malformed row is skipped and
        # restoration of every later row proceeds.
        # PER-ROW TRANSACTION STATE: migration rollback state is reset at
        # every row start and DISARMED the instant writeback succeeds (or
        # is indeterminate) — a later malformed row can never invoke a
        # previous row's rollback against durably committed artifacts.
        _tx_disarmed = True
        _tx_entered = False
        _failed_optional = []
        _published = []
        _journals = []
        _rollback_migration = None
        try:
            raw_artifacts = row.get("artifacts")
            if raw_artifacts is not None and not isinstance(raw_artifacts, dict):
                continue
            artifacts = {str(k): str(v) for k, v in (raw_artifacts or {}).items()
                         if isinstance(k, str) and isinstance(v, str)}
            raw_result = row.get("result")
            if raw_result is not None and not isinstance(raw_result, dict):
                continue
            result = dict(raw_result or {})
            jid = row["id"]
            if not isinstance(jid, str):
                continue
            jid = str(jid)
            outdir = Path(row["outdir"]) if row.get("outdir") else None
            started = float(row.get("started") or 0.0)
            finished = row.get("finished")
            if finished is not None:
                finished = float(finished)
            import math as _math
            if not (_math.isfinite(started) and (finished is None or _math.isfinite(finished))):
                continue
            if jid in JOBS:
                continue
            # Migration keyed on field ABSENCE, not emptiness: an explicit
            # modern `artifacts: {}` is authoritative and stays empty. Only
            # legacy rows (no registry field, successful terminal jobs)
            # migrate — and into JOB-OWNED storage: the shared operator
            # filenames a legacy row points at can be overwritten by a later
            # run, so copying them under .jobs/<jid>/ is what makes the
            # restored registry immutable. Ownership that cannot be
            # established (missing file) fails closed: no registration.
            # Persisted roots must be a JSON list of nonempty absolute path
            # strings — malformed collections (dicts, filters) are rejected,
            # never silently repaired into authority.
            _raw_roots = row.get("plan_roots")
            if "plan_roots" in row and _raw_roots is not None and not isinstance(_raw_roots, list):
                continue
            plan_roots = [str(p) for p in (_raw_roots or [])
                         if isinstance(p, str) and p and Path(p).is_absolute()]
            if _raw_roots and len(plan_roots) != len(_raw_roots):
                continue
            # Explicitly-present-but-empty/null roots are malformed authority,
            # not "absent": never widen them by derivation. Derivation is
            # only for rows with NO plan_roots field at all.
            if "plan_roots" in row and not plan_roots and (artifacts or "artifacts" not in row):
                continue
            # Job id is used as a single path component under .jobs/: anything
            # else (separators, dots, empty) is not a safe identifier.
            import re as _re
            if not _re.fullmatch(r"[A-Za-z0-9_-]+", jid or ""):
                continue
            # Missing outdir is derived from the stored mesh root BEFORE any
            # artifact validation, for every kind (mesh and batch alike) —
            # relative registered paths then resolve against the job root.
            if outdir is None and plan_roots:
                outdir = Path(plan_roots[0])
            # Modern artifact-bearing rows must carry validated roots; the
            # restored registry must also sit inside them (owned: inside
            # this job's own .jobs/<jid> when it uses that namespace).
            if artifacts and not plan_roots:
                continue
            if any(not Path(p).is_absolute() for p in plan_roots):
                continue
            _own_dir = (Path(plan_roots[0]) / ".jobs" / jid) if plan_roots else \
                ((outdir / ".jobs" / jid) if outdir is not None else None)
            # Restore invariant: persisted outdir must AGREE with the stored
            # mesh root (roots[0]) when both are present — compared lexically
            # (case-folded on Windows), never by resolving through redirects.
            if plan_roots and outdir is not None \
                    and _lex_key(plan_roots[0]) != _lex_key(outdir):
                continue
            _foreign = False
            for _raw_p in artifacts.values():
                _rp_lex = Path(_raw_p)
                if not _rp_lex.is_absolute() and outdir is not None:
                    _rp_lex = outdir / _rp_lex
                # LEAF BINDING at restore (same rule as the API): a
                # registered OWNED path whose lexical leaf is a redirect
                # entry, or whose resolution lands on a different file than
                # the intended lexical owned path, is foreign — a
                # same-directory redirect must not restore as this job's
                # artifact.
                if any(part.lower() == ".jobs" for part in _rp_lex.parts):
                    if output.is_symlink_entry(_rp_lex):
                        _foreign = True
                        break
                _rp = _rp_lex.resolve()
                # IMMUTABLE REGISTRY via the ONE shared validator: every
                # persisted deliverable registration must be EXACTLY the
                # intended lexical owned path. Shared-name registrations
                # and redirect leaves quarantine the row.
                if _own_dir is not None and plan_roots:
                    if not output.registry_owned_ok(_rp_lex, Path(plan_roots[0]), jid):
                        _foreign = True
                        break
                    # Exclusive ownership at restore: a hard-linked owned
                    # file can be mutated through the other pathname.
                    # Absence is handled by the containment checks below;
                    # a present hard-linked file is quarantined.
                    try:
                        _lst = os.lstat(_rp)
                        import stat as _statr
                        if not _statr.S_ISREG(_lst.st_mode) \
                                or _lst.st_nlink != 1 or not _lst.st_ino:
                            _foreign = True
                            break
                    except FileNotFoundError:
                        pass
                    except OSError:
                        _foreign = True
                        break
                if not any(_rp.is_relative_to(Path(r)) for r in plan_roots):
                    _foreign = True
                    break
                if _own_dir is not None and (any(
                        part.lower() == ".jobs" for part in Path(_raw_p).parts)
                        or any(part.lower() == ".jobs" for part in _rp.parts)) \
                        and not _rp.is_relative_to(_own_dir):
                    _foreign = True
                    break
            if _foreign:
                continue
            if "artifacts" not in row and str(row.get("status")) == "done" and not row.get("error"):
                _id_key = jid.casefold() if os.name == "nt" else jid
                if _id_counts.get(_id_key, 0) != 1:
                    continue          # ambiguous ownership: never migrate
                # Cross-row shared-source ambiguity: if any other legacy row
                # references the same source path (or the same underlying
                # file identity via hard links), provenance is ambiguous.
                _ambiguous = False
                for _key, _owners in _source_owners.items():
                    if jid in _owners and len(_owners) > 1:
                        _ambiguous = True
                        break
                if _ambiguous:
                    continue
                if outdir is None:
                    outdir = _effective_outdir(row)
                    if outdir is None:
                        continue          # authority-free row: quarantined
                elif not isinstance(outdir, Path):
                    outdir = Path(outdir)
                if not outdir.is_dir():
                    continue
                # Invariant re-enforced AFTER derivation, before any write.
                if plan_roots and _lex_key(plan_roots[0]) != _lex_key(outdir):
                    continue
                # Persisted roots win: a legacy row that already carries
                # validated plan_roots keeps that boundary; derived roots
                # are only for rows with none. Sources/destinations are
                # checked against the RETAINED boundary.
                if plan_roots:
                    roots = list(plan_roots)
                else:
                    roots = [str(outdir)]
                    if outdir.name == "mesh":
                        roots.append(str(outdir.parent / "fluent"))
                    elif outdir.parent.name == "mesh":
                        # labelled sweep dir: <root>/mesh/<label>/
                        roots.append(str(outdir.parent.parent / "fluent" / outdir.name))
                migrated: dict[str, str] = {}
                _expected_identities: dict[str, tuple] = {}
                ok = True
                # Owned dir anchored to the stored lexical mesh root.
                owned_dir = Path(roots[0]) / ".jobs" / jid
                _owned_dir_preexisting = owned_dir.is_dir()
                _created_owned_dir = False
                _owned_dir_identity = output.file_identity(owned_dir) if _owned_dir_preexisting else None
                _published: list[tuple[Path, object]] = []
                _tx_disarmed = False
                _tx_entered = True

                def _rollback_migration() -> None:
                    nonlocal _tx_disarmed
                    _tx_disarmed = True       # rollback runs at most once
                    _errs = []
                    # JOURNAL-DRIVEN: every active pre-registered journal is
                    # authoritative (claims recorded before provenance
                    # returned included). Verified-reuse journals are
                    # inactive-by-design and already-cleaned ones inert.
                    for _j in list(_journals):
                        if _j.active():
                            try:
                                output.remove_owned(
                                    _j.installed_path, [Path(p) for p in roots],
                                    owned_dir,
                                    expected_identity=_j.installed_identity)
                                _j.cleaned = True
                            except (OSError, ValueError, RuntimeError) as _e:
                                _errs.append(f"{_j.installed_path}: {_e}")
                    _seen_ids = set()
                    for _pp, _ident in _published:
                        # Skip installations already removed via their journal
                        # (exactly-once: a second remove_owned on an absent
                        # pathname would falsely report incomplete rollback).
                        if any(_j.cleaned and _j.installed_path == _pp
                               for _j in _journals):
                            continue
                        try:
                            output.remove_owned(_pp, [Path(p) for p in roots],
                                                owned_dir, expected_identity=_ident)
                        except (OSError, ValueError, RuntimeError) as _e:
                            _errs.append(f"{_pp}: {_e}")
                    try:
                        if _created_owned_dir and _owned_dir_identity is not None \
                                and owned_dir.is_dir() \
                                and output.file_identity(owned_dir) == _owned_dir_identity \
                                and not any(owned_dir.iterdir()):
                            owned_dir.rmdir()
                        elif _created_owned_dir:
                            _errs.append(f"{owned_dir}: identity unverifiable at rollback")
                    except OSError as _e:
                        _errs.append(f"{owned_dir}: {_e}")
                    if _errs:
                        print(f"airmesh: migration rollback incomplete for {jid}: "
                              + "; ".join(_errs), file=sys.stderr)

                # Phase 1 (private staging, NO owned writes): validate every
                # source and SNAPSHOT it into the private stage dir — phase 2
                # publishes from the snapshots, so a source changed between
                # preflight and publication cannot alter what is registered,
                # and a collision with pre-existing owned bytes aborts
                # before anything is overwritten. Phase 2 publishes only
                # when every required artifact validated.
                import tempfile as _tf2
                stage_dir = Path(_tf2.mkdtemp(prefix=f"airmesh-mig-{jid}-"))
                staged_copies: dict[str, tuple[Path, str, Path]] = {}
                _journals: list = []
                try:
                    for key in ("msh", "fluent_msh", "manifest", "overview", "crop"):
                        v = result.get(key)
                        if not (isinstance(v, str) and v):
                            continue
                        src = Path(v)
                        if not src.is_absolute():
                            src = outdir / src
                        src_lexical = src
                        try:
                            src = output.assert_contained(src, [Path(p) for p in roots])
                        except ValueError:
                            ok = False
                            break
                        # Reserved classification on the LEXICAL source too:
                        # a .jobs path redirecting to a shared file must not
                        # launder its ownership past the snapshot.
                        if any(part.lower() == ".jobs" for part in src_lexical.parts) \
                                and not src.is_relative_to(owned_dir):
                            ok = False
                            break
                        if any(part.lower() == ".jobs" for part in src.parts) \
                                and not src.is_relative_to(owned_dir):
                            ok = False
                            break
                        # LEAF BINDING on the source: a redirect at the
                        # lexical source leaf is rejected before resolution
                        # (preflight followed the same redirect, so identity
                        # alone cannot establish ownership of the target).
                        if output.is_symlink_entry(src_lexical):
                            if key in ("crop", "overview", "fluent_msh"):
                                result.pop(key, None)
                                continue
                            ok = False
                            break
                        if not src.is_file():
                            if key in ("crop", "overview", "fluent_msh"):
                                result.pop(key, None)
                                continue
                            ok = False
                            break
                        # Descriptor-bound snapshot: open once (non-following,
                        # nonblocking where supported), capture
                        # identity+freshness+digest from THAT descriptor,
                        # copy from the same descriptor — a source swapped
                        # after preflight cannot change what gets registered,
                        # and an identity that cannot be established fails
                        # closed for required artifacts (previews omitted).
                        _sflags = os.O_RDONLY
                        if hasattr(os, "O_NOFOLLOW"):
                            _sflags |= os.O_NOFOLLOW
                        if hasattr(os, "O_NONBLOCK"):
                            _sflags |= os.O_NONBLOCK
                        try:
                            _sfd = os.open(src, _sflags)
                        except OSError:
                            if key in ("crop", "overview", "fluent_msh"):
                                result.pop(key, None)
                                continue
                            ok = False
                            break
                        try:
                            _sst = os.fstat(_sfd)
                            import stat as _stat2
                            if not _stat2.S_ISREG(_sst.st_mode):
                                raise OSError("source is not a regular file")
                            _src_identity = (_sst.st_dev, _sst.st_ino)
                            _src_mtime = _sst.st_mtime
                            # EXCLUSIVE SOURCE OWNERSHIP: a hard link outside
                            # the registered artifact set makes provenance
                            # non-exclusive (bytes mutable through the alias,
                            # uncertifiable) — refused. The single bounded
                            # exception is the SAME inode registered by THIS
                            # row under BOTH mesh and fluent_msh (historical
                            # dual registration), where alias identity is
                            # demonstrably the row's own validated bytes.
                            if _sst.st_nlink != 1:
                                _alias_ok = False
                                if jid in _source_owners.get(f"ino:{_src_identity}", set()):
                                    # Count DISTINCT canonical directory
                                    # entries (not logical keys): msh and
                                    # fluent_msh naming the SAME pathname is
                                    # one entry — an additional external
                                    # link then exceeds the count and is
                                    # refused. Both entries must be distinct,
                                    # non-redirected, in-plan entries.
                                    _entries = set()
                                    _entries_ok = True
                                    for (_s2, _j2, _k2), _id2 in _preflight_identities.items():
                                        if _j2 != jid or _id2 != _src_identity:
                                            continue
                                        if _k2 not in ("msh", "fluent_msh"):
                                            _entries_ok = False
                                            break
                                        _lex2 = _preflight_lexical.get((_s2, _j2, _k2))
                                        if _lex2 is None:
                                            _entries_ok = False
                                            break
                                        _entries.add(_lex2)
                                    if _entries_ok and _sst.st_nlink == len(_entries):
                                        _alias_ok = True
                                        _root2 = _effective_outdir(row)
                                        # CANONICAL directory entries: lexical
                                        # spellings (sub/../a.msh) and
                                        # redirected parents collapse to the
                                        # same physical entry — distinct
                                        # spellings must not inflate the count.
                                        _canon_entries = set()
                                        for _e2 in _entries:
                                            try:
                                                _canon_entries.add(str(_e2.resolve(strict=True)))
                                            except Exception:
                                                _alias_ok = False
                                                break
                                        if _alias_ok and len(_canon_entries) != len(_entries) \
                                                or len(_canon_entries) != _sst.st_nlink:
                                            _alias_ok = False
                                        if _alias_ok and _root2 is not None:
                                            _root_res = str(_root2.resolve())
                                            for _ce2 in _canon_entries:
                                                if not (Path(_ce2) == _root_res
                                                        or str(Path(_ce2)).startswith(
                                                            _root_res + os.sep)):
                                                    _alias_ok = False
                                                    break
                                        for _e2 in _entries:
                                            # ORIGINAL lexical entries: distinct,
                                            # non-redirected, in-plan. A fluent
                                            # registration that is a redirect to
                                            # the mesh's second link fails here
                                            # (its lexical leaf is a redirect),
                                            # never laundering exclusivity.
                                            if output.is_symlink_entry(_e2):
                                                _alias_ok = False
                                                break
                                            try:
                                                if _root2 is not None \
                                                        and output.lstat_identity(_e2) != _src_identity:
                                                    _alias_ok = False
                                                    break
                                            except Exception:
                                                _alias_ok = False
                                                break
                                if not _alias_ok:
                                    raise OSError("source is externally aliased")
                            # Required artifacts must be NONEMPTY regular
                            # files: a zero-byte mesh/manifest source can
                            # never migrate into a successful modern
                            # registration. Optional keys follow their
                            # omit-on-any-failure policy.
                            if _sst.st_size <= 0:
                                if key in ("crop", "overview", "fluent_msh"):
                                    result.pop(key, None)
                                    continue
                                raise OSError("required source is empty")
                            if not _src_identity[1]:
                                raise OSError("source identity unavailable")
                            # Bound to preflight: descriptor identity must be
                            # the identity observed for THIS row+key's canonical
                            # source during cross-row preflight. A missing
                            # preflight identity for a required source fails
                            # closed (previews/fluent simply omitted).
                            _exp = _preflight_identities.get((str(src), jid, key))
                            if _exp is None:
                                if key in ("crop", "overview", "fluent_msh"):
                                    result.pop(key, None)
                                    continue
                                raise OSError("source has no preflight identity")
                            if _exp != _src_identity:
                                raise OSError("source identity changed since preflight")
                            snap = stage_dir / f"{key}_{src.name}"
                            _hasher = __import__("hashlib").sha256()
                            _sdup = os.dup(_sfd)
                            try:
                                _sfh = os.fdopen(_sdup, "rb")
                            except Exception:
                                os.close(_sdup)
                                raise
                            with _sfh, open(snap, "wb") as _dfh:
                                _copied = 0
                                while True:
                                    _chunk = _sfh.read(65536)
                                    if not _chunk:
                                        break
                                    _copied += len(_chunk)
                                    _hasher.update(_chunk)
                                    _dfh.write(_chunk)
                            # Complete-copy verification: bytes copied must
                            # equal the descriptor size captured BEFORE the
                            # copy, the descriptor must still describe the
                            # same file (identity + size) after it, AND the
                            # high-resolution mtime/ctime must be unchanged —
                            # an in-place same-size rewrite mid-copy changes
                            # mtime_ns/ctime_ns even when size/identity hold.
                            # Finally, independently re-hash the source
                            # through the same descriptor: the snapshot
                            # digest must equal a fresh full read.
                            if _copied != _sst.st_size:
                                raise OSError("snapshot byte count mismatch")
                            _sst2 = os.fstat(_sfd)
                            if (_sst2.st_dev, _sst2.st_ino) != _src_identity \
                                    or _sst2.st_size != _sst.st_size \
                                    or _sst2.st_nlink != _sst.st_nlink \
                                    or getattr(_sst2, "st_mtime_ns", None) != getattr(_sst, "st_mtime_ns", None) \
                                    or getattr(_sst2, "st_ctime_ns", None) != getattr(_sst, "st_ctime_ns", None):
                                raise OSError("source changed during snapshot")
                            _rehash = __import__("hashlib").sha256()
                            _rdup2 = os.dup(_sfd)
                            try:
                                _rfh2 = os.fdopen(_rdup2, "rb")
                            except Exception:
                                os.close(_rdup2)
                                raise
                            with _rfh2:
                                _rfh2.seek(0)
                                while True:
                                    _rc = _rfh2.read(65536)
                                    if not _rc:
                                        break
                                    _rehash.update(_rc)
                            if _rehash.hexdigest() != _hasher.hexdigest():
                                raise OSError("source content changed during snapshot")
                            # FINAL REVALIDATION after the rehash (descriptor
                            # still open): a hard link added or the pathname
                            # replaced during the SECOND read must escape
                            # nothing — regular/identity/size/link-count/
                            # timestamps/pathname binding rechecked against
                            # the accepted snapshot metadata.
                            _sst3 = os.fstat(_sfd)
                            if not _stat2.S_ISREG(_sst3.st_mode) \
                                    or (_sst3.st_dev, _sst3.st_ino) != _src_identity \
                                    or _sst3.st_size != _sst.st_size \
                                    or _sst3.st_nlink != _sst.st_nlink \
                                    or getattr(_sst3, "st_mtime_ns", None) != getattr(_sst, "st_mtime_ns", None) \
                                    or getattr(_sst3, "st_ctime_ns", None) != getattr(_sst, "st_ctime_ns", None) \
                                    or output.is_symlink_entry(src) \
                                    or output.lstat_identity(src) != _src_identity:
                                raise OSError("source changed during rehash verification")
                            _src_digest = _hasher.hexdigest()
                        except OSError:
                            if key in ("crop", "overview", "fluent_msh"):
                                result.pop(key, None)
                                continue
                            ok = False
                            break
                        finally:
                            os.close(_sfd)
                        staged_copies[key] = (snap, src.name, src, _src_identity,
                                              _src_mtime, _src_digest, _copied)
                        # Provenance bound AT SNAPSHOT TIME, per artifact:
                        # a later artifact's failure cannot erase evidence
                        # that these bytes were the first-seen source.
                        try:
                            _record_provenance(jid, {key: [list(_src_identity),
                                                           _src_digest]})
                        except (OSError, ValueError):
                            ok = False
                            break
                    # Hard-link alias rejection on SNAPSHOT identities (from
                    # the descriptors actually copied): a fluent source that
                    # IS the mesh file is not a conversion — omit it.
                    _idents = {}
                    for _k, (_snap, _base, _srcpath, _srcident, _smtime, _sdigest, _ssize) in list(staged_copies.items()):
                        if _srcident in _idents:
                            if _k == "fluent_msh":
                                result.pop("fluent_msh", None)
                                del staged_copies[_k]
                                continue
                            ok = False
                            break
                        _idents[_srcident] = _k
                    # Stale-Fluent omission on DESCRIPTOR metadata: a legacy
                    # fluent copy older than its mesh snapshot is stale
                    # provenance (the old converter returned pre-existing
                    # files on failure) — omit it, never promote to cache.
                    # Freshness requires BOTH timestamps finite and usable:
                    # a NaN/unordered comparison must never read as fresh.
                    if "fluent_msh" in staged_copies and "msh" in staged_copies:
                        import math as _math
                        _fm = staged_copies["fluent_msh"][4]
                        _mm = staged_copies["msh"][4]
                        if not (_math.isfinite(_fm) and _math.isfinite(_mm)) \
                                or _fm < _mm:
                            result.pop("fluent_msh", None)
                            del staged_copies["fluent_msh"]
                    _required = "manifest" if str(row.get("kind")) == "batch" else "msh"
                    if _required not in staged_copies:
                        ok = False
                    # Retry provenance was bound per-artifact at snapshot time
                    # (above); verify the FULL set: every staged artifact must
                    # have a ledger record matching identity+digest exactly.
                    # Missing evidence is refusal, not a pass.
                    if ok:
                        try:
                            _ledger = _load_provenance(strict=True)
                            _prev = _ledger.get(jid)
                            if _prev is None:
                                ok = False
                            else:
                                for _k, _v in staged_copies.items():
                                    if _prev.get(_k) != [list(_v[3]), _v[5]]:
                                        ok = False
                                        break
                        except (OSError, ValueError):
                            ok = False
                    # Cross-row check on SNAPSHOT identities: if this source's
                    # descriptor identity belongs to another legacy row (or
                    # this row's preflight identity changed), refuse — the
                    # bytes being snapshotted are not uniquely this job's.
                    if ok:
                        for _k, _v in staged_copies.items():
                            _owners = _source_owners.get(f"ino:{_v[3]}", set())
                            if _owners and _owners != {jid}:
                                ok = False
                                break
                    # Destination-set preflight on CANONICAL identities:
                    # resolved+casefolded destination for every logical
                    # artifact must be unique, must satisfy both boundaries,
                    # and must not clobber pre-existing owned bytes.
                    if ok:
                        _seen: dict[str, str] = {}
                        for _k, (_snap, _base, _srcpath, _srcident, _smtime, _sdigest, _ssize) in staged_copies.items():
                            _dest_lex = owned_dir / _base
                            try:
                                _dest = output.assert_owned(
                                    _dest_lex, [Path(p) for p in roots], owned_dir)
                            except ValueError:
                                ok = False
                                break
                            _ident = str(_dest).casefold() if os.name == "nt" else str(_dest)
                            if _ident in _seen and _seen[_ident] != _k:
                                ok = False
                                break
                            _seen[_ident] = _k
                            # Exclusive-ownership preflight from ONE descriptor
                            # on the existing destination: identity, link
                            # count, and bytes all read from the same open
                            # file, compared against the ORIGINAL source
                            # identity — a destination that IS the source (or
                            # an alias of it) is not an independent copy.
                            if _dest.exists():
                                # Reject non-regular destination entries via
                                # non-following metadata BEFORE opening: a
                                # FIFO open would block restoration forever.
                                import stat as _stat
                                try:
                                    _dlst = os.lstat(_dest)
                                except OSError:
                                    ok = False
                                    break
                                if not _stat.S_ISREG(_dlst.st_mode) \
                                        or _stat.S_ISLNK(_dlst.st_mode):
                                    ok = False
                                    break
                                _flags = os.O_RDONLY
                                if hasattr(os, "O_NOFOLLOW"):
                                    _flags |= os.O_NOFOLLOW
                                if hasattr(os, "O_NONBLOCK"):
                                    _flags |= os.O_NONBLOCK
                                try:
                                    _dfd = os.open(_dest, _flags)
                                except OSError:
                                    ok = False
                                    break
                                try:
                                    _dst = os.fstat(_dfd)
                                    if not _stat.S_ISREG(_dst.st_mode):
                                        ok = False
                                        break
                                    _dest_id = (_dst.st_dev, _dst.st_ino) if _dst.st_ino else None
                                    if _dest_id is None or _dst.st_nlink != 1 \
                                            or _dest_id == _srcident:
                                        ok = False
                                        break
                                    _dup = os.dup(_dfd)
                                    try:
                                        _dfh = os.fdopen(_dup, "rb")
                                    except Exception:
                                        os.close(_dup)
                                        raise
                                    with _dfh:
                                        _dbytes = _dfh.read()
                                finally:
                                    os.close(_dfd)
                                if _dbytes != _snap.read_bytes():
                                    ok = False
                                    break
                    if ok:
                        if not _owned_dir_preexisting:
                            try:
                                owned_dir.mkdir(parents=True)
                                _created_owned_dir = True
                                _owned_dir_identity = output.file_identity(owned_dir)
                            except FileExistsError:
                                _created_owned_dir = False
                                _owned_dir_identity = output.file_identity(owned_dir)
                        _failed_optional: list[str] = []
                        for key, (snap, _base, _srcpath, _srcident, _smtime, _sdigest, _ssize) in list(staged_copies.items()):
                            _journal = output.InstallJournal()
                            _journals.append(_journal)
                            try:
                                owned, _created, _ident = output.publish_owned(
                                    snap, owned_dir / _base,
                                    [Path(p) for p in roots], owned_dir,
                                    return_provenance=True, journal=_journal)
                            except BaseException:
                                # Link may have succeeded before later
                                # verification failed: the journal (registered
                                # BEFORE the mutation) is authoritative — roll
                                # exactly that claim back now. A failed cleanup
                                # aborts the whole migration (never commit a
                                # row with orphaned installs). Cleaned journals
                                # (pin-failure self-cleanup) are inert.
                                if _journal.active():
                                    try:
                                        output.remove_owned(
                                            _journal.installed_path,
                                            [Path(p) for p in roots], owned_dir,
                                            expected_identity=_journal.installed_identity)
                                        _journal.cleaned = True
                                    except (OSError, ValueError, RuntimeError):
                                        ok = False
                                if _journal.cleaned or not _journal.active():
                                    # Claim cleaned (or never claimed): the
                                    # artifact simply isn't migrated.
                                    pass
                                else:
                                    ok = False
                                if key in ("crop", "overview"):
                                    result.pop(key, None)
                                    _failed_optional.append(key)
                                    continue
                                ok = False
                                break
                            migrated[key] = str(owned)
                            _expected_identities[key] = (_ident, _created)
                            if _created:
                                _published.append((Path(owned), _ident))
                finally:
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    # Failed optional previews leave the accepted set AFTER
                    # iteration completes (no mid-iteration dict mutation).
                    for _fk in _failed_optional:
                        staged_copies.pop(_fk, None)
                    # Journals stay OPEN through writeback/rollback below:
                    # pins prevent inode recycling until the migration is
                    # durable or fully rolled back. Closed in the outermost
                    # finally after registration decision.
                if not ok:
                    _rollback_migration()
                    continue
                def _verify_installed() -> bool:
                    # INSTALLED-BYTES VERIFICATION before writeback: for every
                    # ACCEPTED artifact (exactly the migrated set), open the
                    # intended owned file WITHOUT following redirects, verify
                    # identity (retained from publication/reuse) + regular type
                    # + exclusive ownership via fstat, hash THROUGH that
                    # descriptor, then confirm the pathname still names that
                    # exact descriptor. The ledger alone is never sufficient.
                    _verified = True
                    for _k in list(migrated.keys()):
                        _snap2, _base2, _srcpath2, _srcident2, _smtime2, _sdigest2, _ssize2 = \
                            staged_copies[_k]
                        _exp_ident, _exp_created = _expected_identities[_k]
                        _owned_p = Path(migrated[_k])
                        try:
                            if output.is_symlink_entry(_owned_p):
                                return False
                            output.assert_owned(_owned_p, [Path(p) for p in roots], owned_dir)
                            _vflags = os.O_RDONLY
                            if hasattr(os, "O_NOFOLLOW"):
                                _vflags |= os.O_NOFOLLOW
                            if hasattr(os, "O_NONBLOCK"):
                                _vflags |= os.O_NONBLOCK
                            _vfd = os.open(_owned_p, _vflags)
                            try:
                                import stat as _statv
                                _vst = os.fstat(_vfd)
                                if not _statv.S_ISREG(_vst.st_mode) \
                                        or (_vst.st_dev, _vst.st_ino) != _exp_ident \
                                        or _vst.st_nlink != 1 or not _vst.st_ino \
                                        or _vst.st_size != _ssize2:
                                    return False
                                _vdup = os.dup(_vfd)
                                try:
                                    _vfh = os.fdopen(_vdup, "rb")
                                except Exception:
                                    os.close(_vdup)
                                    raise
                                _h2 = __import__("hashlib").sha256()
                                _vread = 0
                                with _vfh:
                                    while True:
                                        _c2 = _vfh.read(65536)
                                        if not _c2:
                                            break
                                        _vread += len(_c2)
                                        _h2.update(_c2)
                                if _h2.hexdigest() != _sdigest2 or _vread != _ssize2:
                                    return False
                                # POST-READ REVALIDATION: a same-inode in-place
                                # modification after the read portion, or a hard
                                # link added during verification, must refuse —
                                # descriptor metadata must be unchanged and the
                                # pathname must still name THIS descriptor.
                                _vst2 = os.fstat(_vfd)
                                if (_vst2.st_dev, _vst2.st_ino) != (_vst.st_dev, _vst.st_ino) \
                                        or _vst2.st_size != _vst.st_size or _vst2.st_nlink != 1 \
                                        or getattr(_vst2, "st_mtime_ns", None) != getattr(_vst, "st_mtime_ns", None) \
                                        or getattr(_vst2, "st_ctime_ns", None) != getattr(_vst, "st_ctime_ns", None):
                                    return False
                                if output.lstat_identity(_owned_p) != (_vst.st_dev, _vst.st_ino) \
                                        or output.is_symlink_entry(_owned_p):
                                    return False
                            finally:
                                os.close(_vfd)
                        except (OSError, ValueError, RuntimeError):
                            return False
                    return _verified
                if not _verify_installed():
                    _rollback_migration()
                    continue
                artifacts = migrated
                plan_roots = roots
                # Durable, idempotent migration: record the owned registry +
                # roots + derived outdir back into history (preserving other
                # rows) and point result at the owned copies, so a second
                # restart restores the owned rows directly instead of
                # re-copying whatever the shared filenames hold by then.
                # Writeback is a PREREQUISITE for registration: if it fails,
                # this row is not restored at all this boot (a later restart
                # retries from the untouched legacy row).
                result.update(migrated)
                # Durability barrier BEFORE writeback: owned directory
                # entries (the .jobs dir and per-job dir) must be synced or
                # history could commit pointing at non-durable artifacts.
                # On POSIX a barrier failure aborts the migration (rollback)
                # rather than committing unrecoverable history.
                try:
                    output.fsync_dir(Path(roots[0]).parent, strict=True)
                    output.fsync_dir(Path(roots[0]), strict=True)
                    output.fsync_dir(Path(roots[0]) / ".jobs", strict=True)
                    output.fsync_dir(owned_dir, strict=True)
                except BaseException:
                    _rollback_migration()
                    continue
                # FINAL verification AFTER the last durability barrier,
                # immediately before writeback: a mutation during the
                # barriers (in-place rewrite or substitution, incl.
                # verified-reuse files with no pin) must refuse migration
                # and preserve pre-existing files via rollback.
                if not _verify_installed():
                    _rollback_migration()
                    continue
                try:
                    _persist_migrated(jid, artifacts, plan_roots, result, outdir)
                    _tx_disarmed = True    # durable: rollback permanently disarmed
                except IndeterminateCommitError as _ice:
                    # Replace landed, durability uncertain even after exact
                    # reconciliation + barrier retry. Preserve ALL owned
                    # artifacts (committed history may reference them) and
                    # DEFER live registration — do not silently accept
                    # visibility as durability.
                    _tx_disarmed = True    # possibly committed: never roll back
                    import sys as _sys
                    print(f"migration {jid}: history writeback indeterminate "
                          f"({_ice}); owned artifacts preserved, registration "
                          f"deferred to next restart", file=_sys.stderr)
                    continue
                except Exception:
                    # Writeback failed: remove exactly the owned copies this
                    # migration just published (never pre-existing files),
                    # then skip registration.
                    _rollback_migration()
                    continue
            if outdir is None and artifacts.get("msh"):
                # Derive from the stored mesh root, never from an artifact
                # parent (owned copies live under .jobs/<jid>, whose parent
                # would become a bogus outdir).
                outdir = Path(plan_roots[0]) if plan_roots else Path(artifacts["msh"]).parent
            if plan_roots and outdir is not None \
                    and Path(plan_roots[0]).resolve() != Path(outdir).resolve():
                continue
            if outdir is None or not outdir.is_dir():
                continue
        except (TypeError, ValueError, AttributeError, OverflowError, OSError, KeyError, RuntimeError):
            # Unexpected row failure. Roll back ONLY if THIS row's migration
            # transaction is still armed (per-row state, disarmed on durable
            # or indeterminate writeback) — never a previous row's files.
            try:
                if not _tx_disarmed and _rollback_migration is not None:
                    _rollback_migration()
            except Exception:
                pass
            continue
        finally:
            # Unconditional transaction finalizer: if THIS row entered
            # migration and its transaction is still armed (no durable or
            # indeterminate writeback), roll back created installations
            # before closing pins — on every exceptional exit.
            try:
                if _tx_entered and not _tx_disarmed and _rollback_migration is not None:
                    _rollback_migration()
            except Exception:
                pass
            for _j in (_journals if "_journals" in dir() else []):
                try:
                    _j.close()
                except Exception:
                    pass
        job = Job(id=jid, kind=str(row.get("kind", "mesh")),
                  status=str(row.get("status", "done")),
                  error=row.get("error"), outdir=outdir, base=str(row.get("base", "airfoil")),
                  artifacts=artifacts, plan_roots=plan_roots)
        job.result = result
        job.started = started
        job.finished = finished
        JOBS[jid] = job
        restored += 1
    return restored


def new_job(kind: str) -> Job:
    job = Job(id=uuid.uuid4().hex[:12], kind=kind)
    with _LOCK:
        JOBS[job.id] = job
    return job


def _staging_root() -> Path:
    """Where per-attempt staging folders live: ``<project>/runs/staging``.

    ``AIRMESH_STAGING`` overrides it (tests point it at a tmp dir); a read-only or
    missing runs dir falls back to the system temp dir, honouring ``TMPDIR``.
    """
    override = os.environ.get("AIRMESH_STAGING")
    return Path(override).expanduser() if override else HISTORY.parent / "staging"


def _make_stage(job: Job) -> Path:
    """A unique, server-owned folder for one attempt's script, params and .msh.

    The generated script writes its ``.msh`` next to itself, so the working dir *is*
    the artifact origin — never the caller-selected output dir. Two jobs sharing a
    base name therefore cannot clobber each other's script or mesh mid-run.
    """
    prefix = f"airmesh-{job.id}-"
    try:
        root = _staging_root()
        root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=prefix, dir=str(root)))
    except OSError:
        return Path(tempfile.mkdtemp(prefix=prefix))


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


def _to_fluent(msh: Path, out: Path, job: "Job" | None = None,
               expected_identity=None) -> Path | None:
    """Convert a finished .msh into Fluent's 2D format, in its own process.

    ``gmsh.initialize()`` installs a SIGINT handler and is only legal on the main
    thread, so the converter runs as a subprocess exactly like the UI's on-demand
    button. The mesh is read back from the file, so nothing is re-meshed.

    The export is written to a sibling temp name and only swapped into ``out`` when
    the child really produced a non-empty file. A failed conversion therefore
    returns ``None`` and leaves any older ``out`` untouched — the caller must not
    hand that stale file back as this run's artifact.

    When ``expected_identity`` is given (the accepted owned-installation
    identity), the converter consumes a PRIVATE snapshot copied through a
    descriptor verified against that identity (regular/exclusive/identity/
    byte-count/stability/pathname) — a staged pathname changed after mesh
    publication can never produce an inconsistent Fluent registration.
    """
    tmp = out.with_name(f".{out.stem}.{uuid.uuid4().hex[:8]}.tmp{out.suffix}")
    _conv_in = msh
    _snap_dir = None
    if expected_identity is not None:
        # PRIVATE SNAPSHOT through a verified descriptor (mirrors the
        # endpoint path): identity must match the accepted installation.
        try:
            import tempfile as _tfx
            import stat as _statx
            _snap_dir = Path(_tfx.mkdtemp(prefix="airmesh-tofluent-"))
            _conv_in = _snap_dir / "source.msh"
            _xflags = os.O_RDONLY
            if hasattr(os, "O_NOFOLLOW"):
                _xflags |= os.O_NOFOLLOW
            if hasattr(os, "O_NONBLOCK"):
                _xflags |= os.O_NONBLOCK
            _xfd = os.open(msh, _xflags)
            try:
                _xst = os.fstat(_xfd)
                if not _statx.S_ISREG(_xst.st_mode) or not _xst.st_ino \
                        or _xst.st_nlink != 1 \
                        or (_xst.st_dev, _xst.st_ino) != tuple(expected_identity) \
                        or output.is_symlink_entry(msh) \
                        or output.lstat_identity(msh) != (_xst.st_dev, _xst.st_ino):
                    if job is not None:
                        job.say("note: Fluent export source identity mismatch")
                    return None
                _xdup = os.dup(_xfd)
                try:
                    _xfh = os.fdopen(_xdup, "rb")
                except Exception:
                    os.close(_xdup)
                    raise
                _xcopied = 0
                with _xfh, open(_conv_in, "wb") as _xout:
                    while True:
                        _xb = _xfh.read(65536)
                        if not _xb:
                            break
                        _xcopied += len(_xb)
                        _xout.write(_xb)
                _xst2 = os.fstat(_xfd)
                if _xcopied != _xst.st_size or _xst2.st_nlink != 1 \
                        or (_xst2.st_dev, _xst2.st_ino) != (_xst.st_dev, _xst.st_ino) \
                        or _xst2.st_size != _xst.st_size \
                        or getattr(_xst2, "st_mtime_ns", None) != getattr(_xst, "st_mtime_ns", None) \
                        or getattr(_xst2, "st_ctime_ns", None) != getattr(_xst, "st_ctime_ns", None) \
                        or output.is_symlink_entry(msh) \
                        or output.lstat_identity(msh) != (_xst.st_dev, _xst.st_ino):
                    if job is not None:
                        job.say("note: Fluent export source changed during snapshot")
                    return None
            finally:
                os.close(_xfd)
        except (OSError, ValueError, RuntimeError) as _xe:
            if job is not None:
                job.say(f"note: Fluent export source unverifiable ({_xe})")
            if _snap_dir is not None:
                import shutil as _shx
                _shx.rmtree(_snap_dir, ignore_errors=True)
            return None
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run([sys.executable, "-m", "airmesh.fluent_cli",
                               "--msh", str(_conv_in), "--out", str(tmp)],
                              cwd=str(Path(__file__).resolve().parent.parent),
                              capture_output=True, text=True, timeout=600, **headless_kwargs())
    except (OSError, subprocess.TimeoutExpired) as exc:
        tmp.unlink(missing_ok=True)
        if _snap_dir is not None:
            import shutil as _shx2
            _shx2.rmtree(_snap_dir, ignore_errors=True)
        if job is not None:
            job.say(f"note: Fluent export failed ({exc})")
        return None
    ok = proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0
    if not ok:
        tail = (proc.stderr or "").strip().splitlines()[-1:] or ["conversion failed"]
        if job is not None:
            job.say(f"note: Fluent export failed ({tail[0]})")
        tmp.unlink(missing_ok=True)
        if _snap_dir is not None:
            import shutil as _shx3
            _shx3.rmtree(_snap_dir, ignore_errors=True)
        return None
    try:
        os.replace(tmp, out)
    except OSError as exc:
        tmp.unlink(missing_ok=True)          # never leave the temp behind
        if job is not None:
            job.say(f"note: Fluent export failed ({exc})")
        return None
    finally:
        if _snap_dir is not None:
            import shutil as _shx4
            _shx4.rmtree(_snap_dir, ignore_errors=True)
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
    # Carry the raw verdict through: `passed` must stay literally True/False so the
    # strict check downstream can tell True from "true" or 1. Gates are reported with
    # the key quality.Gate serialises (`ok`), with `passed` accepted for hand-built ones.
    passed = metrics.get("passed")
    failed_gates = [str(g.get("name")) for g in gates if not _gate_ok(g)]
    for g in gates:
        if _gate_ok(g):
            continue
        job.say(f"QUALITY REJECTED: {g.get('name')} = {g.get('value')} "
                f"(limit {g.get('limit')})")
    for w in metrics.get("warnings") or []:
        job.say(f"note: {w}")
    # previews live in their own folder so the mesh folder stays clean; they are
    # rendered into the job's private staging folder and published after acceptance,
    # never pruned by glob (that used to delete another job's renders)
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

    # no pruning pass here: the staging folder is whole-job-owned and is deleted
    # after the run, and published previews are replaced one by one by name
    # The .msh is the only result worth keeping: the case script has already run and
    # the params live in memory, so both are deleted rather than left in the folder.
    meta["_keep"] = False
    for extra in (outdir / f"{base}.py", outdir / f"{base}_params.json"):
        try:
            extra.unlink(missing_ok=True)
        except OSError:
            pass
    # triangle counts: every supplied alias must independently be a
    # nonnegative exact int (bool/float/str/null are malformed), absent
    # stays None, and two present aliases must agree exactly.
    def _tri_alias(key):
        if key not in metrics:
            return None, False
        v = metrics[key]
        return (v if type(v) is int and v >= 0 else None), True

    _t1, _has1 = _tri_alias("tris")
    _t2, _has2 = _tri_alias("triangles")
    if (_has1 and _t1 is None) or (_has2 and _t2 is None) \
            or (_has1 and _has2 and _t1 != _t2):
        _tri = None
    else:
        _tri = _t1 if _has1 else _t2
    return {
        "msh": str(msh), "msh_staged": str(msh), "fluent_msh": None,
        "crop": str(crop), "overview": str(over),
        "_meta": meta,
        "zones": zones,
        "nodes": metrics.get("nodes"), "quads": metrics.get("quads"),
        "cells": metrics.get("cells"),          # worker total, validated as-is downstream
        "triangles": _tri,
        "min_sj": metrics.get("min_sj"), "min_sicn": metrics.get("min_sicn"),
        "min_tri_sicn": metrics.get("min_tri_sicn"),
        "min_core_sicn": metrics.get("min_core_sicn"),
        "sj_share": metrics.get("sj_share_ok"), "inverted": metrics.get("inverted"),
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


def _finite(value) -> bool:
    """True for a real, finite NUMBER — rejects None, NaN, inf, strings, bools.

    A JSON worker report carries numbers as numbers; accepting "0.35" here
    would let a malformed report pass the strict-acceptance check.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _gate_ok(gate) -> bool:
    """A gate passes only on a literal ``True`` verdict.

    ``quality.Gate.as_dict`` serialises the verdict as ``ok``; hand-built gate dicts
    in payloads/tests use ``passed``. A string "False"/"true" or 1 is not a pass.
    """
    if not isinstance(gate, dict):
        return False
    seen = [gate[k] for k in ("ok", "passed") if k in gate]
    # Contradictory verdicts (ok: true, passed: false) are a failure, not a pass:
    # every verdict present must be literally True.
    return bool(seen) and all(v is True for v in seen)


def _report_problems(report: dict | None) -> list[str]:
    """Reasons a report is not an acceptable deliverable; empty list = acceptable.

    Fail closed on every ambiguous field: a verdict of "true", the string "0" for
    inverted, a NaN Jacobian or a report that contradicts itself must never be read
    as success. This is the single place the verdict policy lives.
    """
    if not isinstance(report, dict):
        return ["no report"]
    problems: list[str] = []
    if report.get("passed") is not True:
        problems.append("passed is not literally True")
    inverted = report.get("inverted")
    if type(inverted) is not int:          # bool is an int subclass: reject those too
        problems.append(f"inverted is missing or not an integer ({inverted!r})")
    elif inverted != 0:
        problems.append(f"{inverted} inverted cell(s)")
    counts = (report.get("quads"), report.get("triangles"))
    if not all(type(n) is int and n >= 0 for n in counts):
        problems.append(f"cell counts are missing or not integers ({counts!r})")
    elif sum(counts) <= 0:
        problems.append("no cells in the mesh")
    total = report.get("cells")
    if not (type(total) is int and total > 0
            and all(type(n) is int for n in counts) and total == sum(counts)):
        problems.append(f"reported cell total {total!r} missing/invalid or contradicts quads+triangles {counts!r}")
    gates = report.get("gates")
    if not isinstance(gates, list) or not gates:
        problems.append("the report carries no quality gates")
    else:
        failed = [str(g.get("name")) if isinstance(g, dict) else repr(g)
                  for g in gates if not _gate_ok(g)]
        if failed:
            problems.append("quality gate(s) failed: " + ", ".join(failed))
    # Applicable quality metrics must be present and finite numbers: a quad
    # mesh needs min_sj; any mesh with real triangles needs min_sicn. Missing
    # or null values are not a pass, and neither are numeric strings.
    if not _finite(report.get("min_sj")):
        problems.append(f"min_sj is missing or not a finite number ({report.get('min_sj')!r})")
    tris = counts[1] if type(counts[1]) is int else 0
    if tris > 0 and not _finite(report.get("min_sicn")):
        problems.append(f"min_sicn is missing or not a finite number ({report.get('min_sicn')!r})")
    elif report.get("min_sicn") is not None and not _finite(report.get("min_sicn")):
        problems.append(f"min_sicn is not finite ({report.get('min_sicn')!r})")
    return problems


def _msh_ok(result: dict | None) -> bool:
    """A real, non-empty .msh file exists at the recorded path."""
    if not isinstance(result, dict) or not result.get("msh"):
        return False
    try:
        path = Path(result["msh"])
        return path.is_file() and path.stat().st_size > 0
    except (OSError, TypeError, ValueError):
        return False


def _result_valid(result: dict | None) -> bool:
    """A finished job needs a real .msh and a report that passes every strict check."""
    return _msh_ok(result) and not _report_problems(result)


def _reject_reason(result: dict, problems: list[str]) -> str:
    """Operator-facing reason, keeping the inverted-cell message distinct."""
    inverted = result.get("inverted")
    if type(inverted) is int and inverted:
        return (f"{inverted} inverted cell(s) survived refinement — reduce growth rate, "
                f"add wall refinement, or lower max size")
    if result.get("passed") is not True:
        failed = result.get("failed_gates") or []
        detail = ", ".join(map(str, failed)) if failed else "no passing verdict in the report"
        return f"quality gates failed ({detail}) — mesh is not a deliverable"
    return "mesh report rejected: " + "; ".join(problems)


def _publish_artifacts(job: Job, plan: output.Plan, result: dict) -> str:
    """Move accepted artifacts from staging to the resolved output plan.

    Also the only place ``job.outdir`` becomes public and ``job.artifacts`` is filled,
    so a rejected attempt (or a still-running one) exposes nothing. Previews are
    published by exact name into ``previews/`` — never by glob, which used to delete
    another job's renders in a shared folder.

    Commits job.result/job.artifacts together after every required publish
    succeeds; the private staged path is kept in a local, never in the public
    result, and returned to the caller for Fluent conversion. Optional
    previews publish best-effort: a missing preview drops its key rather
    than failing the (already accepted) mesh.

    TRANSACTION BOUNDARY: every shared destination's canonical lock is
    acquired at its publication and HELD (via an ExitStack entered in
    deterministic destination order: mesh, then previews) through the
    public commit. A pre-commit registration failure restores prior shared
    bytes and removes newly created owned files WHILE the locks are still
    held, so no competing writer can interleave. Journals close in the
    stack's finally on every exit path.
    """
    from contextlib import ExitStack as _ES
    staged = str(result["msh"])
    # Boundaries from the validated plan dirs (lexical below their roots),
    # plus this job's OWN directory boundary for owned copies: a redirected
    # .jobs/<other-jid> can never satisfy either check.
    roots = output.plan_roots(plan)
    owned_dir = Path(plan.mesh_dir) / ".jobs" / job.id
    # Journaled publication with SEPARATE owned/shared collections:
    # _rollback_owned must never process a shared journal as an owned
    # installation (shared rollback is restore_shared under its lock,
    # handled at each publish site). Owned rollback removes ONLY files
    # this call created (verified-reuse files are preserved).
    _owned_journals: list[output.InstallJournal] = []
    _shared_journals: list[output.InstallJournal] = []
    _created_owned: list[tuple[object, object]] = []
    _shared_txns: list[tuple[object, object, object, object]] = []   # (journal, prior, dest, canon)
    def _rollback_owned() -> None:
        # Drive rollback from ACTIVE owned journals only (including a
        # publication that raised after its link claim, before provenance
        # returned): pins stay open until removals complete.
        _errs = []
        for _j in _owned_journals:
            if _j.active():
                try:
                    output.remove_owned(_j.installed_path, roots, owned_dir,
                                        expected_identity=_j.installed_identity)
                    _j.cleaned = True
                except (OSError, ValueError, RuntimeError) as _e:
                    _errs.append(str(_e))
        if _errs:
            job.say("note: owned rollback incomplete: " + "; ".join(_errs))
    def _rollback_shared() -> None:
        # Restore every published shared destination to its snapshot
        # (still under its canonical lock — the ExitStack releases after).
        for _j, _prior, _dest, _canon in _shared_txns:
            if _j.active():
                try:
                    _j.release_pin()
                    output.restore_shared(_j.installed_path, roots, _prior,
                                          expected_identity=_j.installed_identity,
                                          expected_canonical=_canon)
                    _j.cleaned = True
                except (OSError, ValueError, RuntimeError) as _rbe:
                    job.say(f"note: shared rollback incomplete ({_rbe})")
    def _close_all() -> None:
        for _j in _owned_journals + _shared_journals:
            try:
                _j.close()
            except Exception:
                pass
    with _ES() as _stack:
        # Journal cleanup registered as a STACK CALLBACK: every allocated
        # journal's pin/handle closes on EVERY exit (body exceptions
        # included), after rollback code in the body has run — pins stay
        # alive through rollback, no raw Windows handle leaks.
        _stack.callback(_close_all)
        try:
            # Job-owned immutable copies: the registry points at these, never at
            # the shared plan filenames, so a later job reusing the same plan
            # cannot silently change what an earlier job serves. The friendly
            # shared names are ALSO published for the operator's file browser.
            _jm = output.InstallJournal(); _owned_journals.append(_jm)
            msh, _created_m, _ident_m = output.publish_owned(
                result["msh"], owned_dir / Path(result["msh"]).name,
                roots, owned_dir, return_provenance=True, journal=_jm)
            # Accepted owned-mesh identity carried to the automatic
            # Fluent conversion (descriptor-bound private snapshot).
            job._accepted_mesh_identity = _ident_m
            if _created_m:
                _created_owned.append((Path(msh), _ident_m))
            _js = output.InstallJournal(); _shared_journals.append(_js)
            _canon_mesh = output.lexical_canonical(plan.msh)
            _stack.enter_context(output.shared_dest_lock(plan.msh, canonical_key=_canon_mesh))
            _prior_mesh_shared = output.snapshot_shared(plan.msh, roots, _canon_mesh)
            # Register the transaction BEFORE the mutation: an unexpected
            # exception after replacement but before publish_shared returns
            # is still covered by the journal-driven rollback below.
            _shared_txns.append((_js, _prior_mesh_shared, plan.msh, _canon_mesh))
            try:
                _inst_s, _ident_s = output.publish_shared(
                    msh, plan.msh, roots, return_identity=True,
                    expected_canonical=_canon_mesh, journal=_js,
                    expected_src_identity=_ident_m)
            except Exception:
                if _js.active():
                    try:
                        _js.release_pin()
                        output.restore_shared(_js.installed_path, roots, _prior_mesh_shared,
                                              expected_identity=_js.installed_identity,
                                              expected_canonical=_canon_mesh)
                        _js.cleaned = True
                    except (OSError, ValueError, RuntimeError) as _rbe:
                        job.say(f"note: mesh shared rollback incomplete ({_rbe})")
                raise
        except BaseException:
            _rollback_owned()
            _rollback_shared()
            _close_all()
            raise
        # === WHOLE-BODY PRE-COMMIT ROLLBACK SCOPE ===
        # Everything from here to commit_public (preview probing included)
        # runs inside one scope: any unexpected exception restores prior
        # shared bytes and removes created owned files while locks held.
        # Disarmed only after commit_public succeeds.
        _committed = False
        try:
            public = dict(result)
            public.pop("msh_staged", None)
            public["msh"] = str(msh)
            artifacts: dict[str, str] = {"msh": str(msh)}
            for key in ("crop", "overview"):
                src = result.get(key)
                if not src or not Path(src).is_file():
                    public.pop(key, None)
                    continue
                _jp = output.InstallJournal(); _owned_journals.append(_jp)
                _prior_preview = (plan.mesh_dir / "previews" / Path(src).name)
                _jps = output.InstallJournal(); _shared_journals.append(_jps)
                _prior_preview_bytes = None
                try:
                    _canon_preview = output.lexical_canonical(_prior_preview)
                    dest, _created_p, _ident_p = output.publish_owned(
                        src, owned_dir / Path(src).name, roots, owned_dir,
                        return_provenance=True, journal=_jp)
                    if _created_p:
                        _created_owned.append((Path(dest), _ident_p))
                    # Shared lock HELD through public commit (ExitStack).
                    _stack.enter_context(output.shared_dest_lock(_prior_preview, canonical_key=_canon_preview))
                    _prior_preview_bytes = output.snapshot_shared(
                        _prior_preview, roots, _canon_preview)
                    _shared_txns.append((_jps, _prior_preview_bytes, _prior_preview, _canon_preview))
                    try:
                        _inst_ps, _ident_ps = output.publish_shared(
                            dest, _prior_preview, roots,
                            return_identity=True, expected_canonical=_canon_preview,
                            journal=_jps, expected_src_identity=_ident_p)
                    except (OSError, ValueError, RuntimeError):
                        if _jps.active():
                            try:
                                _jps.release_pin()
                                output.restore_shared(_jps.installed_path, roots, _prior_preview_bytes,
                                                      expected_identity=_jps.installed_identity,
                                                      expected_canonical=_canon_preview)
                                _jps.cleaned = True
                            except (OSError, ValueError, RuntimeError) as _rbe:
                                job.say(f"note: {key} preview rollback incomplete ({_rbe})")
                        raise
                except (OSError, ValueError, RuntimeError) as exc:
                    # previews are optional: a failed preview never invalidates an
                    # accepted mesh — omit it and say so, rather than failing the job
                    # after the mesh already published. Journal-claimed files from
                    # the failed attempt are rolled back immediately.
                    if _jp.active():
                        try:
                            output.remove_owned(_jp.installed_path, roots, owned_dir,
                                                expected_identity=_jp.installed_identity)
                            _jp.cleaned = True    # exactly-once: _rollback_owned must skip it
                        except (OSError, ValueError, RuntimeError) as _rbe:
                            job.say(f"note: {key} preview owned rollback incomplete ({_rbe})")
                    # Shared journal leaves the txn list ONLY when its
                    # restoration succeeded (cleaned) or no mutation was
                    # recorded (inactive). An unrestored shared mutation
                    # stays registered so outer rollback retries it; if it
                    # still fails there, the transaction aborts loudly.
                    if _jps.cleaned or not _jps.active():
                        _shared_txns[:] = [t for t in _shared_txns if t[0] is not _jps]
                    job.say(f"note: {key} preview not published ({exc})")
                    public.pop(key, None)
                    # ROLLBACK GATE: a failed optional preview may commit
                    # ONLY when BOTH its journals are settled (inactive or
                    # cleaned). An unrestored shared mutation or orphaned
                    # owned install aborts the whole transaction into the
                    # outer rollback (locks/pins still held) — a successful
                    # mesh registration must never coexist with an
                    # unregistered mutation.
                    if _jp.active() or _jps.active():
                        raise RuntimeError(
                            f"optional {key} preview rollback incomplete; "
                            f"aborting publication transaction")
                    continue
                artifacts[key] = str(dest)
                public[key] = str(dest)
            job.commit_public(public, {**job.artifacts, **artifacts}, plan.mesh_dir,
                              plan_roots=[str(p) for p in roots])
            _committed = True
        except BaseException:
            if not _committed:
                _rollback_owned()
                _rollback_shared()
            raise
        job.base = plan.base
        _close_all()
        return staged


def run_job(job: Job, payload: dict) -> None:
    stage: Path | None = None
    _indeterminate_registration = False   # suppress finalizer persist when set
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
        base = plan.base
        # Deliberately no job.outdir here: nothing is public until a report is accepted,
        # so a caller polling a running job cannot download a half-built artifact.
        job.base = base

        params = mesh_params(payload, s.dy1_mm,
                             tuple(size.dy1_mm for size in per_element)
                             if len(per_element) > 1 else None).__dict__.copy()
        # Every attempt runs in its own server-owned folder: the script writes its .msh
        # next to itself, so two jobs sharing a base name never fight over one path.
        stage = _make_stage(job)
        job.say(f"staged in {stage.name}", 0.15)
        msh: Path | None = None
        metrics: dict = {}
        result: dict | None = None
        doc: dict = {}
        for attempt in range(2):
            # a fresh attempt folder: a retried run can never mistake the previous
            # attempt's .msh or params for its own output
            adir = stage / f"attempt{attempt + 1}"
            adir.mkdir()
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
            (adir / f"{base}_params.json").write_text(json.dumps(doc, indent=2))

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
            script = script_emit.emit(adir / f"{base}.py", name=base, params=params, elements=pts)
            job.say(f"wrote {script.name} + params.json", 0.2)

            msh, metrics = _run_script(job, script, adir, base)
            if int(metrics.get("inverted") or 0) == 0:
                break
            if attempt == 0:
                job.say(f"{metrics['inverted']} inverted cell(s) — refitting with a finer wall "
                        f"discretisation and meshing again", 0.55)
                for spec in specs:
                    spec.n_per_surface = int(spec.n_per_surface * 1.6)
                    spec.foil = None
                msh.unlink(missing_ok=True)

        result = _finish(job, msh, stage, base, doc, metrics)
        # NOTE: job.result is intentionally NOT assigned yet. _finish's dict
        # references staged paths; publishing it now would let pollers (and
        # the registry fallback, were one to exist) reach unaccepted files.
        # job.result is set only in _publish_artifacts, after acceptance.

        # Publish-after-accept: nothing leaves staging until the report is a pass by
        # every strict rule (literal True verdict, inverted == 0, real cells, gates ok).
        problems = _report_problems(result)
        if problems:
            job.complete("error", _reject_reason(result, problems))
            job.say(f"ERROR: {job.error}", 1.0)
            return
        if not _msh_ok(result):
            job.complete("error", "mesh report is incomplete: no readable .msh artifact")
            job.say(f"ERROR: {job.error}", 1.0)
            return

        staged_msh = _publish_artifacts(job, plan, result)
        if plan.want_fluent:
            # Convert from the ACCEPTED OWNED mesh (registered artifact),
            # identity-bound via a private verified snapshot — never from
            # the private staging pathname (a different inode).
            _owned_msh_path = Path((job.artifacts or {}).get("msh") or staged_msh)
            # Convert in PRIVATE staging (the stage dir is job-owned; its
            # parent chain cannot redirect into the plan), then publish the
            # Fluent file through the contained atomic helper: job-owned
            # copy registered, shared plan name published alongside.
            roots = output.plan_roots(plan)
            staged_fluent = stage / f"{base}_fluent.msh"
            native_stage = _to_fluent(_owned_msh_path, staged_fluent, job,
                                      expected_identity=getattr(job, "_accepted_mesh_identity", None))
            if native_stage is None:
                # Distinct from a quality failure, and no stale fluent copy is returned:
                # the old file may still exist on disk but is not this job's artifact.
                job.complete("error", "mesh accepted but the Fluent conversion failed — "
                                      "no Fluent file was published for this run")
                job.say(f"ERROR: {job.error}", 1.0)
                return
            _owned_journal = output.InstallJournal()
            _shared_journal = output.InstallJournal()
            _durable_committed = False
            _owned_fluent_installed: Path | None = None
            _owned_fluent_identity = None
            _shared_fluent_identity = None
            with job._fluent_lock:
                _canon_fluent = output.lexical_canonical(plan.fluent_msh)
                with output.shared_dest_lock(plan.fluent_msh, canonical_key=_canon_fluent):
                    # Snapshot + validation INSIDE both locks: the shared
                    # bytes cannot change under this transaction, so a
                    # later rollback can never restore stale bytes over a
                    # concurrent success on the same destination.
                    if output.lexical_canonical(plan.fluent_msh) != _canon_fluent:
                        raise ValueError("shared Fluent destination drifted before publication")
                    _dest_check = output.assert_contained(plan.fluent_msh, roots)
                    if any(part.lower() == ".jobs" for part in _dest_check.parts):
                        raise ValueError("refusing to publish into the job-owned namespace")
                    if _dest_check.name != plan.fluent_msh.name:
                        raise ValueError("shared Fluent leaf drifted before snapshot")
                    _prior_shared = output.snapshot_shared(
                        plan.fluent_msh, roots, _canon_fluent)
                    try:
                        _owned_fluent_installed, _owned_fluent_identity = output.publish_no_replace(
                            native_stage, plan.mesh_dir / ".jobs" / job.id / staged_fluent.name,
                            roots, plan.mesh_dir / ".jobs" / job.id,
                            return_identity=True, journal=_owned_journal)
                        _inst_shared, _shared_fluent_identity = output.publish_shared(
                            _owned_fluent_installed, plan.fluent_msh, roots,
                            return_identity=True, expected_canonical=_canon_fluent,
                            journal=_shared_journal,
                            expected_src_identity=_owned_fluent_identity)
                        # Durable candidate BEFORE public commit (same
                        # protocol as the on-demand endpoint): strict persist
                        # of the candidate state, then one locked commit —
                        # all still inside the shared-destination lock.
                        _cand_result = dict(job.result)
                        _cand_result["fluent_msh"] = str(_owned_fluent_installed)
                        _cand_artifacts = dict(job.artifacts)
                        _cand_artifacts["fluent_msh"] = str(_owned_fluent_installed)
                        _persist(job, strict=True,
                                 state={"result": _cand_result,
                                        "artifacts": _cand_artifacts,
                                        "status": "done",
                                        "finished": time.time()})
                        _durable_committed = True
                        # Pending state set AT THE COMMIT POINT, before any
                        # fallible live sync (incl. BaseException): cleared
                        # only after successful synchronization.
                        job._registration_pending = True
                        # === DURABLE COMMIT POINT ===
                        # History now durably references the candidate.
                        # commit_public only aligns the live view; its
                        # failure (any BaseException) must never trigger
                        # artifact rollback nor stale finalizer persistence.
                        try:
                            job.commit_public(_cand_result, _cand_artifacts, job.outdir)
                            job._registration_pending = False
                        except BaseException as _cpe:
                            raise DurableCommittedError(
                                f"live-state sync failed after durable Fluent "
                                f"registration: {_cpe!r}") from _cpe
                    except DurableCommittedError as exc:
                        job.complete("error",
                                     f"mesh accepted and the Fluent "
                                     f"registration is durably committed; "
                                     f"live-state sync failed ({exc}); "
                                     f"artifacts preserved")
                        job.say(f"ERROR: {job.error}", 1.0)
                        return
                    except IndeterminateCommitError as exc:
                        # History replace landed but durability is uncertain:
                        # committed history may reference the new artifacts.
                        # Preserve EVERYTHING — no removal, no restore, no
                        # retirement — and report plainly. The outer finally
                        # persist is SUPPRESSED for this transaction: writing
                        # the old live registry over a possibly committed
                        # candidate would destroy the reconciliation evidence.
                        _indeterminate_registration = True
                        job.complete("error",
                                     f"mesh accepted but the Fluent registration "
                                     f"durability is indeterminate ({exc}); "
                                     f"artifacts preserved for reconciliation")
                        job.say(f"ERROR: {job.error}", 1.0)
                        return
                    except BaseException as exc:
                        if _durable_committed or isinstance(exc, DurableCommittedError):
                            # Durable history references the candidate:
                            # artifact rollback is FORBIDDEN.
                            job.complete("error",
                                         f"mesh accepted and the Fluent "
                                         f"registration is durably committed; "
                                         f"a later sync step failed ({exc!r}); "
                                         f"artifacts preserved")
                            job.say(f"ERROR: {job.error}", 1.0)
                            return
                        _errs = []
                        if _owned_journal.active():
                            try:
                                output.remove_owned(
                                    _owned_journal.installed_path, roots,
                                    plan.mesh_dir / ".jobs" / job.id,
                                    expected_identity=_owned_journal.installed_identity)
                            except (OSError, ValueError, RuntimeError) as _e:
                                _errs.append(str(_e))
                        if _shared_journal.active():
                            try:
                                _shared_journal.release_pin()
                                output.restore_shared(
                                    _shared_journal.installed_path, roots, _prior_shared,
                                    expected_identity=_shared_journal.installed_identity,
                                    expected_canonical=_canon_fluent)
                            except (OSError, ValueError, RuntimeError) as _e:
                                _errs.append(str(_e))
                        job.complete("error", f"mesh accepted but the Fluent publish failed ({exc})"
                                      + (f"; rollback incomplete: {'; '.join(_errs)}" if _errs else ""))
                        job.say(f"ERROR: {job.error}", 1.0)
                        return
                    finally:
                        _owned_journal.close()
                        _shared_journal.close()
            owned_fluent = _owned_fluent_installed
        job.say("done", 1.0)
        job.complete("done")
    except Exception as exc:
        job.complete("error", str(exc))
        job.say(f"ERROR: {exc}")
        job.log.extend(traceback.format_exc().splitlines()[-6:])
    finally:
        if stage is not None:
            # deletes only this job's own staging folder; published artifacts stay
            shutil.rmtree(stage, ignore_errors=True)
        if job.finished is None:
            job.finished = time.time()
        # Serialized with Fluent registration transactions on the same
        # per-job lock: the finalizer can never overwrite history with the
        # pre-export registry after an export persisted its candidate.
        # EXCEPT after an indeterminate registration: history may already
        # reference the preserved candidate, and the old live registry must
        # never overwrite it here. The JOB-LEVEL pending flag covers
        # endpoint registrations too (set under this same lock), not just
        # this invocation's local flag.
        with job._fluent_lock:
            if not _indeterminate_registration \
                    and not getattr(job, "_registration_pending", False):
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
    _indeterminate_registration = False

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

        # Manifest: write privately in this batch job's stage, publish a
        # job-owned immutable copy (registered), then the shared operator
        # name. A reused sweep folder can no longer rewrite an earlier
        # job's registered manifest or expose a partial file.
        import tempfile as _tf
        stage_dir = _make_stage(job)   # same allocator+fallback as mesh jobs
        try:
            stage_manifest = stage_dir / f"{output._safe(base)}_manifest.csv"
            with stage_manifest.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            roots = [Path(mesh_dir), Path(fluent_dir)]
            _mjournal = output.InstallJournal()
            _mshared_journal = output.InstallJournal()
            shared_manifest = mesh_dir / stage_manifest.name
            _canon_manifest = output.lexical_canonical(shared_manifest)
            try:
                owned_manifest, _created_man, _ident_man = output.publish_owned(
                    stage_manifest, mesh_dir / ".jobs" / job.id / stage_manifest.name,
                    roots, mesh_dir / ".jobs" / job.id,
                    return_provenance=True, journal=_mjournal)
                with output.shared_dest_lock(shared_manifest, canonical_key=_canon_manifest):
                    _prior_manifest = output.snapshot_shared(
                        shared_manifest, roots, _canon_manifest)
                    try:
                        _inst_ms, _ident_ms = output.publish_shared(
                            owned_manifest, shared_manifest, roots,
                            return_identity=True, expected_canonical=_canon_manifest,
                            journal=_mshared_journal,
                            expected_src_identity=_ident_man)
                        # Public registration INSIDE the shared lock and
                        # journal lifetime: a pre-commit failure restores
                        # the shared snapshot and removes the owned copy
                        # before the lock is released — no competing writer
                        # can interleave, no unregistered mutation remains.
                        job.commit_public(
                            {"manifest": str(owned_manifest), "cases": rows,
                             "dir": str(mesh_dir),
                             "fluent_dir": str(fluent_dir) if want_fluent else None},
                            {**job.artifacts, "manifest": str(owned_manifest)},
                            mesh_dir, plan_roots=[str(mesh_dir), str(fluent_dir)])
                    except BaseException:
                        # Rollback INSIDE the shared lock (incl. owned
                        # removal): no other writer can interleave between
                        # publication and restoration, and the owned copy
                        # never outlives a failed registration.
                        if _mshared_journal.active():
                            try:
                                _mshared_journal.release_pin()
                                output.restore_shared(
                                    _mshared_journal.installed_path, roots, _prior_manifest,
                                    expected_identity=_mshared_journal.installed_identity,
                                    expected_canonical=_canon_manifest)
                                _mshared_journal.cleaned = True
                            except (OSError, ValueError, RuntimeError) as _rbe:
                                job.say(f"note: manifest rollback incomplete ({_rbe})")
                        if _mjournal.active():
                            try:
                                output.remove_owned(_mjournal.installed_path, roots,
                                                    mesh_dir / ".jobs" / job.id,
                                                    expected_identity=_mjournal.installed_identity)
                                _mjournal.cleaned = True
                            except (OSError, ValueError, RuntimeError) as _rbe:
                                job.say(f"note: manifest owned rollback incomplete ({_rbe})")
                        raise
            except BaseException:
                # Outer safety net covering owned publication, lock
                # acquisition, and snapshot (before the inner scope):
                # any active owned claim is removed; cleaned journals are
                # inert (never double-removed).
                if _mjournal.active():
                    try:
                        output.remove_owned(_mjournal.installed_path, roots,
                                            mesh_dir / ".jobs" / job.id,
                                            expected_identity=_mjournal.installed_identity)
                        _mjournal.cleaned = True
                    except (OSError, ValueError, RuntimeError) as _rbe:
                        job.say(f"note: manifest owned rollback incomplete ({_rbe})")
                raise
            finally:
                _mjournal.close()
                _mshared_journal.close()
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
        job.base = base
        job.say(f"sweep complete: {len(rows)} cases", 1.0)
        job.complete("done")
    except Exception as exc:
        job.complete("error", str(exc))
        job.say(f"ERROR: {exc}")
    finally:
        if job.finished is None:
            job.finished = time.time()
        # Serialized with Fluent registration transactions on the same
        # per-job lock: the finalizer can never overwrite history with the
        # pre-export registry after an export persisted its candidate.
        with job._fluent_lock:
            if not _indeterminate_registration \
                    and not getattr(job, "_registration_pending", False):
                _persist(job)