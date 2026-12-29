"""Where results land.

One place that decides the folder tree, so single runs, sweeps and the Fluent
copies cannot drift apart:

The browser uses ``layout: "stack"``: Gmsh mesh, Fluent mesh, and journal
share ``<root>/<stack>/`` or ``<root>/<stack>/sweeps/<label>/``.

API consumers can still use ``layout: "standard"`` for separate ``mesh/``
and ``fluent/`` trees or omit the layout for the legacy flat directory.
"""
from __future__ import annotations

import os
import math
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

KINDS = ("mesh", "fluent")
MAX_SEGMENT = 90
_WINDOWS_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{port}{digit}" for port in ("COM", "LPT") for digit in "123456789¹²³"
}


def _safe(segment: str) -> str:
    """One filesystem-safe path segment: no separators, no traversal, no dotfiles."""
    text = str(segment).strip()
    for bad in ("/", "\\", ":", "*", "?", '"', "<", ">", "|", "\0"):
        text = text.replace(bad, "_")
    text = "".join("_" if ch.isspace() or ord(ch) < 32 else ch for ch in text)
    text = "_".join(part for part in text.split(".") if part) if text.startswith(".") else text
    while ".." in text:
        text = text.replace("..", ".")
    text = text[:MAX_SEGMENT].strip(" .")
    if not text:
        raise ValueError("output name is empty after sanitising")
    if text.partition(".")[0].upper() in _WINDOWS_DEVICE_NAMES:
        text = "_" + text[:MAX_SEGMENT - 1]
    return text


def _number(value: float) -> str:
    """Lossless filesystem-safe float text: 0.0 -> 0, -1.0 -> m1, 2.5 -> 2p5.

    Uses ``repr`` (shortest round-tripping decimal) so distinct sweep values
    cannot collapse onto the same folder/case name, then maps ``-``/``.``.
    Integral values drop the trailing ``.0`` to keep the historical names.
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("sweep values must be finite numbers")
    text = repr(number)
    if text.endswith(".0"):
        text = text[:-2]
    return text.replace("-", "m").replace(".", "p")


def layout(root: str | Path, kind: str = "mesh") -> Path:
    """``<root>/mesh`` or ``<root>/fluent``, created on demand."""
    if kind not in KINDS:
        raise ValueError(f"unknown output kind {kind!r}; expected one of {KINDS}")
    path = Path(root).expanduser().resolve() / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def sweep_label(knob: str, start: float, stop: float, step: float) -> str:
    """``sweep_stack_aoa_0_to_10_step2p5`` — obvious in a file browser."""
    return _safe(f"sweep_{knob}_{_number(start)}_to_{_number(stop)}_step{_number(step)}")


def sweep_dirs(root: str | Path, knob: str, start: float, stop: float,
               step: float) -> tuple[Path, Path]:
    """(mesh, fluent) folders for one sweep, created on demand.

    Sweeps live under each kind's dedicated ``sweeps/`` folder so single
    cases stay at the top level and a sweep family is easy to find.
    """
    label = sweep_label(knob, start, stop, step)
    mesh = layout(root, "mesh") / "sweeps" / label
    fluent = layout(root, "fluent") / "sweeps" / label
    mesh.mkdir(parents=True, exist_ok=True)
    fluent.mkdir(parents=True, exist_ok=True)
    return mesh, fluent


def _probe_writable(directory: Path) -> None:
    """Create and remove a real file so existing-but-unwritable dirs fail."""
    with tempfile.NamedTemporaryFile(prefix=".airmesh-write-", dir=directory,
                                     delete=True) as fh:
        fh.write(b"x")


def _resolved_base(root: str | Path) -> Path:
    return Path(root).expanduser().resolve()


def ensure_root(root: str | Path) -> Path:
    """Create and verify the output root without creating any case folders."""
    try:
        base = _resolved_base(root)
    except RuntimeError as exc:   # e.g. a symlink loop while resolving
        raise OSError(f"cannot resolve output folder {root}: {exc}") from exc
    base.mkdir(parents=True, exist_ok=True)
    _probe_writable(base)
    return base


def case_name(base: str, index: int, knob: str, value: float) -> str:
    """``BE122_case03_stack_aoa_p2p5`` — the case's file stem inside a sweep.

    The case index/knob/value suffix is what makes the file unique, so it is
    reserved room first and never truncated: a 90-character base used to be
    truncated *after* the suffix and every case in the sweep collapsed onto the
    same name. A long knob is trimmed while the indexed value suffix survives.
    """
    head = f"_case{index + 1:02d}_"
    tail = f"_{_number(value)}"
    knob_text = _safe(knob)
    # Keep at least one character for the base stem; trim the knob if needed.
    knob_room = max(1, MAX_SEGMENT - len(head) - len(tail) - 1)
    suffix = f"{head}{knob_text[:knob_room]}{tail}"
    room = max(1, MAX_SEGMENT - len(suffix))
    stem = _safe(base)[:room]
    return f"{stem}{suffix}"


def fluent_name(stem: str) -> str:
    return f"{stem}_fluent.msh"


import threading as _threading

_SHARED_DEST_LOCKS: dict[str, object] = {}
_SHARED_DEST_LOCKS_GUARD = _threading.Lock()


def ensure_dir_durable(path: str | Path) -> None:
    """mkdir(parents=True) then strict-sync the containing directory of
    EVERY component of the chain (not only newly created ones), in
    dependency order (top-down), so a crash cannot orphan any part of the
    subtree that durable history may reference — including retries after a
    failed barrier (directories already present) and concurrently created
    ancestors. Strict on POSIX; documented no-op on Windows."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    chain = []
    cur = p
    while True:
        chain.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    for node in reversed(chain):              # topmost first: parent before child
        fsync_dir(node.parent, strict=True)
    fsync_dir(p, strict=True)


def registry_owned_ok(registered_path, mesh_root, job_id) -> bool:
    """ONE validator for persisted owned registrations (restore + API).

    The registration (normalized against the stored mesh root when
    relative) must be EXACTLY the intended lexical owned path
    ``<mesh_root>/.jobs/<jid>/<basename>`` — string-equal after
    normalization, never merely resolve-equal: resolving both sides launders
    a same-basename redirect chain through a shared symlink. The leaf entry
    itself must not be a redirect, and the resolved destination must equal
    the unmodified lexical destination (no following through the leaf).
    """
    p = Path(registered_path)
    if not p.is_absolute():
        p = Path(mesh_root) / p
    intended = Path(mesh_root) / ".jobs" / str(job_id) / p.name
    # Lexical equality (case-folded on Windows): relative registrations
    # normalize to the intended owned path only when they already are it.
    a = str(p).replace("\\", "/")
    b = str(intended).replace("\\", "/")
    if os.name == "nt":
        a, b = a.casefold(), b.casefold()
    if a != b:
        return False
    if is_symlink_entry(p):
        return False
    try:
        return p.resolve() == intended
    except (OSError, ValueError, RuntimeError):
        return False


def lexical_canonical(dest: str | Path) -> str:
    """Canonical identity of the INTENDED destination: lexical parent chain
    (never resolved through descendants), leaf verbatim, case-folded on
    Windows. The parent component is the plan directory AS STORED — a
    pre-existing redirect of a descendant parent cannot launder itself
    into the key, because the key is built from the stored lexical path,
    not from resolving anything on disk."""
    p = Path(dest)
    key = str(p)
    return key.casefold() if os.name == "nt" else key


def lstat_identity(path: str | Path):
    """(dev, ino) from lstat (does NOT follow symlinks), or None."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not st.st_ino:
        return None
    return (st.st_dev, st.st_ino)


def is_symlink_entry(path: str | Path) -> bool:
    try:
        return os.path.islink(path)
    except OSError:
        return False


def _canonical_dest(dest: str | Path) -> str:
    """One identity for equivalent destinations: absolute, resolved where
    possible, case-folded on case-insensitive filesystems (Windows)."""
    p = Path(dest).expanduser().resolve()
    key = str(p)
    return key.casefold() if os.name == "nt" else key


def shared_dest_lock(dest: str | Path, canonical_key: str | None = None):
    """One RLock per canonical shared destination, process-wide.

    Every writer of an operator-facing shared filename (runner automatic
    Fluent publish, on-demand export transaction and its rollback) takes
    this lock, so transactions on the same destination serialize across
    jobs and actors and a failing transaction can never restore stale
    bytes over a concurrent success. Lock order is always job lock ->
    shared-dest lock.
    """
    key = canonical_key if canonical_key is not None else _canonical_dest(dest)
    with _SHARED_DEST_LOCKS_GUARD:
        lock = _SHARED_DEST_LOCKS.get(key)
        if lock is None:
            lock = _threading.RLock()
            _SHARED_DEST_LOCKS[key] = lock
        return lock


def trusted_roots(mesh_dir: str | Path) -> list[Path]:
    """Publication boundaries for a job landing in ``mesh_dir``.

    Boundaries are ANCHORED at the resolved plan root and kept lexical below
    it: the sibling fluent root is ``<plan-parent>/fluent`` as a lexical path,
    NOT resolved. Resolving it would follow a planted symlink and promote
    the redirect target to a trusted root — the exact escape containment
    exists to prevent. Destination checks (assert_contained) resolve the
    destination fully and compare against these lexical boundaries, so a
    redirected descendant fails while the boundary itself stays put.
    """
    root = Path(mesh_dir).expanduser().resolve()
    roots = [root]
    if root.name == "mesh":
        roots.append(root.parent / "fluent")
    elif root.parent.name == "mesh":
        # legacy labelled sweep dir: <root>/mesh/<label>/
        roots.append(root.parent.parent / "fluent" / root.name)
    elif root.parent.name == "sweeps" and root.parent.parent.name == "mesh":
        # sweep dir: <root>/mesh/sweeps/<label>/ with <root>/fluent/sweeps/<label>/
        roots.append(root.parent.parent.parent / "fluent" / "sweeps" / root.name)
    return roots


def plan_roots(plan: "Plan") -> list[Path]:
    """Lexical publication boundaries derived from the VALIDATED plan dirs.

    `Plan.mesh_dir`/`fluent_dir` were resolved once in resolve() from the
    payload. Boundaries are those resolved dirs kept lexical below their
    own roots — never re-derived from artifact paths or re-resolved at
    download time, so redirecting a descendant cannot widen authority.
    """
    return [Path(plan.mesh_dir), Path(plan.fluent_dir)]


def assert_contained(dest: str | Path, roots: list[Path]) -> Path:
    """Return ``dest`` resolved, or raise if it escapes every trusted root.

    The DESTINATION is fully resolved (following any symlinks in its
    existing parents) and compared against the lexical boundaries from
    trusted_roots(). Checked BEFORE any directory creation or write: a
    redirected parent (symlinked previews/, fluent/, .jobs/) is rejected
    here, not written through and caught later at download time.
    """
    resolved = Path(dest).expanduser().resolve()
    if not any(resolved.is_relative_to(Path(r)) for r in roots):
        raise ValueError(f"refusing to publish outside the output plan: {resolved}")
    return resolved


def assert_owned(dest: str | Path, plan_roots: list[Path], owned_dir: str | Path) -> Path:
    """Resolved dest must satisfy BOTH boundaries: inside the plan roots AND
    inside this job's own directory. The AND is the point — plan-root-only
    acceptance lets a redirect into a sibling job's directory pass.

    LEAF BINDING: an existing leaf SYMLINK (or any redirect entry) at the
    destination is rejected outright — following it, even to another file
    inside the same owned dir, would let a planted link redirect an
    exclusive installation or a verified reuse onto unintended bytes.
    """
    if is_symlink_entry(dest):
        raise ValueError(f"refusing to follow a redirect entry at owned destination: {dest}")
    resolved = assert_contained(dest, plan_roots)
    owned = Path(owned_dir)
    if not resolved.is_relative_to(owned):
        raise ValueError(f"refusing to publish outside the job's own directory: {resolved}")
    return resolved


def publish_owned(src: str | Path, owned_dest: str | Path,
                  plan_roots: list[Path], owned_dir: str | Path,
                  return_provenance: bool = False,
                  journal: InstallJournal | None = None):
    """Publish to a job-owned destination under BOTH boundaries, immutably.

    Owned artifacts are never replaced: identical existing content is
    reused after verification; differing existing content is refused.
    Installation goes through publish_no_replace (atomic link claim).
    """
    dest = Path(owned_dest)
    resolved = assert_owned(dest, plan_roots, owned_dir)
    if resolved.exists() and resolved.is_file():
        # Verified reuse requires aDescriptor-verifiable, exclusively owned
        # destination: open it once, derive identity+link count+bytes from
        # THAT descriptor, and refuse when identity cannot be established
        # or the file is multiply linked / aliased to the source.
        # Non-following, NONBLOCKING opens: a destination swapped to a FIFO
        # between the existence check and open must fail promptly, never
        # block reuse/migration indefinitely. Regular type + identity are
        # verified from the descriptor BEFORE any bytes are read.
        _nflags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            _nflags |= os.O_NOFOLLOW
        if hasattr(os, "O_NONBLOCK"):
            _nflags |= os.O_NONBLOCK
        try:
            _rfd = os.open(resolved, _nflags)
        except OSError as _e:
            raise FileExistsError(f"refusing unverifiable owned reuse: {resolved}") from _e
        try:
            _rst = os.fstat(_rfd)
            import stat as _statru
            _rid = (_rst.st_dev, _rst.st_ino) if _rst.st_ino else None
            if _rid is None or _rst.st_nlink != 1 or not _statru.S_ISREG(_rst.st_mode):
                raise FileExistsError(
                    f"refusing to reuse an externally aliased owned destination: {resolved}")
            # Keep BOTH descriptors open for the entire comparison: source
            # identity, source bytes, destination bytes, and destination
            # identity all come from these exact open files — never from a
            # pathname re-read after closing.
            try:
                _sfd = os.open(src, _nflags)
            except OSError as _e:
                raise FileExistsError(f"refusing unverifiable owned reuse: {resolved}") from _e
            try:
                _sst = os.fstat(_sfd)
                _sid = (_sst.st_dev, _sst.st_ino) if _sst.st_ino else None
                if _sid is None or _sid == _rid or not _statru.S_ISREG(_sst.st_mode):
                    raise FileExistsError(
                        f"refusing to reuse an externally aliased owned destination: {resolved}")
                _rbytes = b""
                _rdup = os.dup(_rfd)
                try:
                    _rfh = os.fdopen(_rdup, "rb")
                except Exception:
                    os.close(_rdup)
                    raise
                with _rfh:
                    while True:
                        _chunk = _rfh.read(65536)
                        if not _chunk:
                            break
                        _rbytes += _chunk
                _sbytes = b""
                _sdup = os.dup(_sfd)
                try:
                    _sfh = os.fdopen(_sdup, "rb")
                except Exception:
                    os.close(_sdup)
                    raise
                with _sfh:
                    while True:
                        _chunk = _sfh.read(65536)
                        if not _chunk:
                            break
                        _sbytes += _chunk
                # Final revalidation from the STILL-OPEN descriptors: the
                # destination pathname must still name this exact file, and
                # its link count must still be exclusive, before reuse is
                # accepted.
                _rst2 = os.fstat(_rfd)
                if (_rst2.st_dev, _rst2.st_ino) != _rid or _rst2.st_nlink != 1 \
                        or lstat_identity(resolved) != _rid:
                    raise FileExistsError(
                        f"refusing unverifiable owned reuse (destination moved): {resolved}")
                # Content durability barrier: a pre-existing identical file
                # may never have been fsynced. On Windows, flushing an RDONLY
                # descriptor fails (write access required) — so perform the
                # barrier on a SECOND descriptor opened read-write (identity
                # re-verified on it first), retaining identity/link-count/byte
                # verification on the original descriptor.
                try:
                    _wflags = os.O_RDWR
                    if hasattr(os, "O_NOFOLLOW"):
                        _wflags |= os.O_NOFOLLOW
                    if hasattr(os, "O_NONBLOCK"):
                        _wflags |= os.O_NONBLOCK
                    _wfd = os.open(resolved, _wflags)
                except OSError as _e:
                    raise FileExistsError(
                        f"refusing unverifiable owned reuse (content barrier "
                        f"unavailable): {resolved}") from _e
                try:
                    _wst = os.fstat(_wfd)
                    if (_wst.st_dev, _wst.st_ino) != _rid \
                            or not _statru.S_ISREG(_wst.st_mode):
                        raise FileExistsError(
                            f"refusing unverifiable owned reuse (barrier "
                            f"descriptor mismatch): {resolved}")
                    try:
                        os.fsync(_wfd)
                    except OSError as _e:
                        raise FileExistsError(
                            f"refusing unverifiable owned reuse (content sync "
                            f"failed): {resolved}") from _e
                finally:
                    os.close(_wfd)
                # POST-BARRIER REVALIDATION: the barrier operation is
                # fallible and slow; a substitution or new hard link during
                # it must refuse reuse. Re-check boundaries, pathname
                # identity, regular type, and exclusive link count from the
                # still-open verification descriptor before accepting.
                _rst3 = os.fstat(_rfd)
                import stat as _stat3
                if (_rst3.st_dev, _rst3.st_ino) != _rid or _rst3.st_nlink != 1 \
                        or not _stat3.S_ISREG(_rst3.st_mode) \
                        or lstat_identity(resolved) != _rid \
                        or is_symlink_entry(resolved):
                    raise FileExistsError(
                        f"refusing unverifiable owned reuse (changed during "
                        f"barrier): {resolved}")
                # METADATA + DIGEST STABILITY across the barrier: an
                # in-place same-inode rewrite after the destination read
                # changes mtime_ns/ctime_ns (and the fresh digest) even
                # when identity/size/link-count survive. Re-hash the
                # destination through the still-open descriptor and
                # require equality with the accepted source digest, plus
                # unchanged source metadata.
                _digest_r = __import__("hashlib").sha256()
                _rdup3 = os.dup(_rfd)
                try:
                    _rfh3 = os.fdopen(_rdup3, "rb")
                except Exception:
                    os.close(_rdup3)
                    raise
                with _rfh3:
                    _rfh3.seek(0)
                    while True:
                        _c3 = _rfh3.read(65536)
                        if not _c3:
                            break
                        _digest_r.update(_c3)
                _digest_s = __import__("hashlib").sha256()
                _sdup3 = os.dup(_sfd)
                try:
                    _sfh3 = os.fdopen(_sdup3, "rb")
                except Exception:
                    os.close(_sdup3)
                    raise
                with _sfh3:
                    _sfh3.seek(0)
                    while True:
                        _c4 = _sfh3.read(65536)
                        if not _c4:
                            break
                        _digest_s.update(_c4)
                _rst4 = os.fstat(_rfd)
                _sst4 = os.fstat(_sfd)
                if _digest_r.digest() != _digest_s.digest() \
                        or (_rst4.st_dev, _rst4.st_ino) != _rid or _rst4.st_nlink != 1 \
                        or _rst4.st_size != _rst.st_size \
                        or getattr(_rst4, "st_mtime_ns", None) != getattr(_rst, "st_mtime_ns", None) \
                        or getattr(_rst4, "st_ctime_ns", None) != getattr(_rst, "st_ctime_ns", None) \
                        or (_sst4.st_dev, _sst4.st_ino) != _sid \
                        or getattr(_sst4, "st_mtime_ns", None) != getattr(_sst, "st_mtime_ns", None):
                    raise FileExistsError(
                        f"refusing unverifiable owned reuse (content changed "
                        f"during barrier): {resolved}")
                # DIRECTORY DURABILITY for reuse: the namespace entry must
                # be as durable as a fresh installation proves (an
                # interrupted install may have left an identical file whose
                # directory entry was never synced). Same strict ancestor
                # chain as publish_no_replace, then final revalidation.
                # Failure preserves the pre-existing file (never deletes).
                ensure_dir_durable(resolved.parent)
                _rst5 = os.fstat(_rfd)
                if (_rst5.st_dev, _rst5.st_ino) != _rid or _rst5.st_nlink != 1 \
                        or lstat_identity(resolved) != _rid \
                        or is_symlink_entry(resolved):
                    raise FileExistsError(
                        f"refusing unverifiable owned reuse (changed during "
                        f"directory barrier): {resolved}")
                # POST-DIRECTORY-BARRIER REVALIDATION: size + high-res
                # timestamps + fresh digest from the still-open descriptors
                # must still match the accepted comparison — a same-inode
                # rewrite during the barrier is refused (pre-existing file
                # preserved, never deleted).
                if _rst5.st_size != _rst.st_size \
                        or getattr(_rst5, "st_mtime_ns", None) != getattr(_rst, "st_mtime_ns", None) \
                        or getattr(_rst5, "st_ctime_ns", None) != getattr(_rst, "st_ctime_ns", None):
                    raise FileExistsError(
                        f"refusing unverifiable owned reuse (content changed "
                        f"during directory barrier): {resolved}")
                _digest_r2 = __import__("hashlib").sha256()
                _rdup5 = os.dup(_rfd)
                try:
                    _rfh5 = os.fdopen(_rdup5, "rb")
                except Exception:
                    os.close(_rdup5)
                    raise
                with _rfh5:
                    _rfh5.seek(0)
                    while True:
                        _c5 = _rfh5.read(65536)
                        if not _c5:
                            break
                        _digest_r2.update(_c5)
                if _digest_r2.digest() != _digest_s.digest():
                    raise FileExistsError(
                        f"refusing unverifiable owned reuse (digest changed "
                        f"during directory barrier): {resolved}")
                assert_owned(resolved, plan_roots, owned_dir)
            finally:
                os.close(_sfd)
        finally:
            os.close(_rfd)
        if _rbytes == _sbytes:
            # Verified reuse: NOT created by this invocation.
            if return_provenance:
                return resolved, False, _rid
            return resolved
        raise FileExistsError(f"refusing to overwrite existing owned artifact: {resolved}")
    if return_provenance:
        _p, _ident = publish_no_replace(src, dest, plan_roots, owned_dir,
                                        return_identity=True, journal=journal)
        return _p, True, _ident
    return publish_no_replace(src, dest, plan_roots, owned_dir, journal=journal)


class InstallJournal:
    """Records a shared/owned installation at the mutation instant.

    The journal is populated by the publishing primitive the moment the
    replace/link succeeds (before any fallible post-install verification),
    so a verification failure can never leave an unjournaled mutation:
    rollback handlers read the journal even when the helper raises.

    The journal also RETAINS an open handle to the installed file for the
    whole transaction: the inode cannot be recycled while open, so the
    recorded (dev, ino) identity cannot drift onto a replacement file
    between publication and rollback. Call close() at transaction end.
    """
    def __init__(self):
        self.installed_path = None
        self.installed_identity = None
        self.canonical = None
        self._handle = None
        self.cleaned = False
        self.cleanup_error = None

    def active(self) -> bool:
        """True while this journal records a live installation needing
        rollback. A cleaned journal (primitive already removed its claim)
        is inert: callers must not retry removal or report it incomplete."""
        return self.installed_path is not None and not self.cleaned

    def pin(self, path) -> bool:
        """Open and retain a handle on the installed file (identity pin).

        The handle's OWN identity (from its descriptor/handle, never a
        pathname re-stat) must match the recorded installation identity.
        Returns True only then — a handle that disagrees with the journal
        is a substitution and the pin fails closed.
        """
        self._handle = _open_shared_delete(path)
        if self._handle is None:
            return False
        got = _handle_identity(self._handle)
        if got is None or self.installed_identity is None:
            return False
        # fd-based handles (POSIX, and Python-open fallback): both
        # components live in the same stat space — compare FULLY.
        # Raw Win32 handles (fileno == -1): dev spaces differ (stat dev is
        # a hashed volume id, handle dev is the volume serial) — the file
        # index is the shared identity component.
        if getattr(self._handle, "fileno", lambda: -1)() >= 0:
            return got == self.installed_identity
        return got[1] == self.installed_identity[1]

    def release_pin(self) -> None:
        """Close the retained pin handle (identity record stays). Needed
        before a replace-based restore: on Windows even a
        FILE_SHARE_DELETE pin blocks os.replace of the target."""
        if self._handle is not None:
            try:
                self._handle.close()
            except OSError:
                pass
            self._handle = None

    def close(self) -> None:
        self.release_pin()


def fsync_dir(path: str | Path, strict: bool = False) -> None:
    """Sync a directory's entries where the platform supports it.

    POSIX: fsync the directory fd; with strict=True a failure raises
    (durability barriers fail closed). Windows: directory fsync is
    unsupported (documented limit) — contents were fsynced before
    installation, and the atomic replace/link ordering keeps history
    commit last.
    """
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:
        if strict:
            raise
    finally:
        os.close(fd)


def _handle_identity(handle):
    """(dev, ino) of an open handle itself: fd-based where available,
    GetFileInformationByHandle on Windows for raw handles."""
    import os as _os
    try:
        fd = handle.fileno()
    except Exception:
        fd = -1
    if fd is not None and fd >= 0:
        try:
            st = _os.fstat(fd)
            return (st.st_dev, st.st_ino)
        except OSError:
            return None
    if _os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _BY_HANDLE_FILE_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("dwFileAttributes", wintypes.DWORD),
                    ("ftCreationTime", wintypes.FILETIME),
                    ("ftLastAccessTime", wintypes.FILETIME),
                    ("ftLastWriteTime", wintypes.FILETIME),
                    ("dwVolumeSerialNumber", wintypes.DWORD),
                    ("nFileSizeHigh", wintypes.DWORD),
                    ("nFileSizeLow", wintypes.DWORD),
                    ("nNumberOfLinks", wintypes.DWORD),
                    ("nFileIndexHigh", wintypes.DWORD),
                    ("nFileIndexLow", wintypes.DWORD),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            info = _BY_HANDLE_FILE_INFORMATION()
            h = getattr(handle, "_h", None)
            if h is None:
                return None
            ok = k32.GetFileInformationByHandle(
                wintypes.HANDLE(h), ctypes.byref(info))
            if not ok:
                return None
            ino = (info.nFileIndexHigh << 32) | info.nFileIndexLow
            return (info.dwVolumeSerialNumber, ino)
        except Exception:
            return None
    return None


def _open_shared_delete(path):
    """Open `path` read-only sharing delete (Windows) so the pin never
    blocks replace/unlink. Returns a file object or None."""
    import os as _os
    if _os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileW.restype = wintypes.HANDLE
            k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
                                        wintypes.DWORD, wintypes.LPVOID,
                                        wintypes.DWORD, wintypes.DWORD,
                                        wintypes.HANDLE]
            GENERIC_READ = 0x80000000
            SHARE = 0x1 | 0x2 | 0x4          # READ|WRITE|DELETE
            OPEN_EXISTING = 3
            h = k32.CreateFileW(str(path), GENERIC_READ, SHARE, None,
                                OPEN_EXISTING, 0, None)
            if h and h != wintypes.HANDLE(-1).value:
                return _SharedDeleteHandle(h)
        except Exception:
            pass
    # POSIX fallback: non-following, NONBLOCKING descriptor open (never a
    # blocking following open — a FIFO at the pathname must fail promptly,
    # and regular type is verified from the descriptor). Wrapped without
    # buffering so fileno() identity derivation stays exact.
    try:
        _fl = _os.O_RDONLY
        if hasattr(_os, "O_NOFOLLOW"):
            _fl |= _os.O_NOFOLLOW
        if hasattr(_os, "O_NONBLOCK"):
            _fl |= _os.O_NONBLOCK
        _fd = _os.open(path, _fl)
    except OSError:
        return None
    try:
        import stat as _stat_p
        if not _stat_p.S_ISREG(_os.fstat(_fd).st_mode):
            _os.close(_fd)
            return None
        return _os.fdopen(_fd, "rb", buffering=0)
    except Exception:
        try:
            _os.close(_fd)
        except OSError:
            pass
        return None


class _SharedDeleteHandle:
    """Minimal file-object wrapper around a Win32 handle opened with
    FILE_SHARE_DELETE (used only as an identity pin; never read)."""

    def __init__(self, handle):
        self._h = handle

    def close(self):
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CloseHandle(ctypes.c_void_p(self._h))

    def fileno(self):
        return -1


def install_shared(src: str | Path, dest: str | Path, roots: list[Path],
                   expected_canonical: str | None = None,
                   journal: InstallJournal | None = None,
                   expected_src_identity: tuple | None = None):
    """Install `src` at shared `dest` (replace semantics) and return
    (installed_path, verified_identity) where identity is captured from the
    temp file's open descriptor BEFORE the replace and verified after —
    so rollback binds to the file THIS transaction installed, never to
    whatever a later pathname stat happens to find. Fails closed if the
    identity cannot be established or verified.

    SOURCE BINDING: when ``expected_src_identity`` is given (the owned
    installation identity from publish_no_replace), the source is copied
    through a non-following descriptor verified against that identity —
    a substituted owned pathname can never supply the shared bytes."""
    src, dest = Path(src), Path(dest)
    if not src.is_file():
        raise FileNotFoundError(f"artifact missing: {src}")
    # Canonical destination binding from the LEXICAL intended destination:
    # parent resolved (plan dirs are validated), leaf taken verbatim. A
    # pre-existing symlink AT the leaf therefore cannot launder itself into
    # the canonical key — every revalidation must reproduce this identity
    # and the resolved leaf must still be the intended name.
    _intended_leaf = Path(dest).name
    _canon = expected_canonical if expected_canonical is not None else lexical_canonical(dest)

    def _bind(d: Path) -> Path:
        d = assert_contained(d, roots)
        if any(part.lower() == ".jobs" for part in d.parts):
            raise ValueError(f"refusing to publish into the job-owned namespace: {d}")
        if lexical_canonical(d) != _canon:
            raise ValueError("shared destination drifted from its locked canonical identity")
        if d.name != _intended_leaf:
            raise ValueError(f"shared destination leaf drifted: {d.name} != {_intended_leaf}")
        return d

    dest = _bind(dest)
    ensure_dir_durable(dest.parent)   # durable ancestor chain before any claim
    dest = _bind(dest)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    created = False
    tmp_identity = None
    _fd = None
    try:
        _fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        created = True
        _st = os.fstat(_fd)
        tmp_identity = (_st.st_dev, _st.st_ino) if _st.st_ino else None
        if tmp_identity is None:
            raise ValueError("shared temporary file has no usable identity")
        from contextlib import ExitStack as _ES
        with _ES() as _stk:
            fh = _stk.enter_context(os.fdopen(_fd, "wb"))
            _fd = None                       # fh owns the descriptor now
            if expected_src_identity is not None:
                _sflags = os.O_RDONLY
                if hasattr(os, "O_NOFOLLOW"):
                    _sflags |= os.O_NOFOLLOW
                if hasattr(os, "O_NONBLOCK"):
                    _sflags |= os.O_NONBLOCK
                _sfd = os.open(src, _sflags)
                try:
                    import stat as _stats
                    _sst = os.fstat(_sfd)
                    if not _stats.S_ISREG(_sst.st_mode) or not _sst.st_ino \
                            or _sst.st_nlink != 1 \
                            or (_sst.st_dev, _sst.st_ino) != tuple(expected_src_identity):
                        raise ValueError("shared source identity mismatch")
                    if is_symlink_entry(src) \
                            or lstat_identity(src) != (_sst.st_dev, _sst.st_ino):
                        raise ValueError("shared source pathname binding changed")
                    _sdup = os.dup(_sfd)
                    try:
                        _sfh = os.fdopen(_sdup, "rb")
                    except Exception:
                        os.close(_sdup)
                        raise
                    _scopied = 0
                    with _sfh:
                        while True:
                            _schunk = _sfh.read(65536)
                            if not _schunk:
                                break
                            _scopied += len(_schunk)
                            fh.write(_schunk)
                    # POST-COPY STABILITY: copied byte count must equal the
                    # pre-copy descriptor size, and the descriptor must
                    # still describe the same file (identity, size,
                    # mtime_ns/ctime_ns, exclusive link) with the pathname
                    # still bound to it — an in-place truncation/rewrite
                    # during copying can never install inconsistent bytes.
                    _sst2 = os.fstat(_sfd)
                    if _scopied != _sst.st_size \
                            or (_sst2.st_dev, _sst2.st_ino) != (_sst.st_dev, _sst.st_ino) \
                            or _sst2.st_size != _sst.st_size or _sst2.st_nlink != 1 \
                            or getattr(_sst2, "st_mtime_ns", None) != getattr(_sst, "st_mtime_ns", None) \
                            or getattr(_sst2, "st_ctime_ns", None) != getattr(_sst, "st_ctime_ns", None) \
                            or is_symlink_entry(src) \
                            or lstat_identity(src) != (_sst.st_dev, _sst.st_ino):
                        raise ValueError("shared source changed during copy")
                finally:
                    os.close(_sfd)
            else:
                with src.open("rb") as sfh:
                    shutil.copyfileobj(sfh, fh)
            fh.flush()
            os.fsync(fh.fileno())
        dest = _bind(dest)
        if is_symlink_entry(tmp) or lstat_identity(tmp) != tmp_identity:
            raise ValueError("temporary artifact identity changed during copy")
        # MUTATION ARMING: journal pre-armed BEFORE the replace call; an
        # exceptional exit reconciles by identity (landed -> recorded
        # before propagating; provably not landed -> disarmed).
        if journal is not None:
            journal.installed_path = dest
            journal.installed_identity = tmp_identity
            journal.canonical = _canonical_dest(dest)
        try:
            os.replace(tmp, dest)
        except BaseException:
            # TRI-STATE reconciliation: landed (identity == temp) -> journal
            # stays (recorded before propagating); provably not landed
            # (destination is a DIFFERENT verifiable identity, or temp still
            # present at its own path) -> disarm; INCONCLUSIVE probe
            # (lstat unavailable/transient) -> journal RETAINED (uncertain
            # outcome surfaces as incomplete rollback, never silently
            # discarded).
            try:
                _ds = os.lstat(dest)
                _dident = (_ds.st_dev, _ds.st_ino) if _ds.st_ino else None
            except OSError:
                _dident = None
            if _dident is not None and _dident == tmp_identity \
                    and not is_symlink_entry(dest):
                pass    # landed: journal already records it
            elif _dident is not None:
                if journal is not None:
                    journal.installed_path = None
                    journal.installed_identity = None
                    journal.canonical = None
            else:
                try:
                    _ts = os.lstat(tmp)
                    _tident = (_ts.st_dev, _ts.st_ino) if _ts.st_ino else None
                except OSError:
                    _tident = None
                if _tident == tmp_identity and journal is not None:
                    # Temp provably still ours at its own path: replace did
                    # not land. Otherwise retain the journal (inconclusive).
                    journal.installed_path = None
                    journal.installed_identity = None
                    journal.canonical = None
            raise
        created = False                      # tmp path consumed by the replace
        # JOURNAL AT THE MUTATION INSTANT: from here on, rollback knows
        # this destination was replaced by us, even if verification fails.
        # PIN POLICY for shared installs (best-effort): the journal pins
        # the installed file with a delete-sharing handle where the
        # platform supports it, so the inode cannot be recycled while the
        # transaction is open. Two documented limits: (1) the pin is
        # RELEASED immediately before any replace-based restore (on
        # Windows even a delete-sharing pin blocks os.replace of the
        # target) — identity is then revalidated inside restore under the
        # canonical lock; (2) when pinning fails (identity mismatch or
        # platform refusal), installation still succeeds and safety rests
        # on canonical locks + fd-derived identity + canonical binding.
        # OWNED installs, by contrast, pin mandatorily (unlink-only
        # rollback never needs a replace).
        if journal is not None:
            journal.installed_path = dest
            journal.installed_identity = tmp_identity
            journal.canonical = _canonical_dest(dest)
            try:
                journal.pin(dest)
            except Exception:
                pass
        installed_identity = lstat_identity(dest)
        if installed_identity != tmp_identity:
            raise ValueError("installed shared artifact identity mismatch")
        fsync_dir(dest.parent, strict=True)              # directory entry durable before history commit
        return dest, tmp_identity
    finally:
        if _fd is not None:
            try:
                os.close(_fd)
            except OSError:
                pass
        if created and tmp_identity is not None and lstat_identity(tmp) == tmp_identity:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def publish_shared(src: str | Path, dest: str | Path, roots: list[Path],
                   return_identity: bool = False, expected_canonical: str | None = None,
                   journal: InstallJournal | None = None,
                   expected_src_identity: tuple | None = None):
    """Publish an operator-facing shared file under the canonical
    destination lock. Every writer of a shared name goes through here so
    transactions on the same destination serialize across jobs/actors."""
    _canon = expected_canonical if expected_canonical is not None else lexical_canonical(dest)
    with shared_dest_lock(dest, canonical_key=_canon):
        if return_identity:
            return install_shared(src, dest, roots, _canon, journal, expected_src_identity)
        installed, _ident = install_shared(src, dest, roots, _canon, journal, expected_src_identity)
        return installed


def publish_no_replace(src: str | Path, dest: str | Path,
                       plan_roots: list[Path], owned_dir: str | Path,
                       return_identity: bool = False,
                       journal: InstallJournal | None = None):
    """Publish to a job-owned destination WITHOUT clobbering an existing file.

    Atomic no-replace installation: copy to an exclusive temp sibling, then
    claim the final name with os.link (fails atomically if dest exists —
    POSIX and modern Windows both support hard links within a volume). If
    linking is unavailable on the filesystem, fail closed with OSError
    rather than falling back to a clobbering replace. Ownership (plan +
    own-dir) is revalidated before the claim and the installed file's
    identity is verified after.
    """
    resolved = assert_owned(dest, plan_roots, owned_dir)
    if resolved.exists():
        raise FileExistsError(f"refusing to overwrite existing owned artifact: {resolved}")
    src = Path(src)
    if not src.is_file():
        raise FileNotFoundError(f"artifact missing: {src}")
    ensure_dir_durable(resolved.parent)   # creation + ancestor barriers (no preliminary mkdir)
    resolved = assert_owned(resolved, plan_roots, owned_dir)
    if resolved.exists():
        raise FileExistsError(f"refusing to overwrite existing owned artifact: {resolved}")
    tmp = resolved.with_name(f".{resolved.name}.{uuid.uuid4().hex[:8]}.tmp")
    created = False
    tmp_identity = None
    installed_identity = None
    _claimed = False
    _succeeded = False
    _protocol_ok = False
    _hold = None
    _fd = None
    _primary_exc = None
    try:
        try:
            _fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            created = True
            # Identity captured from the open descriptor BEFORE copying, so a
            # later failure cannot leave tmp_identity unbound.
            _st = os.fstat(_fd)
            tmp_identity = (_st.st_dev, _st.st_ino) if _st.st_ino else None
            if tmp_identity is None:
                raise ValueError("installed temporary file has no usable identity")
            _dup_fd = os.dup(_fd)
            try:
                _hold = os.fdopen(_dup_fd, "rb")   # held open: inode cannot be recycled mid-transaction
            except Exception:
                try:
                    os.close(_dup_fd)
                except OSError:
                    pass
                raise
            from contextlib import ExitStack as _ES2
            with _ES2() as _stk2:
                fh = _stk2.enter_context(os.fdopen(_fd, "wb"))
                _fd = None                       # fh owns the descriptor now
                with src.open("rb") as sfh:
                    shutil.copyfileobj(sfh, fh)
                    fh.flush()
                    os.fsync(fh.fileno())
            # Revalidate BOTH boundaries against the CURRENT parent chain right
            # before claiming the final name — a redirect during the copy must
            # be caught here, with nothing yet written to the bad location.
            resolved = assert_owned(resolved, plan_roots, owned_dir)
            if resolved.exists():
                raise FileExistsError(f"refusing to overwrite existing owned artifact: {resolved}")
            if is_symlink_entry(tmp) or lstat_identity(tmp) != tmp_identity:
                raise ValueError("temporary artifact identity changed during copy")
            # Claim the final name atomically: link() fails if dest appeared.
            # MUTATION ARMING: pre-arm claim + journal BEFORE the link call;
            # an exceptional exit reconciles by identity (landed claim
            # stays tracked for rollback; provable non-landing disarms).
            _claimed = True
            if journal is not None:
                journal.installed_path = resolved
                journal.installed_identity = tmp_identity
                journal.canonical = _canonical_dest(resolved)
            try:
                os.link(tmp, resolved)
            except FileExistsError:
                _claimed = False
                if journal is not None:
                    journal.installed_path = None
                    journal.installed_identity = None
                    journal.canonical = None
                raise
            except OSError as exc:
                # LINK-SPECIFIC TRI-STATE: a successful os.link LEAVES the
                # temp pathname intact, so temp existence proves NOTHING
                # about non-installation. Landed (dest identity == temp)
                # -> claim stays armed + journaled. Provably not landed
                # (dest is a DIFFERENT verifiable identity — e.g. a foreign
                # collision) -> disarm. INCONCLUSIVE dest probe -> claim +
                # journal RETAINED: the finally path identity-bound-cleans
                # OUR claim; a substitute is never deleted, and no
                # unjournaled destination can survive.
                try:
                    _ds = os.lstat(resolved)
                    _dident = (_ds.st_dev, _ds.st_ino) if _ds.st_ino else None
                except OSError:
                    _dident = None
                if _dident is not None and _dident == tmp_identity \
                        and not is_symlink_entry(resolved):
                    raise OSError(f"atomic no-replace claim unavailable: {exc}") from exc
                if _dident is not None:
                    _claimed = False
                    if journal is not None:
                        journal.installed_path = None
                        journal.installed_identity = None
                        journal.canonical = None
                # else: inconclusive — _claimed stays True, journal stays
                # armed; finally cleanup is identity-bound.
                raise OSError(f"atomic no-replace claim unavailable: {exc}") from exc
            # Journal at the mutation instant, before fallible verification.
            if journal is not None:
                journal.installed_path = resolved
                journal.installed_identity = tmp_identity
                journal.canonical = _canonical_dest(resolved)
                if not journal.pin(resolved):
                    # Identity pin could not be established: fail closed. Our
                    # linked file is removed ONLY because its identity still
                    # matches the fd-derived one we just installed, and the
                    # journal transitions to cleaned so callers never retry.
                    if lstat_identity(resolved) == tmp_identity:
                        try:
                            resolved.unlink(missing_ok=True)
                            fsync_dir(resolved.parent, strict=True)
                            journal.cleaned = True
                        except OSError:
                            pass
                    raise ValueError("could not pin installed owned artifact identity")
            installed_identity = lstat_identity(resolved)
            if installed_identity != tmp_identity:
                # Post-install verification failed: the destination is NOT the
                # file we wrote. Never unlink it — it may be someone else's.
                # (Our temp link remains for finally-cleanup; dest untouched.)
                raise ValueError("installed owned artifact identity mismatch")
            fsync_dir(resolved.parent, strict=True)          # link entry durable before callers commit history
            _protocol_ok = True    # try block completed; finally must NOT clean up
            # NOTE: _succeeded is set only at the very END of the finally block,
            # after temp cleanup and final verification. Until then the claim
            # rollback stays armed for failures in those steps.
        except BaseException as _local_primary:
            _primary_exc = _local_primary
            raise
    finally:
        if _fd is not None:
            try:
                os.close(_fd)
            except OSError:
                pass
        # Post-link failure cleanup (consolidated): whenever this invocation
        # claimed the destination but the try-block protocol did not
        # complete (_protocol_ok), remove OUR claimed file — identity-checked
        # — regardless of whether a caller journal exists. A supplied
        # journal is marked cleaned so caller rollback never retries it.
        # The original exception is preserved; cleanup never masks it.
        if _claimed and not _protocol_ok and tmp_identity is not None:
            try:
                if lstat_identity(resolved) == tmp_identity \
                        and not is_symlink_entry(resolved):
                    resolved.unlink(missing_ok=True)
                    fsync_dir(resolved.parent, strict=True)
                    if journal is not None:
                        journal.cleaned = True
            except OSError:
                pass
        # Only ever unlink a temp THIS invocation created AND whose identity
        # still matches the fd-derived one. On O_EXCL collision created
        # stays False; on identity substitution the foreign file survives.
        if _hold is not None:
            try:
                _hold.close()
            except OSError:
                pass
        if created and tmp_identity is not None:
            _cleanup_err = None
            # LOCAL primary tracking: only THIS invocation's failure counts
            # (an unrelated caller except-block must never suppress a
            # cleanup-first failure).
            _primary_active = _primary_exc is not None
            try:
                if lstat_identity(tmp) == tmp_identity and not is_symlink_entry(tmp):
                    tmp.unlink(missing_ok=True)   # temp link (or sole copy); dest keeps its own link
                    fsync_dir(resolved.parent, strict=True)   # final namespace mutation durable
            except OSError as _ce:
                _cleanup_err = _ce
                # Temp-link removal is part of the installation protocol:
                # an exclusive owned artifact must not silently retain a
                # second writable alias. Roll our own linked file back
                # (identity-checked) and fail closed — driven by INTERNAL
                # claim state, so this holds with or without a journal.
                # PRIMARY-EXCEPTION RULE: when an earlier failure is
                # already propagating, cleanup failures are attached as
                # context and NEVER replace it (bare raise below re-raises
                # the in-flight exception). When cleanup itself is the
                # first failure, it propagates normally.
                if _claimed and lstat_identity(resolved) == tmp_identity \
                        and not (journal is not None and journal.cleaned):
                    try:
                        resolved.unlink(missing_ok=True)
                        fsync_dir(resolved.parent, strict=True)
                        if journal is not None:
                            journal.cleaned = True
                    except OSError as _ce2:
                        _cleanup_err = _ce2
                if _primary_active:
                    if journal is not None:
                        journal.cleanup_error = _cleanup_err
                    # swallow: the finally block's bare-raise path (via
                    # _cleanup_err handling at function exit) must NOT
                    # fire — fall through to the normal exit propagation.
                    _cleanup_err = None
                else:
                    raise _cleanup_err from _ce
        # Exclusive-ownership verification: part of the installation
        # protocol, run while the claim rollback is still armed, and ONLY
        # when the try-block protocol completed (_protocol_ok) — on failure
        # paths the consolidated cleanup above already handled the claim
        # and re-running verification would mask the primary exception.
        # Requires the destination's NON-FOLLOWING identity to still equal
        # the descriptor-derived identity AND exactly one link: a substituted
        # single-link file fails here. On ANY failure here, the claim is
        # cleaned up identity-bound (substitutes never deleted) before the
        # error propagates.
        if _protocol_ok and _claimed and created and tmp_identity is not None:
            try:
                if is_symlink_entry(resolved) or lstat_identity(resolved) != tmp_identity:
                    raise ValueError("installed owned artifact identity mismatch")
                try:
                    _fst = resolved.stat()
                except OSError as _e:
                    raise ValueError("installed owned artifact unverifiable") from _e
                if _fst.st_nlink != 1:
                    raise ValueError("installed owned artifact is not exclusively owned")
            except BaseException:
                if lstat_identity(resolved) == tmp_identity \
                        and not is_symlink_entry(resolved) \
                        and not (journal is not None and journal.cleaned):
                    try:
                        resolved.unlink(missing_ok=True)
                        fsync_dir(resolved.parent, strict=True)
                        if journal is not None:
                            journal.cleaned = True
                    except OSError:
                        pass
                raise
        _succeeded = True
    if return_identity:
        return resolved, installed_identity
    return resolved


def file_identity(path: str | Path):
    """(dev, ino) identity of a file, or None if unavailable/missing OR the
    filesystem reports no usable file index (ino == 0). Zero-ino identities
    are never valid for authorization decisions."""
    try:
        st = Path(path).stat()
    except OSError:
        return None
    if not st.st_ino:
        return None
    return (st.st_dev, st.st_ino)


def same_file(a: str | Path, b: str | Path) -> bool:
    """True iff both paths exist and name the same file (hard links included).
    Fails closed (False if identity cannot be established for either)."""
    try:
        return Path(a).samefile(b)
    except (OSError, ValueError):
        return False


def remove_owned(path: str | Path, plan_roots: list[Path], owned_dir: str | Path,
                 expected_identity=None) -> None:
    """Unlink a job-owned file only after revalidating BOTH boundaries on the
    CURRENT resolved path. Raises ValueError if it no longer qualifies.

    With expected_identity, the file must still BE the file recorded at
    publication: a destination swapped for another file (even inside the
    owned dir) is refused, never deleted. The identity is checked on the
    ENTRY ITSELF (lstat on the lexical path, before any resolution):
    a symlink entry is refused outright, never followed to its target."""
    if is_symlink_entry(path):
        raise ValueError(f"refusing to remove through a redirect entry: {path}")
    resolved = assert_owned(path, plan_roots, owned_dir)
    # Identity is MANDATORY for transactional cleanup: an absent or
    # unverifiable expected identity refuses deletion (fail closed).
    if expected_identity is None:
        raise ValueError("refusing to remove without a recorded file identity")
    _cur = lstat_identity(resolved)
    if _cur is None or _cur != expected_identity:
        raise ValueError(f"refusing to remove a different file than recorded: {resolved}")
    resolved.unlink(missing_ok=True)
    fsync_dir(resolved.parent, strict=True)


def restore_shared(dest: str | Path, roots: list[Path], prior: bytes | None,
                   expected_identity=None, expected_canonical: str | None = None) -> None:
    """Restore a shared destination's prior bytes (or absence) under
    containment + reserved-namespace revalidation, exclusive temp creation.
    Raises on any violation/failure — rollback callers surface it.

    With expected_identity, the current destination must still BE the file
    this transaction installed; a substituted file is refused, never
    overwritten or unlinked."""
    resolved = assert_contained(dest, roots)
    if any(part.lower() == ".jobs" for part in resolved.parts):
        raise ValueError(f"refusing to restore into the job-owned namespace: {resolved}")
    if expected_canonical is not None and lexical_canonical(resolved) != expected_canonical:
        raise ValueError("shared destination drifted from its locked canonical identity")
    if expected_identity is None:
        raise ValueError("refusing to restore without a recorded installed identity")
    _cur = lstat_identity(resolved)
    if _cur is None or _cur != expected_identity:
        raise ValueError(f"refusing to restore over a substituted file: {resolved}")
    if prior is None:
        resolved.unlink(missing_ok=True)
        fsync_dir(resolved.parent, strict=True)
        return
    ensure_dir_durable(resolved.parent)
    resolved = assert_contained(resolved, roots)
    if any(part.lower() == ".jobs" for part in resolved.parts):
        raise ValueError(f"refusing to restore into the job-owned namespace: {resolved}")
    tmp = resolved.with_name(f".{resolved.name}.{uuid.uuid4().hex[:8]}.restore.tmp")
    created = False
    tmp_identity = None
    _fd = None
    try:
        _fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        created = True
        _st = os.fstat(_fd)
        tmp_identity = (_st.st_dev, _st.st_ino) if _st.st_ino else None
        if tmp_identity is None:
            raise ValueError("restore temporary file has no usable identity")
        from contextlib import ExitStack as _ES3
        with _ES3() as _stk3:
            fh = _stk3.enter_context(os.fdopen(_fd, "wb"))
            _fd = None
            fh.write(prior)
            fh.flush()
            os.fsync(fh.fileno())
        resolved = assert_contained(resolved, roots)
        if any(part.lower() == ".jobs" for part in resolved.parts):
            raise ValueError(f"refusing to restore into the job-owned namespace: {resolved}")
        if expected_canonical is not None and lexical_canonical(resolved) != expected_canonical:
            raise ValueError("shared destination drifted from its locked canonical identity")
        _cur = lstat_identity(resolved)
        if _cur is None or _cur != expected_identity:
            raise ValueError(f"refusing to restore over a substituted file: {resolved}")
        if is_symlink_entry(tmp) or lstat_identity(tmp) != tmp_identity:
            raise ValueError("restoration temporary identity changed during staging")
        os.replace(tmp, resolved)
        created = False
        fsync_dir(resolved.parent, strict=True)
        if lstat_identity(resolved) != tmp_identity:
            raise ValueError("restored shared artifact identity mismatch")
    finally:
        if _fd is not None:
            try:
                os.close(_fd)
            except OSError:
                pass
        if created and tmp_identity is not None and lstat_identity(tmp) == tmp_identity:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def snapshot_shared(dest: str | Path, roots: list[Path],
                    expected_canonical: str | None = None) -> bytes | None:
    """Read a shared destination's current bytes under its canonical lock,
    after full validation (containment, reserved namespace, canonical
    identity, intended leaf). The ONLY sanctioned way to snapshot shared
    bytes for rollback: no read ever happens before validation, and the
    lock is held by the caller across snapshot→publish→rollback.
    Returns prior bytes, or None when absent."""
    resolved = assert_contained(dest, roots)
    if any(part.lower() == ".jobs" for part in resolved.parts):
        raise ValueError(f"refusing to read into the job-owned namespace: {resolved}")
    if expected_canonical is not None and lexical_canonical(resolved) != expected_canonical:
        raise ValueError("shared destination drifted from its locked canonical identity")
    if resolved.name != Path(dest).name:
        raise ValueError(f"shared destination leaf drifted: {resolved.name}")
    # Distinguish confirmed absence from an existing NON-REGULAR entry:
    # a directory/symlink/fifo at the destination is not "absent" — reject
    # it before any mutation so rollback never unlinks a foreign entry
    # believing it was restoring absence.
    try:
        _lst = os.lstat(resolved)
    except FileNotFoundError:
        return None
    except OSError as _e:
        raise ValueError(f"shared destination unverifiable: {resolved}") from _e
    import stat as _stat
    if not _stat.S_ISREG(_lst.st_mode) or not _lst.st_ino:
        raise ValueError(f"refusing to snapshot a non-regular shared destination: {resolved}")
    # DESCRIPTOR-BOUND READ: open once (non-following, nonblocking where
    # supported), verify identity/regular/metadata-stability through that
    # descriptor, read fully, then confirm the pathname still names that
    # exact descriptor. A replacement between lstat and open, a redirect
    # leaf, a blocking special file, or an in-place rewrite during the
    # read can never supply the rollback bytes.
    _flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        _flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        _flags |= os.O_NONBLOCK
    _fd = os.open(resolved, _flags)
    try:
        _st = os.fstat(_fd)
        if not _stat.S_ISREG(_st.st_mode) or not _st.st_ino:
            raise ValueError(f"refusing to snapshot a non-regular shared destination: {resolved}")
        if (_st.st_dev, _st.st_ino) != (_lst.st_dev, _lst.st_ino):
            raise ValueError(f"shared destination changed before snapshot: {resolved}")
        _dup = os.dup(_fd)
        try:
            _fh = os.fdopen(_dup, "rb")
        except Exception:
            os.close(_dup)
            raise
        _chunks = []
        _total = 0
        with _fh:
            while True:
                _chunk = _fh.read(65536)
                if not _chunk:
                    break
                _chunks.append(_chunk)
                _total += len(_chunk)
        _st2 = os.fstat(_fd)
        if (_st2.st_dev, _st2.st_ino) != (_st.st_dev, _st.st_ino) \
                or _st2.st_size != _st.st_size or _total != _st.st_size \
                or getattr(_st2, "st_mtime_ns", None) != getattr(_st, "st_mtime_ns", None) \
                or getattr(_st2, "st_ctime_ns", None) != getattr(_st, "st_ctime_ns", None):
            raise ValueError(f"shared destination changed during snapshot: {resolved}")
        if is_symlink_entry(resolved) or lstat_identity(resolved) != (_st.st_dev, _st.st_ino):
            raise ValueError(f"shared destination changed during snapshot: {resolved}")
        return b"".join(_chunks)
    finally:
        os.close(_fd)


def publish(src: str | Path, dest: str | Path,
            roots: list[Path] | None = None, _owned_dir: Path | None = None) -> Path:
    """Copy ``src`` to ``dest`` atomically: a reader sees the old file or the new one.

    Artifacts are built in a private staging folder and only published once the run
    is accepted, so the destination folder must never hold a half-written file.
    Copying to a sibling temp name and ``os.replace``-ing it in is atomic on both
    NTFS and POSIX (same directory => same filesystem).

    When ``roots`` is given, the resolved destination (and, after creating
    parents, its resolved parent chain) must stay inside them — a symlinked
    previews/ or fluent/ dir that redirects outside the plan is rejected
    before anything is written there.
    """
    src, dest = Path(src), Path(dest)
    if not src.is_file():
        raise FileNotFoundError(f"artifact missing: {src}")

    def _validate(d: Path) -> Path:
        """Both boundaries, every time: plan containment always; ownership
        when an owned dir was supplied; reserved-namespace rejection for
        shared writes. Called pre-mkdir, post-mkdir, and pre-replace so a
        parent redirected at any stage is caught BEFORE bytes are written."""
        d = assert_contained(d, roots) if roots is not None else d
        if _owned_dir is not None:
            if not d.is_relative_to(_owned_dir):
                raise ValueError(f"refusing to publish outside the job's own directory: {d}")
        elif any(part.lower() == ".jobs" for part in d.parts):
            raise ValueError(f"refusing to publish into the job-owned namespace: {d}")
        return d

    if roots is not None:
        dest = _validate(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if roots is not None:
        dest = _validate(dest)               # parent chain may have redirected
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    created = False
    _fd = None
    tmp_identity = None
    try:
        # Exclusive creation: a pre-planted temp name is never written
        # through AND never unlinked by our cleanup (created flag).
        _fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        created = True
        _st = os.fstat(_fd)
        tmp_identity = (_st.st_dev, _st.st_ino) if _st.st_ino else None
        if tmp_identity is None:
            raise ValueError("temporary file has no usable identity")
        from contextlib import ExitStack as _ES4
        with _ES4() as _stk4:
            fh = _stk4.enter_context(os.fdopen(_fd, "wb"))
            _fd = None                       # fh owns the descriptor now
            with src.open("rb") as sfh:
                shutil.copyfileobj(sfh, fh)
                fh.flush()
                os.fsync(fh.fileno())
        if is_symlink_entry(tmp) or lstat_identity(tmp) != tmp_identity:
            raise ValueError("temporary artifact identity changed during copy")
        if roots is not None:
            _validate(dest)                  # last check before the replace
        os.replace(tmp, dest)
        created = False                      # tmp path now IS dest
        if lstat_identity(dest) != tmp_identity:
            raise ValueError("installed artifact identity mismatch")
        fsync_dir(dest.parent, strict=True)
    finally:
        if _fd is not None:
            try:
                os.close(_fd)
            except OSError:
                pass
        if created and tmp_identity is not None and lstat_identity(tmp) == tmp_identity:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return dest


def stack_directory(root: str | Path, name: str, sweep: str | None = None) -> Path:
    """Anchor the named stack and optional sweep below the selected root."""
    current = _resolved_base(root)
    pieces = [_safe(name)]
    if sweep is not None:
        pieces.extend(("sweeps", _safe(sweep)))
    for piece in pieces:
        current = current / piece
        if current.resolve() != current:
            raise ValueError(f"output folder redirects outside its named path: {current}")
        current.mkdir(exist_ok=True, parents=True)
    return current


@dataclass(frozen=True)
class Plan:
    """Resolved destinations for one run."""

    base: str
    mesh_dir: Path
    fluent_dir: Path
    want_fluent: bool
    labelled: bool = False
    bundle: bool = False

    @property
    def msh(self) -> Path:
        return self.mesh_dir / f"{self.base}.msh"

    @property
    def fluent_msh(self) -> Path:
        return self.fluent_dir / fluent_name(self.base)

    @property
    def journal(self) -> Path:
        return self.fluent_dir / f"{self.base}.jou"

    @property
    def settings(self) -> Path:
        return self.fluent_dir / f"{self.base}_settings.md"


def resolve(payload: dict) -> Plan:
    """Resolve a simulation bundle, or retain the explicit/legacy API layout."""
    block = payload.get("output") or {}
    base = _safe(block.get("base_name") or "airfoil")
    root = Path(block.get("dir") or ".").expanduser().resolve()
    if block.get("layout") == "stack":
        folder = stack_directory(root, block.get("stack_name") or base, block.get("sweep_name"))
        return Plan(base, folder, folder, want_fluent=True, labelled=True, bundle=True)
    if block.get("mesh_dir") or block.get("fluent_dir"):
        mesh = Path(block.get("mesh_dir") or root).expanduser().resolve()
        fluent = Path(block.get("fluent_dir") or (mesh.parent / "fluent")).expanduser().resolve()
    elif block.get("layout") == "standard":
        mesh, fluent = layout(root, "mesh"), layout(root, "fluent")
    else:
        mesh = root
        fluent = root
    mesh.mkdir(parents=True, exist_ok=True)
    if block.get("fluent"):
        fluent.mkdir(parents=True, exist_ok=True)
    return Plan(base=base, mesh_dir=mesh, fluent_dir=fluent,
                want_fluent=bool(block.get("fluent")),
                labelled=bool(block.get("mesh_dir") or block.get("fluent_dir")
                              or block.get("layout") == "standard"))
