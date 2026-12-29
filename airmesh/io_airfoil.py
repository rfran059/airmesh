"""Airfoil coordinate files -> clean, closed, resampled contours.

Handles the shapes real coordinate dumps come in: 2 or 3 columns, comma / space /
tab / semicolon delimiters, non-numeric headers, CRLF, closed or open trailing
edges, and arbitrary coordinate units (everything downstream works in mm).
Repeated leading signs from CAD exports (e.g. ``--1.1211``) are normalized by
sign parity instead of dropping the row.

Convention used everywhere in this package: a contour is a closed loop ordered
TE -> upper surface -> LE -> lower surface -> TE (Selig order), with the leading
edge at x = 0 and the chord along +x after :func:`scale_to_chord`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_NUM = re.compile(r"^([+-]*)(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$")
_COMMENT = re.compile(r"(?:#|//|%)")


@dataclass
class Airfoil:
    """A parsed airfoil contour, in its original units until scaled."""

    name: str
    coords: np.ndarray          # (N, 2), closed loop, TE -> upper -> LE -> lower -> TE
    chord: float                # measured LE..TE distance, original units
    closed_te: bool             # first and last point coincide
    te_gap: float               # distance between the two TE points, original units
    source: Path | None = None
    points_in: int = 0
    # Index of the designated leading-edge knot.  This is not necessarily the
    # minimum-x point: a rounded nose on a pitched/cambered file can project
    # slightly ahead of the imported LE point.
    le_index: int | None = None
    notes: list[str] = field(default_factory=list)

    # ---- derived geometry -------------------------------------------------
    def _leading_index(self) -> int:
        i = self.le_index
        return (int(i) if i is not None and 0 <= int(i) < len(self.coords)
                else int(np.argmin(self.coords[:, 0])))

    @property
    def le(self) -> np.ndarray:
        return self.coords[self._leading_index()]

    def te_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Physical trailing-edge endpoints, not the appended loop closure."""
        if self.closed_te:
            # split() strips the closure duplicate from the lower surface; on a
            # closed loop the two TE endpoints are the first and last stations.
            return self.coords[0], self.coords[-1]
        first, second = self.split()
        return first[0], second[-1]

    @property
    def te_mid(self) -> np.ndarray:
        a, b = self.te_points()
        return 0.5 * (a + b)

    def split(self) -> tuple[np.ndarray, np.ndarray]:
        """(upper, lower) as TE->LE and LE->TE arrays, without a synthetic bridge."""
        upper, lower = self.surfaces()
        if len(lower) > 2 and np.array_equal(lower[-1], upper[0]):
            lower = lower[:-1]
        return upper, lower

    def surfaces(self) -> tuple[np.ndarray, np.ndarray]:
        """(upper, lower) TE->LE and LE->TE including every station as stored."""
        i = self._leading_index()
        return self.coords[: i + 1], self.coords[i:]

    def full_split(self) -> tuple[np.ndarray, np.ndarray]:
        """(upper, lower) with the lower surface ending at the physical TE station.

        ``split()`` strips the closing TE station from the lower surface.  A
        closed loop still has that station as its lower TE endpoint, so put it
        back here; an open/blunt contour keeps the stripped form (its lower
        surface already ends at the physical lower TE).
        """
        upper, lower = self.split()
        if (self.closed_te and len(self.coords) > 2
                and np.array_equal(self.coords[-1], self.coords[0])
                and not np.array_equal(lower[-1], self.coords[-1])):
            lower = np.vstack([lower, self.coords[-1:]])
        return upper, lower

    def scaled_to(self, chord_mm: float) -> "Airfoil":
        """Return a copy with LE at the origin and chord = ``chord_mm`` (mm)."""
        try:
            chord_mm = float(chord_mm)
        except (TypeError, ValueError) as exc:
            raise ValueError("chord_mm must be a finite positive number") from exc
        if not np.isfinite(chord_mm) or chord_mm <= 0:
            raise ValueError("chord_mm must be a finite positive number")
        base = self.chord
        if not isinstance(base, (int, float, np.floating, np.integer)) or not np.isfinite(base) or base <= 0:
            raise ValueError(f"{self.name}: source chord must be finite and positive "
                             f"(got {self.chord!r})")
        k = chord_mm / float(base)
        out = self.coords.copy()
        out[:, 0] -= self.le[0]
        out[:, 1] -= self.le[1]
        out *= k
        return Airfoil(
            name=self.name, coords=out, chord=chord_mm, closed_te=self.closed_te,
            te_gap=self.te_gap * k, source=self.source, points_in=self.points_in,
            le_index=self.le_index, notes=list(self.notes),
        )

    def normalized(self) -> "Airfoil":
        """Canonical copy: LE at (0, 0), TE at (1, 0), unit chord.

        This is the interchange form every downstream stage assumes; any input
        scale (100, 10, 200, inches, mm) collapses to the same geometry.
        """
        te = self.te_mid
        le = self.le
        d = te - le
        k = self.chord
        if not np.isfinite(k) or k <= 0:
            raise ValueError(f"{self.name}: cannot normalise a contour with a "
                             f"degenerate chord ({self.chord!r})")
        out = (self.coords - le) / k
        if abs(d[1]) > 1e-12:                      # rotate the chord onto +x
            ang = -np.arctan2(d[1] / k, d[0] / k)
            c, s = np.cos(ang), np.sin(ang)
            out = np.column_stack([out[:, 0] * c - out[:, 1] * s,
                                   out[:, 0] * s + out[:, 1] * c])
        notes = list(self.notes)
        notes.append("normalized to unit chord (LE 0,0 / TE 1,0)")
        return Airfoil(
            name=self.name, coords=out, chord=1.0, closed_te=self.closed_te,
            te_gap=self.te_gap / k if k else 0.0, source=self.source,
            points_in=self.points_in, le_index=self.le_index, notes=notes,
        )


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------
def _strip_comment(line: str) -> str:
    """Drop a trailing ``#``, ``//`` or ``%`` comment from a coordinate row."""
    return _COMMENT.split(line, 1)[0]


def _numbers(line: str) -> list[float] | None:
    text = _strip_comment(line)
    # Delimiters: any whitespace (tabs included), comma or semicolon.  The old
    # class also listed a literal 't' and backslash, which split data on those
    # characters.
    parts = [p for p in re.split(r"[\s,;]+", text.strip()) if p]
    if len(parts) < 2:
        return None
    vals: list[float] = []
    for p in parts[:3]:
        m = _NUM.match(p)
        if not m:
            return None
        signs, body, exponent = m.group(1), m.group(2), m.group(3) or ""
        # Fortran/CAD exports write D/d exponents (1.5D-3) as well as E/e.
        exponent = exponent.replace("D", "e").replace("d", "e")
        value = float(body + exponent)
        vals.append(-value if signs.count("-") % 2 else value)
    return vals


def _xy_table(arr: np.ndarray) -> np.ndarray | None:
    """Detect an ``(x, upper, lower)`` table and build its Selig loop.

    A tabulated section (one chordwise station per row, e.g. ``x  y_upper
    y_lower``) is not a loop in file order.  The old 3-column rule took the two
    largest-range axes, which on such a table drops the chord axis and leaves
    two ordinate columns.  Recognise it instead: exactly one axis is monotonic
    (the chord axis), the other two vary, keep one sign of separation (upper
    above lower) and have a smaller range than the chord axis.  Returns the
    closed (or blunt, open) Selig loop ``TE -> upper -> LE -> lower -> TE``, or
    ``None`` when the table does not look like an airfoil section.
    """
    n = len(arr)
    if n < 4:
        return None
    axis = None
    for j in range(3):
        column = arr[:, j]
        span = float(np.ptp(column))
        tol = 1e-12 * max(span, 1e-12)
        d = np.diff(column)
        if np.all(d >= -tol) and np.any(d > tol):
            direction = 1
        elif np.all(d <= tol) and np.any(d < -tol):
            direction = -1
        else:
            continue
        if axis is not None:
            return None                 # more than one monotonic column: not a table
        axis = (j, direction)
    if axis is None:
        return None
    j, direction = axis
    table = arr[::-1] if direction < 0 else arr
    x = table[:, j]
    span = float(np.ptp(x))
    if span <= 0 or not np.all(np.isfinite(table)):
        return None
    tol = 1e-12 * span
    a_i, b_i = [c for c in range(3) if c != j]
    a, b = table[:, a_i], table[:, b_i]
    if np.ptp(a) <= tol or np.ptp(b) <= tol:
        return None                     # an ordinate that never varies is not a surface
    sep = a - b
    if not (np.all(sep >= -tol) or np.all(sep <= tol)) or np.all(np.abs(sep) <= tol):
        return None                     # the two columns cross: not an upper/lower pair
    if span < max(float(np.ptp(a)), float(np.ptp(b))):
        return None                     # the chord axis must be the long axis
    upper, lower = (a, b) if np.all(sep >= -tol) else (b, a)
    top = np.column_stack([x[::-1], upper[::-1]])       # TE -> LE
    bottom = np.column_stack([x, lower])                 # LE -> TE
    if np.hypot(*(top[-1] - bottom[0])) <= tol:
        bottom = bottom[1:]                              # shared LE station
    loop = np.vstack([top, bottom])
    if len(loop) < 8:
        return None
    return loop


def read_points(path: str | Path, notes: list[str] | None = None
                ) -> tuple[np.ndarray, int]:
    """Read a coordinate file as an (N, 2) float array plus the raw line count.

    For a uniform 3-column file that is an ``x / upper / lower`` table, one
    Selig loop is built (see :func:`_xy_table`).  Otherwise the two axes with
    the largest ranges are used, and the dropped axis is reported in ``notes``
    when the caller passes a list.  CAD section dumps often use (x, 0, z) or
    (x, y, 0): taking the literal first two columns turns an XZ section into a
    straight line even though it is a valid airfoil.  The constant span/offset
    axis is therefore dropped and the chord axis is ordered first.

    Rows with trailing comments are parsed, D/d exponents are accepted, and
    non-numeric rows are counted and reported through ``notes``.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows: list[list[float]] = []
    skipped = 0
    for line in text.splitlines():
        cleaned = _strip_comment(line).strip()
        if not cleaned:
            continue
        vals = _numbers(cleaned)
        if vals is None:
            skipped += 1
            continue
        rows.append(vals)
    if notes is not None and skipped:
        notes.append(f"skipped {skipped} non-numeric row(s)")
    if len(rows) < 8:
        raise ValueError(f"{path.name}: only {len(rows)} numeric rows — need at least 8")
    widths = {len(r) for r in rows}
    if widths == {3}:
        arr = np.asarray(rows, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{path.name}: coordinate row overflows or is non-finite "
                             "(check for 1e309 / nan values)")
        with np.errstate(over="ignore"):
            ranges = np.ptp(arr, axis=0)
        if not np.all(np.isfinite(ranges)):
            raise ValueError(f"{path.name}: coordinate range overflows; "
                             "cannot select a planar axis")
        max_range = float(ranges.max())
        tol = max(1e-12, max_range * 1e-9)
        usable = [i for i in range(3) if ranges[i] > tol]
        if len(usable) < 2:
            raise ValueError(f"{path.name}: 3-column coordinates are degenerate "
                             f"(fewer than two varying axes)")
        table = _xy_table(arr) if len(usable) == 3 else None
        if table is not None:
            if notes is not None:
                notes.append("3-column (x, upper, lower) table: built one Selig loop")
            pts = table
        else:
            # largest extent first: the chord axis is usually the longest one
            axes = sorted(usable, key=lambda i: ranges[i], reverse=True)[:2]
            pts = arr[:, axes]
            if notes is not None:
                dropped = [i for i in range(3) if i not in axes]
                notes.append(f"3-column input: used columns {axes[0] + 1} and "
                             f"{axes[1] + 1}, dropped column {dropped[0] + 1}")
    else:
        # uniform 2-column files, and mixed-width legacy input
        pts = np.asarray([r[:2] for r in rows], dtype=float)
    if not np.all(np.isfinite(pts)):
        raise ValueError(f"{path.name}: coordinate row overflows or is non-finite "
                         "(check for 1e309 / nan values)")
    # strip consecutive duplicates (they break arc-length resampling)
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.hypot(*np.diff(pts, axis=0).T) > 1e-12
    return pts[keep], len(rows)


def load(path: str | Path, name: str | None = None) -> Airfoil:
    """Parse one coordinate file into an :class:`Airfoil` (unscaled)."""
    path = Path(path)
    notes: list[str] = []
    pts, n_in = read_points(path, notes=notes)

    # orient: TE -> upper -> LE -> lower. Work on x-extent-normalised coords.
    xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())
    if xmax - xmin <= 0:
        raise ValueError(f"{path.name}: zero chord (all x equal)")
    closed = float(np.hypot(*(pts[0] - pts[-1]))) <= 1e-6 * (xmax - xmin)

    appended = False
    if not closed:
        # append the mirrored start so the loop is closed; gap is reported
        notes.append("open contour: closed by appending the start point")
        pts = np.vstack([pts, pts[0]])
        appended = True

    # A contour may start at the leading edge (XFLR5 exports do): rotate so the
    # loop starts and ends at the trailing edge.  In every case the join of the
    # two surfaces is required to sit at the chordwise extreme — the point
    # farthest from the nose.  A join anywhere else is not a trailing edge, and
    # accepting it gave a short chord and a wrong te_mid.
    le_i = int(np.argmin(pts[:, 0]))
    if le_i == 0:
        span = np.linalg.norm(pts - pts[0], axis=1)
        te_i = int(np.argmax(span[:-1]))
        pts = np.vstack([pts[te_i:-1], pts[: te_i + 1]])
        notes.append("contour started at the leading edge: rotated to start at the TE")
        le_i = int(np.argmin(pts[:, 0]))
        closed, appended = True, False  # the rotation now ends at the same TE knot
    else:
        span = np.linalg.norm(pts - pts[le_i], axis=1)
        far = float(span[:-1].max())
        tol = 1e-7 * max(far, xmax - xmin, 1e-12)
        # a blunt TE has its two corners adjacent in the loop (the join and the
        # station before it): either one may be the farthest point from the nose
        if max(float(span[0]), float(span[-2])) < far - tol:
            if appended:
                raise ValueError(
                    f"{path.name}: the open contour's endpoints are not at the trailing "
                    "edge (neither is the chordwise extreme from the leading edge); "
                    "reorder the file as TE -> one surface -> LE -> other surface -> TE")
            te_i = int(np.argmax(span[:-1]))
            pts = np.vstack([pts[te_i:-1], pts[: te_i + 1]])
            notes.append("the join was not at a chordwise extreme: rotated the loop to "
                         "start at the trailing edge")
            le_i = int(np.argmin(pts[:, 0]))

    # require the join at the chordwise extreme (the TE) after any rotation
    span = np.linalg.norm(pts - pts[le_i], axis=1)
    far = float(span[:-1].max())
    if max(float(span[0]), float(span[-2])) < far - 1e-7 * max(far, 1e-12):
        raise ValueError(
            f"{path.name}: could not place the trailing edge at the chordwise extreme "
            "(the loop's join is neither the nose nor the farthest point from it)")

    # the two TE points: first and last. `gap` is measured on the contour AS
    # READ (before any closure-append above): for an open file that is the
    # true endpoint distance, so a blunt TE reports its physical gap. The
    # same pair defines the chord, even when the outline has a closing edge.
    raw_pair = (pts[0], pts[-2]) if appended else (pts[0], pts[-1])
    gap = float(np.hypot(*(raw_pair[0] - raw_pair[1])))
    # A closed loop can still carry a blunt trailing-edge face: the file closes
    # back onto one TE corner with the face as the closing edge
    # (TE_u ... TE_l, TE_u).  First == last then says "sharp", wrongly.  Measure
    # the edge between the closure point and the station adjacent to it: when
    # that edge runs across the chord (the surfaces arrive along the chord, the
    # edge turns across it), it is the TE face, and closed_te/te_gap come from it.
    face = 0.0
    if closed and not appended and len(pts) > 3:
        chord_hat = pts[le_i] - pts[0]
        ch = float(np.hypot(*chord_hat))
        edge = pts[0] - pts[-2]
        le_step = pts[-2] - pts[-3]
        e_len = float(np.hypot(*edge))
        s_len = float(np.hypot(*le_step))
        if ch > 0 and e_len > 1e-9 * ch and s_len > 1e-9 * ch:
            cos_edge = abs(float(edge @ chord_hat)) / (e_len * ch)
            cos_step = abs(float(le_step @ chord_hat)) / (s_len * ch)
            if cos_edge <= 0.35 and cos_step > cos_edge + 0.2:
                face = e_len
    if face > 0:
        raw_pair = (pts[0], pts[-2])
        gap = face
    te_mid = 0.5 * (raw_pair[0] + raw_pair[1])
    chord = float(np.hypot(*(te_mid - pts[le_i])))
    x_extent = float(np.ptp(pts[:, 0]))
    if chord < 0.25 * x_extent:
        # rotated/unusual ordering: the LE->TE distance is not the chord, the x extent is
        notes.append(f"LE..TE distance {chord:.3g} is implausibly short; using the x extent "
                     f"({x_extent:.3g}) as the chord")
        chord = x_extent
        le_i = int(np.argmin(pts[:, 0]))
        # recompute the TE in the new chord frame from the extreme-x station(s);
        # the old te_mid belonged to the rejected chord
        extreme = pts[pts[:, 0] >= float(pts[:, 0].max()) - 1e-6 * x_extent]
        te_mid = 0.5 * (extreme[0] + extreme[-1])
        gap = float(np.hypot(*(extreme[0] - extreme[-1])))
    if chord <= 0:
        raise ValueError(f"{path.name}: degenerate chord")
    closed = bool(gap <= 1e-6 * max(chord, 1e-12))

    # monotonicity check per surface: x must fall then rise (TE -> LE -> TE)
    up, lo = pts[: le_i + 1], pts[le_i:]
    for label, s, sign in (("upper", up, -1), ("lower", lo, +1)):
        d = np.diff(s[:, 0]) * sign          # positive while x moves as expected
        if np.any(d < -1e-6 * chord):
            notes.append(f"{label} surface is not monotonic in x — check point order")

    # Folded/self-intersecting files used to reach the mesher whenever the
    # spline path was off (only the spline validated its outline).  Validate the
    # source contour itself here and fail closed.
    from . import spline
    body = pts[:-1] if len(pts) > 1 and np.array_equal(pts[0], pts[-1]) else pts
    if len(body) <= spline.MAX_SELF_INTERSECT_POINTS:
        if spline._self_intersects(body, True):
            raise ValueError(
                f"{path.name}: contour self-intersects (a segment crosses or touches "
                "another); reorder the points into one simple loop")
    else:
        notes.append("self-intersection check skipped: contour exceeds the "
                     "validation budget")

    return Airfoil(
        name=name or path.stem, coords=pts, chord=chord, closed_te=closed,
        te_gap=gap, source=path, points_in=n_in, le_index=le_i, notes=notes,
    )


# --------------------------------------------------------------------------
# resampling
# --------------------------------------------------------------------------
def _resample_half(pts: np.ndarray, n: int, cluster: float = 1.0) -> np.ndarray:
    """Resample an open polyline to ``n`` points, clustered at both ends.

    ``cluster=1`` is full cosine spacing (dense at the trailing and leading edges);
    ``cluster=0`` is uniform arc length. A structured C-grid builds one core column per
    wall station, so heavy leading-edge clustering makes those columns fan out from a
    near-point and the front of the mesh looks uneven. Blending towards uniform keeps
    the leading edge refined while giving the fan a finite width to open from.
    """
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        # Collapsing to a single repeated point handed the caller a zero-length
        # surface that then broke every downstream station/surface invariant.
        raise ValueError("cannot resample a surface of zero length (all of its points coincide)")
    s /= s[-1]
    t = np.linspace(0.0, 1.0, n)
    # cosine spacing: dense at t=0 and t=1, coarse in the middle
    weight = float(np.clip(cluster, 0.0, 1.0))
    u = (1.0 - weight) * t + weight * 0.5 * (1.0 - np.cos(np.pi * t))
    return np.column_stack([
        np.interp(u, s, pts[:, 0]),
        np.interp(u, s, pts[:, 1]),
    ])


def resample(foil: Airfoil, n_per_surface: int = 80, close_te: bool = True,
             cluster: float = 1.0) -> Airfoil:
    """Return a contour resampled to ``n_per_surface`` points per surface.

    The points are distributed between the two surfaces **by arc length** rather than
    split evenly: a hollow section's lower surface is longer, and an even split then
    gives it coarser stations, which the structured core reproduces as a coarser bottom
    side of the box. Keeping the spacing constant across both surfaces keeps the far
    field even as well.

    ``close_te`` collapses the two trailing-edge points onto their midpoint
    (a sharp TE); ``False`` keeps them apart as a blunt TE of the original gap.
    """
    up, lo = foil.full_split()
    # Collapse before clustering: shifting the endpoints after resampling
    # leaves their neighbours on the old paths and kinks a sharp cusp.
    if close_te and not foil.closed_te and foil.te_gap > 0:
        te = 0.5 * (up[0] + lo[-1])
        up = up.copy()
        lo = lo.copy()
        up[0] = te
        lo[-1] = te
    def length(pts):
        return float(np.hypot(*np.diff(pts, axis=0).T).sum())

    n_per_surface = int(n_per_surface)
    if n_per_surface < 2:
        raise ValueError(
            f"n_per_surface must be at least 2 (one LE and one TE station per "
            f"surface), got {n_per_surface}")
    total = 2 * n_per_surface          # >= 4, so both clipped bounds stay valid
    lu, ll = length(up), length(lo)
    n_up = int(round(total * lu / max(lu + ll, 1e-12))) if lu + ll > 0 else n_per_surface
    # Each surface needs at least two stations (a shared LE and a TE) and the
    # other surface must keep at least two as well.  Clipping with reversed
    # bounds (total - 8 < 8 for a small count) silently produced a zero-sample
    # surface and then an IndexError; keep the bounds ordered by construction.
    n_up = int(np.clip(n_up, 2, total - 2))
    a = _resample_half(up, n_up, cluster)
    b = _resample_half(lo, total - n_up, cluster)
    if close_te:
        te = 0.5 * (a[0] + b[-1])
        a[0] = te
        b[-1] = te
    # close_te=False otherwise: keep each surface's own TE endpoint (a[0] from
    # the upper surface, b[-1] from the lower) so the blunt gap survives
    # resampling instead of collapsing both ends onto a[0].
    coords = np.vstack([a, b[1:]])          # shared LE point; TE pair kept apart when blunt
    # Report the closure from the resampled contour itself: a source flagged
    # blunt whose two TE endpoints ended up coincident (or a sharp source whose
    # surfaces were kept apart) must not carry stale closed_te/te_gap metadata.
    gap = float(np.hypot(*(coords[0] - coords[-1])))
    closed = gap <= 1e-9 * max(float(foil.chord), 1e-12)
    notes = list(foil.notes)
    notes.append(f"resampled to {n_up}/{total - n_up} pts (upper/lower, by arc length)")
    return Airfoil(
        name=foil.name, coords=coords, chord=foil.chord,
        closed_te=bool(closed), te_gap=0.0 if closed else gap,
        source=foil.source, points_in=foil.points_in, le_index=n_up - 1,
        notes=notes,
    )


def max_thickness(foil: Airfoil) -> tuple[float, float]:
    """(max thickness, x/c at which it occurs) at common chord-frame stations.

    Measured in the section's own chord frame (LE -> TE midpoint), so it does
    not depend on the contour being translated to the x origin, on the loop
    running TE-first or LE-first, or on the chord lying exactly on the x axis.
    """
    up, lo = foil.full_split()               # TE->LE and LE->TE, TE station kept
    te = foil.te_mid
    le = foil.le
    axis = te - le
    length = float(np.hypot(*axis))
    if length <= 0:
        raise ValueError(f"{foil.name}: degenerate chord in max_thickness")
    along = axis / length
    normal = np.array([-along[1], along[0]])

    def stations(side: np.ndarray):
        rel = side - le
        s = rel @ along
        d = rel @ normal
        order = np.argsort(s, kind="stable")
        return s[order], d[order]

    su, du = stations(up)
    sl, dl = stations(lo)
    # Common chord stations, strictly inside the LE/TE so a zero-thickness
    # cusp does not dominate the interpolation.
    xs = np.linspace(0.02 * length, 0.98 * length, 240)
    tu = np.interp(xs, su, du)
    tl = np.interp(xs, sl, dl)
    thick = tu - tl
    if np.nanmedian(thick) < 0:              # surface order reversed
        thick = -thick
    thick = np.maximum(thick, 0.0)
    i = int(np.argmax(thick))
    return float(thick[i]), float(xs[i] / length)
