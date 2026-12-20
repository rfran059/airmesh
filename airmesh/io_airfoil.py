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

_NUM = re.compile(r"^([+-]*)(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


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
        """The two trailing-edge endpoints as stored: (coords[0], coords[-1]).

        Centralised so every midpoint consumer (normalized, thickness,
        camber) uses the same pair. Note `load()` closes an open contour by
        appending coords[0], so for open files coords[-1] duplicates
        coords[0] and the midpoint is that single endpoint — the measured
        `te_gap` still reports the as-read endpoint distance, and
        `resample(close_te=False)` recovers the physical lower endpoint
        from coords[-2] locally where it matters.
        """
        return self.coords[0], self.coords[-1]

    @property
    def te_mid(self) -> np.ndarray:
        a, b = self.te_points()
        return 0.5 * (a + b)

    def split(self) -> tuple[np.ndarray, np.ndarray]:
        """(upper, lower) as TE->LE and LE->TE arrays."""
        i = self._leading_index()
        return self.coords[: i + 1], self.coords[i:]

    def scaled_to(self, chord_mm: float) -> "Airfoil":
        """Return a copy with LE at the origin and chord = ``chord_mm`` (mm)."""
        k = chord_mm / self.chord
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
def _numbers(line: str) -> list[float] | None:
    parts = [p for p in re.split(r"[\s,;\t]+", line.strip()) if p]
    if len(parts) < 2:
        return None
    vals: list[float] = []
    for p in parts[:3]:
        m = _NUM.match(p)
        if not m:
            return None
        signs, body, exponent = m.group(1), m.group(2), m.group(3) or ""
        value = float(body + exponent)
        vals.append(-value if signs.count("-") % 2 else value)
    return vals


def read_points(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a coordinate file as an (N, 2) float array plus the raw line count.

    For a uniform 3-column file, the two axes with the largest ranges are
    used. CAD section dumps often use (x, 0, z) or (x, y, 0): taking the
    literal first two columns turns an XZ section into a straight line even
    though it is a valid airfoil. The constant span/offset axis is therefore
    dropped and the chord axis is ordered first.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows: list[list[float]] = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith(("#", "//", "%")):
            continue
        vals = _numbers(line)
        if vals:
            rows.append(vals)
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
        # largest extent first: the chord axis is usually the longest one
        axes = sorted(usable, key=lambda i: ranges[i], reverse=True)[:2]
        pts = arr[:, axes]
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
    pts, n_in = read_points(path)
    notes: list[str] = []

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

    # a contour may start at the leading edge (XFLR5 exports do): rotate so the loop
    # starts and ends at the trailing edge, then take every index from the new order
    le_i = int(np.argmin(pts[:, 0]))
    if le_i == 0:
        te_i = int(np.argmax(pts[:, 0]))
        pts = np.vstack([pts[te_i:-1], pts[: te_i + 1]])
        notes.append("contour started at the leading edge: rotated to start at the TE")
        le_i = int(np.argmin(pts[:, 0]))

    # the two TE points: first and last. `gap` is measured on the contour AS
    # READ (before any closure-append above): for an open file that is the
    # true endpoint distance, so a blunt TE reports its real gap instead of
    # the zero the appended duplicate would give. `chord` uses the stored
    # pair (coords[0], coords[-1]) so every downstream consumer agrees.
    raw_pair = (pts[0], pts[-2]) if appended else (pts[0], pts[-1])
    gap = float(np.hypot(*(raw_pair[0] - raw_pair[1])))
    te_mid = 0.5 * (pts[0] + pts[-1])
    chord = float(np.hypot(*(te_mid - pts[le_i])))
    x_extent = float(np.ptp(pts[:, 0]))
    if chord < 0.25 * x_extent:
        # rotated/unusual ordering: the LE->TE distance is not the chord, the x extent is
        notes.append(f"LE..TE distance {chord:.3g} is implausibly short; using the x extent "
                     f"({x_extent:.3g}) as the chord")
        chord = x_extent
        le_i = int(np.argmin(pts[:, 0]))
    if chord <= 0:
        raise ValueError(f"{path.name}: degenerate chord")

    # monotonicity check per surface: x must fall then rise (TE -> LE -> TE)
    up, lo = pts[: le_i + 1], pts[le_i:]
    for label, s, sign in (("upper", up, -1), ("lower", lo, +1)):
        d = np.diff(s[:, 0]) * sign          # positive while x moves as expected
        if np.any(d < -1e-6 * chord):
            notes.append(f"{label} surface is not monotonic in x — check point order")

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
        return np.repeat(pts[:1], n, axis=0)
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
    up, lo = foil.split()
    # loader-appended closure, not a surface point. For an open/blunt TE this
    # is a duplicate of the upper endpoint at the very end of the lower half;
    # keeping it puts the straight TE bridge into the lower surface and makes
    # close_te average the upper endpoint with itself. Dense resampling then
    # follows the hook this leaves at the TE (Be 183-055 turned into a
    # non-sharp C-grid contour once Smooth outline raised the station count).
    # When collapsing to a sharp TE, move both surface endpoints to the true
    # midpoint BEFORE resampling: shifting them after clustering leaves the
    # nearest stations on the old endpoint and creates a kink at the cusp.
    if (not foil.closed_te and foil.te_gap > 0 and len(lo) > 3
            and np.allclose(lo[-1], up[0])):
        lo = lo[:-1]
        if close_te:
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
    elif (not foil.closed_te and foil.te_gap > 0 and len(foil.coords) > 2
          and np.allclose(foil.coords[-1], foil.coords[0])):
        # Open contour closed by appending coords[0] at load: the lower
        # surface's last stored point is that duplicate, so b[-1] collapsed
        # onto a[0]. Restore the physical lower endpoint (the last point as
        # read, coords[-2]) so the blunt gap survives resampling.
        b[-1] = foil.coords[-2]
    # close_te=False otherwise: keep each surface's own TE endpoint (a[0] from
    # the upper surface, b[-1] from the lower) so the blunt gap survives
    # resampling instead of collapsing both ends onto a[0].
    coords = np.vstack([a, b[1:]])          # shared LE point; TE pair kept apart when blunt
    notes = list(foil.notes)
    notes.append(f"resampled to {n_up}/{total - n_up} pts (upper/lower, by arc length)")
    return Airfoil(
        name=foil.name, coords=coords, chord=foil.chord,
        closed_te=bool(close_te), te_gap=0.0 if close_te else foil.te_gap,
        source=foil.source, points_in=foil.points_in, le_index=n_up - 1,
        notes=notes,
    )


def max_thickness(foil: Airfoil) -> tuple[float, float]:
    """(max thickness, x/c at which it occurs) at common chord-frame stations.

    Measured in the section's own chord frame (LE -> TE midpoint), so it does
    not depend on the contour being translated to the x origin, on the loop
    running TE-first or LE-first, or on the chord lying exactly on the x axis.
    """
    up, lo = foil.split()                    # TE->LE and LE->TE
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
