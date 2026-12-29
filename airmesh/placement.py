"""Multi-element placement: chord scaling, AoA, offsets, global stack rotation.

Geometry contract: every element is prepared with its LE at the origin and its
chord along +x (see :meth:`airmesh.io_airfoil.Airfoil.scaled_to`).

Two positioning modes, selected per element:

``absolute``
    The element's pivot is placed at ``(dx_c, dy_c) * main_chord`` from the main
    element's pivot, and its ``aoa_deg`` is measured from the global x axis.

``relative`` (the payload/UI default for every element after the first)
    The element hangs off the element before it in the list: ``dx_c, dy_c`` are
    gaps measured along that element's chord and normal, anchored either
    leading-edge-to-leading-edge (``anchor="front"``) or tail-to-leading-edge
    (``anchor="tail"``, the default: spacing measured TE -> LE).  Both gaps are
    scaled by the **main** chord (element 0), even when the previous element has
    a different chord: the stack is referenced to one length.  ``aoa_deg`` is
    added to the previous element's angle, so every incidence change carries
    through the rest of the stack.

A global stack AoA is applied last, about the main element's pivot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .io_airfoil import Airfoil, load, resample
from .topology import MAX_ELEMENTS


@dataclass
class ElementSpec:
    path: str
    chord_mm: float = 240.5
    aoa_deg: float = 0.0
    dx_c: float = 0.0          # pivot offset from the main pivot, in main chords
    dy_c: float = 0.0
    pivot_frac: float = 0.25   # rotation centre as a fraction of its own chord
    mode: str = "absolute"     # "absolute" (from the main pivot) or "relative" (to the previous element)
    anchor: str = "front"      # relative only: "front" = LE-to-LE, "tail" = previous TE-to-LE
    n_per_surface: int = 80
    nose_cluster: float = 0.8  # 0.8 blends cosine with uniform; full cosine (1.0) puts micrometre stations at the TE/LE at high Surface points and leaves core SICN slivers
    close_te: bool = True
    te_gap_c: float = 0.0      # blunt trailing edge thickness in chords (0 = sharp cusp)
    # "auto" flips a cambered section so it makes downforce (car = inverted wing);
    # True/False force the issue, None leaves the file's own orientation alone
    mirror: bool | str | None = "auto"
    name: str | None = None
    # Interpolating spline through the file's points before resampling.  Off by
    # default so every existing payload builds the same contour it always did.
    # Positive density fits the spline; even 1 can add adaptive nose samples.
    spline: bool = False
    spline_density: int = 1
    # First-layer height for THIS element (mm), used in "first layer -> y+" mode.
    # None means "not asked for": the shared case height and the chord-Re scaling
    # decide it. The geometry-layer topologies honour it per element; a gmsh
    # boundary-layer field has one size for every surface and reports the main one.
    dy1_mm: float | None = None
    foil: Airfoil | None = field(default=None, repr=False)


def camber_line(foil: Airfoil, stations: int = 201) -> tuple[np.ndarray, np.ndarray]:
    """(s, z) mean camber ordinate at common chord stations, in chord units.

    Both surfaces are interpolated onto one set of chord-frame stations and
    averaged.  This is an integral measure of camber, not the average signed
    offset of the vertices: the latter depends on how the file distributed its
    points (dense nose, sparse tail) and on the loop direction, and can flip
    sign on a symmetric section.
    """
    f = foil.normalized()
    up, lo = f.full_split()                   # TE->LE and LE->TE, TE station kept
    te = f.te_mid
    le = f.le
    axis = te - le
    length = float(np.hypot(*axis))
    if length <= 0:
        return np.array([0.0, 1.0]), np.zeros(2)
    along = axis / length
    normal = np.array([-along[1], along[0]])

    def ordinate(side):
        rel = side - le
        s = rel @ along
        z = rel @ normal
        order = np.argsort(s, kind="stable")
        return s[order], z[order]

    su, zu = ordinate(up)
    sl, zl = ordinate(lo)
    s = np.linspace(0.0, length, max(3, int(stations)))
    return s, 0.5 * (np.interp(s, su, zu) + np.interp(s, sl, zl))


def camber_sign(foil: Airfoil, tol: float = 1e-6) -> float:
    """+1 if the mean camber line sits above the chord (a lifting section).

    Airfoil files are drawn for aircraft: camber up means the suction side is on
    top. A car wing wants the opposite, so the sign tells us whether to flip.
    The sign is the integral of the mean camber line over the chord, with a
    near-zero band so a symmetric section is never flipped by rounding.
    """
    s, z = camber_line(foil)
    span = float(s[-1] - s[0])
    mean = (float(np.sum(0.5 * (z[1:] + z[:-1]) * np.diff(s))) / span
            if span > 0 else 0.0)
    if abs(mean) <= tol:
        return 0.0                     # symmetric within tolerance: neither sign
    return 1.0 if mean > 0 else -1.0


def _mirror(foil: Airfoil) -> Airfoil:
    """Flip a normalized section about its chord line."""
    c = foil.coords.copy()
    c[:, 1] = -c[:, 1]
    return Airfoil(name=foil.name, coords=c, chord=foil.chord, closed_te=foil.closed_te,
                   te_gap=foil.te_gap, source=foil.source, points_in=foil.points_in,
                   le_index=foil.le_index,
                   notes=[*foil.notes, "mirrored about the chord line (downforce)"])


def _rotate(pts: np.ndarray, deg: float, pivot: np.ndarray) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    p = pts - pivot
    return np.column_stack([p[:, 0] * c - p[:, 1] * s,
                            p[:, 0] * s + p[:, 1] * c]) + pivot


@lru_cache(maxsize=64)
def _smooth_file(path: Path, version: tuple[int, int], density: int,
                 total: int | None = None) -> np.ndarray:
    # Placement-only edits do not change the shape. Reuse the validated spline.
    from . import spline
    foil = load(path)
    coords = foil.coords
    if (not foil.closed_te and coords.shape[0] > 1
            and np.allclose(coords[-1], coords[0])):
        # io.load closes an open/blunt TE by appending the first point. Feed the
        # physical open contour to the spline: its two surface patches end at
        # the two TE endpoints and resample() adds the straight TE face itself.
        # Fitting the appended closure as a cubic surface edge pins the wrong
        # end derivative and overshoots on sparse Benzing sections (Be 183-056).
        coords = coords[:-1]
    base = np.asarray(spline.resample(coords, samples_per_edge=density))
    if total is None or int(total) <= len(base):
        points = base
    else:
        # Sample the spline between its knots at the requested wall resolution.
        # With samples_per_edge == 1 a sparse open contour returns only its
        # knots, so raising Surface pts used to add straight points on the old
        # polygon instead of a finer smooth outline.
        points = np.asarray(spline.resample(coords, n=int(total),
                                            samples_per_edge=density))
    points.setflags(write=False)
    return points


def _finite(name: str, value) -> float:
    """Float coercion that turns bad numerics into ValueError (API 400)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def normalise_mirror(value) -> bool | str | None:
    """Canonical ``mirror`` setting: ``'auto'``, ``True``, ``False`` or ``None``.

    Strings are accepted case-insensitively (``"AUTO"``, ``"True"``, ...); any
    other value is rejected rather than silently treated as "as drawn".
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key == "auto":
            return "auto"
        if key == "true":
            return True
        if key == "false":
            return False
    raise ValueError("mirror must be 'auto', True, False or None")


def prepare(spec: ElementSpec) -> Airfoil:
    """Parse + resample + normalize to unit chord + scale to ``chord_mm``.

    ``te_gap_c`` opens the trailing edge by that fraction of chord (half each
    side), turning the zero-thickness cusp into a short flat face — the usual
    fix for sliver cells at a closed trailing edge.

    The result is returned, never cached on ``spec``: an ``ElementSpec`` is a
    mutable request (``n_per_surface``, ``chord_mm`` and friends change between
    retries), so a cached contour goes stale the moment a field is edited.  A
    caller that wants to keep the outline stores the returned :class:`Airfoil`.
    A pre-built ``spec.foil`` is still honoured as *input* geometry.
    """
    chord_mm = _finite("chord_mm", spec.chord_mm)
    if chord_mm <= 0:
        raise ValueError("chord_mm must be a finite positive number")
    for key in ("dx_c", "dy_c", "pivot_frac"):
        _finite(key, getattr(spec, key))
    te_gap_c = _finite("te_gap_c", spec.te_gap_c)
    if not 0.0 <= te_gap_c <= 0.05:
        raise ValueError("te_gap_c must be between 0 and 0.05 chords")
    mirror = normalise_mirror(spec.mirror)
    if spec.foil is not None:
        return spec.foil

    foil = load(spec.path, name=spec.name)
    target_n = spec.n_per_surface
    if spec.spline:
        # Smooth outline ON: sample the interpolating spline at 4x the
        # requested stations per side.  The 4x ceiling is the documented
        # station cap for the geometry-layer wall; using it as the sample
        # target makes it independent of how many knots the source file had
        # (sparse open sections such as Be 183-055 used to plateau at their
        # knot count until Surface pts exceeded that count).
        target_n = 4 * max(1, int(spec.n_per_surface))
        leading_edge = np.asarray(foil.le, dtype=float)
        path = Path(spec.path).resolve()
        stat = path.stat()
        density = max(1, int(spec.spline_density))
        smooth = _smooth_file(path, (stat.st_mtime_ns, stat.st_size),
                              density, 2 * target_n)
        leading_index = int(np.argmin(np.linalg.norm(
            smooth - leading_edge, axis=1)))
        foil = Airfoil(
            name=foil.name, coords=smooth, chord=foil.chord,
            closed_te=foil.closed_te, te_gap=foil.te_gap,
            source=foil.source, points_in=foil.points_in,
            le_index=leading_index,
            notes=[*foil.notes,
                   f"spline outline: {len(smooth)} point arclength cubic "
                   f"({density}/edge)"])
    # Classify camber before resampling: the sign is an integral over the
    # section's own surfaces, so it must not depend on how many stations the
    # resampler happened to put on each side (and it is evaluated once).
    auto_flip = mirror == "auto" and camber_sign(foil) > 0
    foil = resample(foil, n_per_surface=target_n, close_te=spec.close_te,
                    cluster=spec.nose_cluster)
    foil = foil.normalized()
    if auto_flip or mirror is True:        # drawn as a lifting wing -> invert for downforce
        foil = _mirror(foil)
    foil = foil.scaled_to(chord_mm)
    if te_gap_c > 0:
        gap = te_gap_c * foil.chord
        c = foil.coords.copy()
        # Open the TE symmetrically about its own mid-point. Using a fixed ±y shift
        # self-intersected the loop whenever the contour ran lower-surface-first
        # (the hole went invalid and the fluid surface meshed to nothing). Deriving
        # the axis from the two TE points — or from the chord normal when they
        # coincide, as on a sharp cusp — always opens outward by exactly `gap`.
        te_mid = 0.5 * (c[0] + c[-1])
        dv = c[0] - c[-1]
        n = float(np.hypot(dv[0], dv[1]))
        if n < 1e-9:
            # Sharp cusp: no TE face exists to widen, so open across the
            # chord normal through the true TE midpoint.  Using the two
            # points adjacent to the TE gave a vector that runs *across*
            # the section, so its perpendicular lay along the chord and the
            # tips were pushed streamwise instead of apart.
            le = c[foil._leading_index()]
            chord_v = te_mid - le
            m = float(np.hypot(chord_v[0], chord_v[1]))
            if m < 1e-12:
                raise ValueError(
                    f"{foil.name}: cannot open a blunt TE on a degenerate chord")
            tangent = chord_v / m
            normal = np.array([-tangent[1], tangent[0]])
            # Polarity: keep the c[0] tip on the surface it closes.  c[1] is
            # the next station of that surface, so its side picks the sign.
            step = c[1] - le
            side = tangent[0] * step[1] - tangent[1] * step[0]
            if side < 0:
                normal = -normal
            dv = normal * gap
        else:
            dv = dv / n * gap     # a real TE face: open along its own axis
        c[0] = te_mid + 0.5 * dv
        c[-1] = te_mid - 0.5 * dv
        foil = Airfoil(name=foil.name, coords=c, chord=foil.chord, closed_te=False,
                       te_gap=gap, source=foil.source, points_in=foil.points_in,
                       le_index=foil.le_index,
                       notes=[*foil.notes, f"blunt TE: {gap:.4f} mm"])
    return foil


def place(specs: list[ElementSpec], stack_aoa_deg: float = 0.0) -> list[np.ndarray]:
    """Return one (N, 2) array per element, in mm, in global coordinates."""
    if not 1 <= len(specs) <= MAX_ELEMENTS:
        raise ValueError(f"airmesh supports 1-{MAX_ELEMENTS} elements")
    foils = [prepare(s) for s in specs]
    main_chord = foils[0].chord
    main_pivot = np.array([specs[0].pivot_frac * main_chord, 0.0])

    out: list[np.ndarray] = []
    # (leading edge, trailing edge, chord direction, absolute chord angle) per element,
    # used as the reference frame for a relative neighbour.
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for index, (spec, foil) in enumerate(zip(specs, foils)):
        if spec.mode not in ("absolute", "relative"):
            raise ValueError("element positioning must be 'absolute' or 'relative'")
        if spec.anchor not in ("front", "tail"):
            raise ValueError("relative positioning anchor must be 'front' or 'tail'")
        pivot = np.array([spec.pivot_frac * foil.chord, 0.0])
        if index == 0 or spec.mode == "absolute":
            angle = spec.aoa_deg
            pts = _rotate(foil.coords, angle, pivot)
            target = main_pivot + np.array([spec.dx_c * main_chord, spec.dy_c * main_chord])
            pts = pts - pivot + target
        else:
            prev_le, prev_te, prev_dir, prev_angle = frames[-1]
            angle = prev_angle + spec.aoa_deg
            chord_normal = np.array([-prev_dir[1], prev_dir[0]])
            base = prev_le if spec.anchor == "front" else prev_te
            # Relative gaps scale by the MAIN chord, not the previous element's:
            # the stack is referenced to one length even on unequal chords.
            le_target = (base + prev_dir * (spec.dx_c * main_chord)
                         + chord_normal * (spec.dy_c * main_chord))
            rotated = _rotate(foil.coords, angle, pivot)
            lead = foil._leading_index()
            pts = rotated + (le_target - rotated[lead])
        out.append(pts)
        lead = foil._leading_index()
        le = pts[lead]
        te = 0.5 * (pts[0] + pts[-1])
        span = float(np.hypot(*(te - le))) or 1.0
        frames.append((le, te, (te - le) / span, angle))

    if abs(stack_aoa_deg) > 1e-12:
        out = [_rotate(p, stack_aoa_deg, main_pivot) for p in out]
    return [_dedupe(p) for p in out]


def _contour_scale(pts: np.ndarray) -> float:
    """Length scale of a contour: its bounding-box diagonal.

    Using the x extent made the tolerance collapse on a contour that is pitched
    or chord-vertical, so coincident stations survived and the inflation builder
    rejected the loop.
    """
    p = np.asarray(pts, dtype=float)
    return float(np.hypot(*np.ptp(p, axis=0))) or 1.0


def _dedupe(pts: np.ndarray, rel: float = 1e-7) -> np.ndarray:
    """Drop consecutive points that coincide.

    Exported coordinate files sometimes repeat a point, or step by less than a rounding
    error. The inflation builder rejects a contour that doubles back, so clean it here:
    the C-grid needs one distinct point per surface station.
    """
    tol = rel * _contour_scale(pts)
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > tol]
    if keep.sum() < 4:
        return pts
    out = pts[keep]
    if np.linalg.norm(out[0] - out[-1]) > tol:
        out = np.vstack((out, out[0]))
    else:
        out[-1] = out[0]
    return out


def chord_of(pts: np.ndarray) -> float:
    return float(np.ptp(pts[:, 0])) or 1.0


def bounds(elements: list[np.ndarray]) -> tuple[float, float, float, float]:
    """(xmin, ymin, xmax, ymax) over all elements."""
    allp = np.vstack(elements)
    return (float(allp[:, 0].min()), float(allp[:, 1].min()),
            float(allp[:, 0].max()), float(allp[:, 1].max()))


def _closed_polygon(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=float)
    if len(p) and not np.allclose(p[0], p[-1]):
        p = np.vstack([p, p[0]])
    return p


def _cross2(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _point_in_polygon(poly: np.ndarray, point: np.ndarray) -> bool:
    """Even-odd ray cast; a point on the boundary counts as inside."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    # boundary hit: collinear AND inside that same edge's box, per edge. The
    # two masks must be combined before reducing — testing them independently
    # lets one edge supply the collinearity and a different edge the box, and
    # the wraparound edge of a closed contour is zero-length (cross == 0 for
    # every point), which made the old test fire everywhere.
    edge = b - a
    scale = max(1.0, float(np.ptp(poly))) ** 2
    collinear = np.abs(edge[:, 0] * (point[1] - a[:, 1])
                       - edge[:, 1] * (point[0] - a[:, 0])) <= 1e-12 * scale
    nonzero = np.hypot(edge[:, 0], edge[:, 1]) > 0
    near = ((point >= np.minimum(a, b) - 1e-9) & (point <= np.maximum(a, b) + 1e-9)).all(axis=1)
    if np.any(collinear & nonzero & near):
        return True
    crosses = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    if not crosses.any():
        return False
    x = a[crosses, 0] + (point[1] - a[crosses, 1]) * (
        (b[crosses, 0] - a[crosses, 0]) / (b[crosses, 1] - a[crosses, 1]))
    return bool(np.count_nonzero(x < point[0]) % 2)


def _segment_pairs_cross(a0, a1, b0, b1, tol: float) -> bool:
    """True when any a-segment properly crosses or touches any b-segment."""
    # Force the outer product: without the None axes two contours with the same
    # segment count broadcast elementwise and every cross misses its partner.
    A0, A1 = a0[:, None, :], a1[:, None, :]
    B0, B1 = b0[None, :, :], b1[None, :, :]
    d1 = _cross2(B1 - B0, A0 - B0)
    d2 = _cross2(B1 - B0, A1 - B0)
    d3 = _cross2(A1 - A0, B0 - A0)
    d4 = _cross2(A1 - A0, B1 - A0)
    proper = ((d1 * d2 < 0) & (d3 * d4 < 0))
    if proper.any():
        return True
    # touching: an endpoint collinear with the other segment and inside its box
    def on(seg0, seg1, p, d):
        box = ((p >= np.minimum(seg0, seg1) - tol)
               & (p <= np.maximum(seg0, seg1) + tol)).all(axis=-1)
        return (np.abs(d) <= tol) & box
    if (on(B0, B1, A0, d1) | on(B0, B1, A1, d2)
            | on(A0, A1, B0, d3) | on(A0, A1, B1, d4)).any():
        return True
    return False


def _point_segment_distance(p, a, b) -> np.ndarray:
    """Vectorised distance from points ``p`` (N,1,2) to segments ``a``-``b`` (1,M,2)."""
    ab = b - a
    denom = np.maximum((ab * ab).sum(axis=-1), 1e-30)
    t = np.clip(((p - a) * ab).sum(axis=-1) / denom, 0.0, 1.0)
    closest = a + t[..., None] * ab
    return np.linalg.norm(p - closest, axis=-1)


def _segment_distance(a0, a1, b0, b1) -> float:
    """Minimum distance between two non-intersecting segment sets."""
    # For disjoint segments the minimum is attained at an endpoint of one of
    # them, so four vectorised endpoint-to-segment sweeps cover every pair.
    best = np.inf
    for p, s0, s1 in ((a0, b0, b1), (a1, b0, b1), (b0, a0, a1), (b1, a0, a1)):
        d = _point_segment_distance(p[:, None, :], s0[None, :, :], s1[None, :, :])
        best = min(best, float(d.min()))
    return best


def gap_between(upper: np.ndarray, lower: np.ndarray, n: int = 60) -> float:
    """Minimum clearance between two element contours — the collision budget.

    Uses true segment/segment geometry: if the loops intersect, or one contour
    lies inside the other, the clearance is 0.  Otherwise the returned value is
    the shortest segment-to-segment distance.  Sampling only vertex-to-vertex
    (the old behaviour) reported a positive gap for contours whose edges crossed
    between vertices, and for a small element swallowed by a larger one.
    ``n`` is accepted for backwards compatibility; the full contour is tested.
    """
    A = _closed_polygon(upper)
    B = _closed_polygon(lower)
    if len(A) < 2 or len(B) < 2:
        return float("inf")
    scale = max(float(np.ptp(np.vstack([A, B]), axis=0).max()), 1.0)
    tol = 1e-12 * scale * scale
    a0, a1 = A[:-1], A[1:]
    b0, b1 = B[:-1], B[1:]
    if _segment_pairs_cross(a0, a1, b0, b1, tol):
        return 0.0
    if _point_in_polygon(A, B[0]) or _point_in_polygon(B, A[0]):
        return 0.0
    return float(_segment_distance(a0, a1, b0, b1))