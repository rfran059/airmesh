"""Interpolating arclength spline for airfoil outlines.

The mesher builds its wall from the contour's points.  A coordinate dump with
coarse spacing (a 30-point section, or an exported tail) therefore reaches the
mesher as a visible polygon.  :func:`resample` replaces that polygon with a
smooth curve that passes **through** every input point: a C2 cubic spline in
cumulative chord length.

For a closed contour the spline is fitted as **two patches**, one per surface,
each passing through the leading edge and through the shared trailing-edge
knot.  The leading-edge derivatives are pinned to one common nose tangent; the
trailing-edge derivative of each patch is clamped to that surface's own run into
the cusp, so the input's TE angle is preserved.  An open contour is handled the
same way and closed by a single straight bridge between its two endpoints, which
becomes the trailing-edge face.

The interpolation is :class:`scipy.interpolate.CubicSpline` (C2, clamped at the
TE).  Callers that need a different trade-off can validate the returned outline
with :func:`describe`.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

__all__ = ["resample", "describe"]


# --------------------------------------------------------------------------
# small geometry helpers
# --------------------------------------------------------------------------
def _as_points(contour) -> np.ndarray:
    pts = np.asarray(contour, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("contour must be an (N, 2) array of x, y points")
    if len(pts) < 4:
        raise ValueError(f"contour needs at least 4 points, got {len(pts)}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("contour contains NaN or infinite coordinates")
    return pts


def _chord(pts: np.ndarray) -> float:
    """A scale for tolerances: the larger of the x extent and the bbox diagonal/4."""
    extent = float(np.ptp(pts[:, 0]))
    diag = float(np.hypot(*np.ptp(pts, axis=0)))
    return max(extent, diag / 4.0, 1e-12)


def _dedupe(pts: np.ndarray, tol: float) -> np.ndarray:
    """Drop consecutive points closer than ``tol`` (duplicates break arclength)."""
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.hypot(*np.diff(pts, axis=0).T) > tol
    return pts[keep]


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (
        a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def _segments_cross(p1, p2, p3, p4, eps: float) -> bool:
    """True if closed segments p1-p2 and p3-p4 meet (including touching).

    ``eps`` scales the orientation test; a T-junction is a crossing here, not
    just a strict intersection, because either case folds the outline.
    """
    d1 = _cross(p3, p4, p1)
    d2 = _cross(p3, p4, p2)
    d3 = _cross(p1, p2, p3)
    d4 = _cross(p1, p2, p4)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and \
       ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)):
        return True

    def on_segment(a, b, c):
        # c is collinear with a-b; is it inside the box?
        return (min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
                and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps)

    if abs(d1) <= eps and on_segment(p3, p4, p1):
        return True
    if abs(d2) <= eps and on_segment(p3, p4, p2):
        return True
    if abs(d3) <= eps and on_segment(p1, p2, p3):
        return True
    if abs(d4) <= eps and on_segment(p1, p2, p4):
        return True
    return False


def _self_intersects(pts: np.ndarray, closed: bool,
                     chunk_budget: int = 2_000_000) -> bool:
    """Segment-by-segment simplicity check (not a bounding-box proxy).

    Vectorized form of the pairwise ``_segments_cross`` test: identical
    semantics (strict crossing plus collinear-touch cases, same eps), but
    segment pairs are evaluated with numpy broadcasting in chunks instead
    of a Python double loop — an 800-point outline is ~325k pairs, which
    took seconds in pure Python on every live preview. Adjacent segments
    (sharing a vertex) and, when closed, the first/last pair are excluded
    exactly as before.
    """
    n = len(pts)
    if n < 4:
        return False
    scale = _chord(pts)
    eps = 1e-12 * max(scale * scale, 1e-30)
    a = pts[:-1]
    b = pts[1:]
    if closed:
        a = np.vstack([a, pts[-1:]])
        b = np.vstack([b, pts[:1]])
    m = len(a)
    ab = b - a
    # Chunk over i so the (chunk, m) temporaries stay bounded for large m.
    # chunk_budget (segment pairs per chunk) is injectable so tests can force
    # the multi-chunk paths without huge inputs.
    chunk = max(1, int(chunk_budget // max(m, 1)))
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        ai, bi, abi = a[s:e, None, :], b[s:e, None, :], ab[s:e, None, :]
        c, d = a[None, :, :], b[None, :, :]
        cd = d - c
        # Orientations: d1 = cross(c,d,a) etc. — same signs as _segments_cross.
        d1 = cd[..., 0] * (ai[..., 1] - c[..., 1]) - cd[..., 1] * (ai[..., 0] - c[..., 0])
        d2 = cd[..., 0] * (bi[..., 1] - c[..., 1]) - cd[..., 1] * (bi[..., 0] - c[..., 0])
        d3 = abi[..., 0] * (c[..., 1] - ai[..., 1]) - abi[..., 1] * (c[..., 0] - ai[..., 0])
        d4 = abi[..., 0] * (d[..., 1] - ai[..., 1]) - abi[..., 1] * (d[..., 0] - ai[..., 0])
        proper = (((d1 > eps) & (d2 < -eps)) | ((d1 < -eps) & (d2 > eps))) & \
                 (((d3 > eps) & (d4 < -eps)) | ((d3 < -eps) & (d4 > eps)))

        def _on(p, lo, hi):  # p collinear with segment lo-hi: inside its box?
            return ((np.minimum(lo[..., 0], hi[..., 0]) - eps <= p[..., 0]) &
                    (p[..., 0] <= np.maximum(lo[..., 0], hi[..., 0]) + eps) &
                    (np.minimum(lo[..., 1], hi[..., 1]) - eps <= p[..., 1]) &
                    (p[..., 1] <= np.maximum(lo[..., 1], hi[..., 1]) + eps))

        touch = ((np.abs(d1) <= eps) & _on(ai, c, d)) | \
                ((np.abs(d2) <= eps) & _on(bi, c, d)) | \
                ((np.abs(d3) <= eps) & _on(c, ai, bi)) | \
                ((np.abs(d4) <= eps) & _on(d, ai, bi))
        # A fully collinear pair (all four orientations ~0) only shares a line:
        # a zero-thickness retrace does not cross, so it is not an intersection.
        collinear = ((np.abs(d1) <= eps) & (np.abs(d2) <= eps)
                     & (np.abs(d3) <= eps) & (np.abs(d4) <= eps))
        touch &= ~collinear
        hit = proper | touch
        ii = np.arange(s, e)[:, None]
        jj = np.arange(m)[None, :]
        # Exclude self, the following segment (shared vertex), and — when
        # closed — the (first, last) pair which also shares a vertex.
        excl = (jj == ii) | (jj == ii + 1)
        if closed:
            excl |= (ii == 0) & (jj == m - 1)
        # Only j > i matters beyond the exclusions; j < i-1 duplicates pairs
        # already covered when their turn as i comes, but `hit` is symmetric,
        # so restricting to j > i loses nothing.
        excl |= jj <= ii
        if np.any(hit & ~excl):
            return True
    return False


# --------------------------------------------------------------------------
# curve fitting
# --------------------------------------------------------------------------
def _cumulative(pts: np.ndarray) -> np.ndarray:
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        raise ValueError("contour has zero length")
    return s / s[-1]


def _leading_tangent(body: np.ndarray, le: int, chord: float) -> np.ndarray | None:
    """Unit tangent entering the leading edge.

    The leading-edge knot is the nose apex.  Its tangent is normal to the chord:
    the path travels into the nose along one surface and leaves along the other
    with the same normal, so the two surface splines meet tangentially.
    """
    origin = body[le]
    axis = body[0] - origin
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12 * max(chord, 1e-12) or not np.isfinite(norm):
        return None
    axis /= norm
    tangent = np.array([-axis[1], axis[0]])
    # The closed contour runs into the nose from ``le - 1``.  Choose the
    # normal's sense matching that direction; it is the direction of travel.
    incoming = origin - body[le - 1]
    if float(np.dot(tangent, incoming)) < 0:
        tangent = -tangent
    return tangent


def _leading_radius(body: np.ndarray, le: int, chord: float) -> float | None:
    """Radius of the leading-edge circle fitted to the imported points.

    The centre is constrained to the chord axis.  With the nose knot as origin
    and a point ``d`` on the surface, a circle through the nose has centre
    ``a * axis``, so ``|d - a axis| = a`` and ``a = |d|²/(2 d·axis)``.
    """
    origin = body[le]
    axis = body[0] - origin
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12 * max(chord, 1e-12) or not np.isfinite(norm):
        return None
    axis /= norm
    local = body - origin
    distance = np.linalg.norm(local, axis=1)
    projection = local @ axis
    keep = ((distance <= 0.18 * chord) & (projection > 1e-12 * chord)
            & (np.arange(len(body)) != le))
    if int(keep.sum()) < 3:
        return None
    denominator = 2.0 * float(np.sum(projection[keep]))
    if denominator <= 1e-12 * chord:
        return None
    radius = float(np.sum(np.sum(local[keep] * local[keep], axis=1)) / denominator)
    if not np.isfinite(radius) or radius <= 1e-9 * chord:
        return None
    return radius


def _leading_density(body: np.ndarray, le: int, chord: float,
                     base_counts: np.ndarray,
                     facet_deg: float = 0.45) -> np.ndarray:
    """Return per-edge sample counts refined around the leading edge.

    A curve that is analytically tangent at the leading edge is only *drawn*
    tangent when the polyline samples of the curve are fine enough.  The chord
    length of a circular facet with radius ``R`` and included angle ``theta``
    is ``2 R sin(theta/2)``.  This fits ``R`` to the imported nose and increases
    the local subdivision of edges near the leading edge to keep their output
    chord below that width.  The extra resolution decays over the nose.
    """
    counts = np.asarray(base_counts, dtype=int).copy()
    radius = _leading_radius(body, le, chord)
    if radius is None or facet_deg <= 0:
        return counts
    max_step = 2.0 * radius * float(np.sin(np.deg2rad(0.5 * facet_deg)))
    if max_step <= 1e-15:
        return counts
    seg = np.linalg.norm(np.diff(body, axis=0), axis=1)
    arclength = np.concatenate([[0.0], np.cumsum(seg)])
    midpoint = 0.5 * (arclength[:-1] + arclength[1:])
    # Arc length to the leading edge, measured along the closed surface path.
    leading = arclength[le]
    distance = np.abs(leading - midpoint)
    if np.array_equal(body[0], body[-1]):
        distance = np.minimum(distance, arclength[-1] - distance)
    # Resolve the nose over 18% chord; the decay leaves the mid-surface alone.
    influence = np.exp(-np.square(distance / max(0.18 * chord, 1e-15)))
    needed = np.ceil(seg / max_step)
    counts = np.maximum(counts, np.ceil(counts + (needed - counts) * influence))
    return np.maximum(counts, 1).astype(int)


def _endpoint_derivative(points: np.ndarray, side: str, bc_type) -> float:
    curve = CubicSpline(_cumulative(points), points, axis=0, bc_type=bc_type)
    t = _cumulative(points)
    value = curve(t[0] if side == "start" else t[-1], nu=1)
    # The natural derivative gives the C2 endpoint speed.  Keeping that speed
    # and constraining only the leading-edge direction prevents a small nose
    # radius and an over-curved leading edge.
    return float(np.linalg.norm(value))


def _fit(pts: np.ndarray, te_side: str | None,
         le_side: str | None = None,
         le_tangent: np.ndarray | None = None,
         te_dir: np.ndarray | None = None) -> CubicSpline:
    """C2 cubic spline through ``pts`` in normalised arclength.

    ``te_side`` is ``"start"``/``"end"`` when that end is the trailing edge: its
    derivative is pinned to the endpoint secant, preserving the TE cusp.
    ``le_side`` pins the leading-edge endpoint derivative to the shared nose
    tangent, preserving the tangent at the knot where the surfaces join.
    ``te_dir`` overrides the TE secant direction (used when the TE knot is the
    closing point and the natural last edge is the near-zero TE closure rather
    than the surface run into the cusp).
    """
    t = _cumulative(pts)
    if te_side == "start":
        d = np.asarray(te_dir, dtype=float) if te_dir is not None else pts[1] - pts[0]
        d = d / (np.hypot(*d) or 1.0)
        base = ((1, d), "natural")
    elif te_side == "end":
        d = np.asarray(te_dir, dtype=float) if te_dir is not None else pts[-1] - pts[-2]
        d = d / (np.hypot(*d) or 1.0)
        base = ("natural", (1, d))
    else:
        base = "natural"
    if le_side is not None and le_tangent is not None:
        bc = list(base)
        magnitude = _endpoint_derivative(pts, le_side, base)
        if magnitude > 1e-12:
            bc[0 if le_side == "start" else 1] = (
                1, np.asarray(le_tangent, dtype=float) * magnitude)
        base = tuple(bc)
    return CubicSpline(t, pts, axis=0, bc_type=base)


def _samples_for_edges(counts: np.ndarray) -> list[np.ndarray]:
    """Interior parameter fractions per edge: ``counts`` subdivisions per edge."""
    out = []
    for c in counts:
        c = int(max(1, c))
        out.append(np.arange(1, c) / c)
    return out


def _sample_surface(spline: CubicSpline, t_knots: np.ndarray,
                    counts: np.ndarray, *,
                    exact: np.ndarray | None = None) -> np.ndarray:
    """Evaluate one surface, always including every knot.

    ``counts[i]`` = number of subdivisions of edge ``i`` (1 = endpoints only).
    """
    ts: list[float] = []
    for i in range(len(t_knots) - 1):
        ts.extend(t_knots[i] + (t_knots[i + 1] - t_knots[i]) * _samples_for_edges(
            np.array([counts[i]]))[0])
        ts.append(t_knots[i + 1])
    t_out = np.array([t_knots[0], *ts], dtype=float)
    out = spline(t_out)
    if exact is not None:
        # force the knots to the input coordinates exactly; CubicSpline already
        # does this to machine precision, this only removes round-off ambiguity
        idx = [0]
        for i in range(len(t_knots) - 1):
            idx.append(idx[-1] + int(max(1, counts[i])))
        out[idx] = exact
    return out


def _orient_closed(body: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Rotate a closed loop so it starts at the TE; return (body, LE index, TE).

    The caller has already verified that the input's first and last points
    coincide.  Their common point is the join of the two surfaces — the
    trailing edge — but only when it sits at the chordwise extreme: the point
    farthest from the nose (the min-x / leading-edge end).  A loop whose join
    sits at the nose (XFLR5 sometimes exports that) or anywhere between the two
    extremes is rotated to the extreme; the join is never accepted as the TE
    merely because it closed the loop.
    """
    if len(body) < 4:
        raise ValueError("closed contour needs at least 4 distinct points")
    x = body[:, 0]
    span_joint = np.linalg.norm(body - body[0], axis=1)      # from the join
    nose = int(np.argmin(x))
    span_nose = np.linalg.norm(body - body[nose], axis=1)    # from the nose
    far = float(span_nose.max())
    tol = 1e-7 * max(far, 1e-12)
    joint_is_nose = nose == 0 or float(span_nose[0]) <= tol
    # a blunt TE's two corners are adjacent in the loop: either can be the
    # farthest point from the nose, so accept the join's neighbours as well
    joint_at_extreme = max(float(span_nose[0]), float(span_nose[1]),
                           float(span_nose[-1])) >= far - tol
    te_i = 0
    if joint_is_nose or not joint_at_extreme:
        # rotate to the chordwise extreme (the TE); index 0 is the join itself
        te_i = int(np.argmax(span_joint))
        if te_i == 0:
            te_i = int(np.argmax(np.roll(span_joint, -1)))
    if te_i:
        body = np.vstack([body[te_i:], body[:te_i]])
    te = body[0]
    span = np.linalg.norm(body - te, axis=1)
    if float(span.max()) <= 0:
        raise ValueError("cannot locate a leading edge on this contour")
    # split at the point farthest from the TE: independent of the x sign
    le = int(np.argmax(span))
    if le == 0 or le >= len(body) - 1:
        raise ValueError("cannot locate a leading edge on this contour")
    return body, le, te


def _distribute(edges_length: np.ndarray, total_edges: int, n_extra: int) -> np.ndarray:
    """Spread ``n_extra`` interior samples over edges, proportional to length."""
    counts = np.ones(total_edges, dtype=int)
    if n_extra <= 0:
        return counts
    share = edges_length / edges_length.sum() * n_extra
    add = np.floor(share).astype(int)
    left = n_extra - int(add.sum())
    if left:
        # largest remainder
        order = np.argsort(-(share - add))
        add[order[:left]] += 1
    return counts + add


def _max_deviation(points: np.ndarray, poly: np.ndarray) -> float:
    """Largest distance from ``points`` to the input polyline, in chord units.

    Checked only at the output vertices, which include every knot and the
    interior samples requested by the caller; a cubic that loops between two
    samples is caught by the self-intersection test instead.
    """
    a, b = poly[:-1], poly[1:]
    ab = b - a
    denom = np.maximum((ab * ab).sum(axis=1), 1e-30)
    worst = 0.0
    for p in points:
        ap = p - a
        t = np.clip((ap * ab).sum(axis=1) / denom, 0.0, 1.0)
        closest = a + t[:, None] * ab
        worst = max(worst, float(np.hypot(*(closest - p).T).min()))
    return worst


def _check_simple_input(pts: np.ndarray, closed: bool) -> None:
    if _self_intersects(pts, closed):
        raise ValueError(
            "contour self-intersects (a segment crosses or touches another, "
            "e.g. a T-junction); reorder the points into one simple loop")


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
# Validation budgets.  Both outline checks (self-intersection and deviation from
# the input polyline) are O(n^2-ish) Python loops, so the contract is: refuse to
# produce more points than the checks can certify, rather than returning an
# unchecked outline.  A caller that needs more must validate it itself.
MAX_SELF_INTERSECT_POINTS = 4001   # self-intersection budget
MAX_DEVIATION_POINTS = 5000        # chord-deviation budget (closed outlines)


def _check_output_budget(planned: int) -> None:
    """Reject an output larger than the outline validation can certify."""
    if planned > MAX_SELF_INTERSECT_POINTS:
        raise ValueError(
            f"requested {planned} output points exceeds the outline validation "
            f"budget of {MAX_SELF_INTERSECT_POINTS} points (self-intersection "
            f"check) / {MAX_DEVIATION_POINTS} points (deviation check); the "
            "spline will not return an outline it cannot validate — lower n or "
            "samples_per_edge")


def resample(contour, n: int | None = None, samples_per_edge: int = 1,
             closed: bool | None = None) -> np.ndarray:
    """Return a smooth outline through every input point.

    Parameters
    ----------
    contour : (N, 2) array-like
        TE -> upper -> LE -> lower -> TE (Selig order) or its reverse.  A closed
        contour has first == last; an open one is bridged straight across its
        two endpoints.
    n : int, optional
        Total output points.  Every input point is still included, so ``n`` must
        be at least the number of input knots.
    samples_per_edge : int
        Subdivisions per input edge when ``n`` is not given.  1 (default) adds
        no points, 2 puts one new sample in every edge, and so on.
    closed : bool, optional
        Override the automatic first==last detection.

    Returns
    -------
    (M, 2) float array.  The first and last rows coincide: a closed contour
    keeps its TE cusp; an open one gains the straight bridge between its
    endpoints (that bridge is the TE face).

    Raises
    ------
    ValueError
        Empty/duplicate/folded contours, or ``n`` smaller than the input knots.
    """
    raw = _as_points(contour)
    scale = _chord(raw)
    tol = 1e-12 * scale
    if closed is None:
        closed = bool(np.linalg.norm(raw[0] - raw[-1]) <= 1e-9 * scale)

    pts = _dedupe(raw, tol)
    if len(pts) < 4:
        raise ValueError("contour has fewer than 4 distinct points after "
                         "removing consecutive duplicates")

    if closed:
        if np.linalg.norm(pts[0] - pts[-1]) > 1e-9 * scale:
            raise ValueError("closed=True but the first and last points do not "
                             "coincide")
        body = pts[:-1]
        if len(body) < 4:
            raise ValueError("closed contour needs at least 4 distinct points")
        _check_simple_input(body, True)
        body, le, te = _orient_closed(body)
        # the TE is the join of two surfaces: check after rotation as well
        _check_simple_input(body, True)
        upper = body[: le + 1]
        # The lower patch must run LE -> ... -> the actual closing TE knot (the
        # repeated body[0]), not stop one station short of it: the old code let
        # the lower spline end at body[-1] and then appended the TE as a straight
        # stub, so the lower surface's cusp derivative was never fitted.
        lower = np.vstack([body[le:], body[:1]])
        loop = np.vstack([body, body[:1]])
        base_counts = np.full(len(loop) - 1, int(samples_per_edge), dtype=int)
        counts = _leading_density(loop, le, scale, base_counts)
        per_surface = np.split(counts, [le])
        nose_tangent = _leading_tangent(body, le, scale)
        # Pin the leading edge of both patches to one shared tangent.  This is
        # the nose's C1 condition; the trailing edge deliberately remains a cusp
        # with each patch entering it along its own surface secant.
        up = _fit(upper, "start", "end", nose_tangent)
        lower_te_dir = lower[-2] - lower[-3]     # surface run into the TE
        lo = _fit(lower, "end", "start", nose_tangent, te_dir=lower_te_dir)
        surfaces = [(up, _cumulative(upper), upper),
                    (lo, _cumulative(lower), lower)]
        add_closing_point = False
    else:
        if np.linalg.norm(pts[0] - pts[-1]) <= 1e-9 * scale:
            raise ValueError("open=False but the contour is already closed")
        _check_simple_input(pts, False)
        # Blunt/open contour: fit one patch per surface and append the single
        # straight bridge at the trailing edge.  A single natural spline round
        # the whole open polyline droops into the cusp instead of following the
        # two surface tangents.
        midpoint = 0.5 * (pts[0] + pts[-1])
        le = int(np.argmax(np.linalg.norm(pts - midpoint, axis=1)))
        if le <= 0 or le >= len(pts) - 1:
            raise ValueError("cannot locate a leading edge on this open contour")
        upper, lower = pts[: le + 1], pts[le:]
        nose_tangent = _leading_tangent(pts, le, scale)
        up = _fit(upper, "start", "end", nose_tangent)
        lo = _fit(lower, "end", "start", nose_tangent,
                  te_dir=lower[-1] - lower[-2])
        surfaces = [(up, _cumulative(upper), upper),
                    (lo, _cumulative(lower), lower)]
        per_surface = [np.full(len(upper) - 1, int(samples_per_edge), dtype=int),
                       np.full(len(lower) - 1, int(samples_per_edge), dtype=int)]
        add_closing_point = True

    if samples_per_edge < 1:
        raise ValueError("samples_per_edge must be >= 1")
    # output with one point per edge.  The closed loop's duplicated TE endpoint
    # is already included; an open contour and the old two-surface layout add
    # the final closing point explicitly.
    base_out = sum(len(s[2]) for s in surfaces) - (len(surfaces) - 1)
    if add_closing_point:
        base_out += 1
    if n is not None and n < base_out:
        raise ValueError(
            f"n={n} is smaller than the {base_out} points needed to pass through "
            "every input knot; an interpolating spline cannot interpolate with "
            "fewer samples")

    # edge subdivision counts per surface
    if n is not None:
        lengths, edges_per = [], []
        for _, tk, sp in surfaces:
            seg = np.diff(tk)
            lengths.extend(seg)
            edges_per.append(len(seg))
        # ``n`` counts output points.  One subdivision per edge already gives
        # ``base_out`` points; closed adaptive nose refinement may already add
        # more than that.  Distribute only the interior samples still needed,
        # as an *extra* count on top of each edge's minimum of one (_distribute
        # starts at ones, so subtract it before adding to per_surface).
        requested = max(0, int(n) - base_out)
        adaptive_extra = sum(int(c.sum()) - len(c) for c in per_surface)
        extra = _distribute(np.asarray(lengths), sum(edges_per),
                            max(0, requested - adaptive_extra)) - 1
        split = np.cumsum(edges_per)[:-1]
        per_surface = [a + b for a, b in zip(per_surface, np.split(extra, split))]
    # If n is None, use the leading-edge distribution computed above.

    # Refuse before allocating: an outline larger than the validation budget would
    # otherwise be returned having silently skipped its fold/deviation checks.
    planned = int(sum(int(c.sum()) for c in per_surface)) + (1 if closed else 2)
    _check_output_budget(planned)

    pieces: list[np.ndarray] = []
    for k, (spline, tk, sp) in enumerate(surfaces):
        piece = _sample_surface(spline, tk, per_surface[k], exact=sp)
        pieces.append(piece if k == 0 else piece[1:])   # shared LE point
    out = np.vstack(pieces)
    if closed:
        # The lower patch already ends at the closing TE knot (body[0]); pin the
        # two ends together so the cusp is exactly the input point.
        out[0] = body[0]
        out[-1] = out[0]
    else:
        # two surface patches TE_a -> LE -> TE_b; add the straight bridge back to
        # TE_a exactly once.  The bridge is the trailing-edge face.
        out[0] = pts[0]
        out = np.vstack([out, out[:1]])

    # Never hand back a folded outline: a bad input accepted as simple, or an
    # unlucky overshoot, must fail loudly here instead of producing a mesh.
    # The repeated endpoint is implicit (closed=True adds the closing segment),
    # which for an open input is exactly the bridge.
    if len(out) <= MAX_SELF_INTERSECT_POINTS and _self_intersects(out[:-1], True):
        raise ValueError(
            "spline outline self-intersects; the input is too irregular for a "
            "per-surface arclength cubic (try more, or better distributed, "
            "points)")
    if closed and len(out) <= MAX_DEVIATION_POINTS:
        dev = _max_deviation(out, pts)
        if dev > 0.01 * _chord(pts):
            raise ValueError(
                f"spline outline deviates {dev / _chord(pts):.2%} of chord from "
                "the input polyline (limit 1%); the points are too sparse or "
                "irregular for an arclength cubic")
    # `bridged` is reported by describe(); the bridge itself was appended once
    # above and the simplicity check above already covered that segment.
    return out


def describe(contour, n: int | None = None, samples_per_edge: int = 1,
             closed: bool | None = None) -> dict:
    """Return a small report about what :func:`resample` would do.

    Keys: ``closed`` (output closes), ``bridged`` (an open contour was closed by
    a straight TE bridge), ``n_in``, ``n_out``, ``te`` (the TE point),
    ``te_cusp_deg`` (included angle between the two surfaces at the TE, in
    degrees) and ``chord``.
    """
    raw = _as_points(contour)
    scale = _chord(raw)
    if closed is None:
        closed = bool(np.linalg.norm(raw[0] - raw[-1]) <= 1e-9 * scale)
    out = resample(raw, n=n, samples_per_edge=samples_per_edge, closed=closed)
    if closed:
        body = out[:-1]
        te = body[0]
        v_out = body[1] - body[0]       # along the upper surface, away from TE
        v_in = body[-1] - body[0]       # along the lower surface, away from TE
    else:
        te = 0.5 * (raw[0] + raw[-1])
        v_out = raw[1] - raw[0]
        v_in = raw[-2] - raw[0]
    def angle(a, b):
        na, nb = np.hypot(*a), np.hypot(*b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))))
    return {
        "closed": bool(closed), "bridged": bool(not closed),
        "n_in": int(len(raw)), "n_out": int(len(out)),
        "te": te.copy(), "te_cusp_deg": angle(v_out, v_in),
        "chord": float(scale),
    }
