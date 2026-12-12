"""Five conforming quad blocks from the unchanged inflation ring to a box.

All blocks share one periodic coordinate. Near-normal rails bend toward the
outer box; aft surface columns can join the wake independently of fan sectors.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import cgrid, cgrid_aspect, cgrid_relax, quality

# The upper/wake block division. The curved rails carry any far-field layout, so this is
# a fixed, measured-good split rather than a control the operator has to tune.
_WAKE_SEAM = 0.6


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _outward(loop):
    e = _unit(np.roll(loop, -1, axis=0) - loop)
    return _unit((e + np.roll(e, 1, axis=0))[:, ::-1] * [1, -1])


def _fractions(rows, first, far, growth=1.30):
    """Row coordinate from the wall to the far field: grade, then hold.

    The core must start at the last inflation height (~0.15 mm) and end at the
    far-field cell size (~12 mm). A single geometric series over all rows spends
    most of them below a millimetre (the thick "extra inflation" band) and then
    overshoots the far field. Instead the rows grow by ``growth`` until they reach
    ``far`` and stay there: the fine band is as thin as the grading requires and the
    outer rows match the tangential spacing.
    """
    first, far = float(first), float(far)
    if first <= 0 or far <= first:
        return np.linspace(0, 1, rows + 1)
    # rows needed to grade from the first row to the far-field size, then hold
    n = int(np.ceil(np.log(far / first) / np.log(growth))) + 1
    n = max(2, min(rows - 1, n))
    heights = np.empty(rows)
    h = first
    for k in range(rows):
        heights[k] = h
        h = min(h * growth, far)
    # stretch the flat part so the series spans the domain exactly
    graded = heights[:n].sum()
    tail = rows - n
    if tail > 0:
        far = max(far, (1.0 - graded) / tail)
        heights[n:] = far
    t = np.r_[0.0, np.cumsum(heights)]
    return t / t[-1]


def _graded(start, end, count, first_gap, transition=6):
    """Points from ``start`` to ``end``: the seam gap first, then a flat spacing.

    A full geometric ramp makes the cells grow steadily toward the far corner, which is
    what reads as "the mesh coarsens toward the corners". Only the first few intervals
    transition from the seam gap to the side's mean; the rest are equal.
    """
    if count == 1:
        return np.array([start, end])
    length = float(np.linalg.norm(end - start))
    mean = length / count
    gaps = np.full(count, mean)
    t = int(min(max(transition, 2), count))
    if first_gap > 0 and np.isfinite(first_gap):
        ratio = first_gap / mean
        exponent = 1.0 - np.arange(t) / (t - 1)
        gaps[:t] = mean * ratio ** exponent
    gaps *= length / gaps.sum()
    t_par = np.r_[0.0, np.cumsum(gaps)]
    pts = start + (t_par / t_par[-1])[:, None] * (end - start)
    pts[-1] = end
    return pts


def _matched(seam, left, right, nl, nr):
    a, b = np.linalg.norm(left - seam), np.linalg.norm(right - seam)
    gap = min(np.sqrt(a / nl * b / nr), .95 * min(a, b))
    if nl == 1:
        gap = a
    if nr == 1:
        gap = b
    if not 0 < gap < (b if nl == 1 else a if nr == 1 else min(a, b)):
        return None
    # Cap how far the spacing may drift from that side's own mean. An uncapped match
    # between two very different counts makes the cells grow steadily toward the far
    # corner; a bounded drift keeps the side nearly even while still meeting at the seam.
    def bounded(length, count):
        mean = length / max(count, 1)
        return float(np.clip(gap, 0.82 * mean, 1.22 * mean))

    return (_graded(seam, left, nl, bounded(a, nl)),
            _graded(seam, right, nr, bounded(b, nr)))


@dataclass(frozen=True)
class _Layout:
    outer: np.ndarray
    cuts: tuple[int, ...]
    gap_ratio: float
    gap_spread: float
    outlet_cells: int
    outlet_gap: float
    outlet_worst: float
    top_gap: float
    inlet_gap: float
    bottom_gap: float
    side_worst: float
    seam_mismatch: float

    @property
    def sides(self):
        return (self.inlet_gap, self.top_gap, self.outlet_gap, self.bottom_gap)


def _adjacent_ratio(widths):
    ratios = widths[1:] / widths[:-1]
    return float(max(ratios.max(), 1 / ratios.min())) if len(ratios) else 1.


def _layout(ring, wall_count, le, station, box, seam, nose, upper, lower, shift, low_share):
    x0, y0, x1, y1 = box

    u = 1 + int(np.argmin(abs(station[1:le] - nose)))
    l = le + 1 + int(np.argmin(abs(station[le+1:wall_count-1] - nose)))
    a = int(np.argmin(abs(station[:u] - upper)))
    b = l + 1 + int(np.argmin(abs(station[l+1:wall_count] - lower)))
    n = len(ring)
    wake = np.arange(b, n + a + 1) % n
    count = len(wake) - 1
    if count < 4 or (low_share and b - l < 2):
        return None
    height = y1 - y0
    tl, ml, bl = np.array([[x0, y1], [x0, ring[le, 1]], [x0, y0]])
    br, tr = np.array([[x1, y0], [x1, y1]])
    outlet = br + [0, low_share * height]
    split = np.array([x0 + seam * (x1 - x0), y1])
    length = x1 - split[0]
    # share the wake columns by outer length, so the top edge and the rear wall end up
    # with the same cell size instead of the rear becoming a coarse afterthought
    ideal = count * length / (length + y1 - y0)
    n_top = int(np.clip(round(ideal + shift), 2, count - 2))
    k = count - n_top
    top = _matched(split, tl, tr, u - a, n_top)
    if top is None:
        return None
    upper_top, wake_top = top
    outer = np.empty_like(ring)
    outer[a:u+1] = upper_top
    outer[u:le+1] = np.linspace(tl, ml, le - u + 1)
    outer[le:l+1] = np.linspace(ml, bl, l - le + 1)
    outer[wake[k:][::-1]] = wake_top
    n_lower = 0
    if low_share:
        share = (b - l) * low_share * height / (x1 - x0 + low_share * height)
        n_lower = int(np.clip(round(share), 1, b - l - 1))
        j = b - n_lower
        below = _matched(outlet, br, tr, n_lower, k)
        if below is None:
            return None
        lower_out, wake_out = below
        outer[l:j+1] = np.linspace(bl, br, j - l + 1)
        outer[j:b+1] = lower_out[::-1]
        outer[wake[:k+1]] = wake_out
    else:
        outer[l:b+1] = np.linspace(bl, br, b - l + 1)
        outer[wake[:k+1]] = np.linspace(br, tr, k + 1)
    widths = np.abs(np.diff(np.vstack((upper_top[:0:-1], wake_top))[:, 0]))
    if (widths <= 0).any():
        return None
    # the seam is only invisible if the two fans run at a similar width either side of it
    left, right = widths[:u - a], widths[u - a:]
    seam_mismatch = (float(max(left.mean(), right.mean()) /
                           max(min(left.mean(), right.mean()), 1e-9))
                     if len(left) and len(right) else 1.0)
    on_outlet = outer[np.abs(outer[:, 0] - x1) < 1e-9]
    on_outlet = on_outlet[np.argsort(on_outlet[:, 1])]
    steps = np.linalg.norm(np.diff(on_outlet, axis=0), axis=1) if len(on_outlet) > 1 else np.array([np.nan])
    outlet_gap = float(np.median(steps))
    # a single oversized cell at the rear wall is what made the wake look under-refined,
    # so the search is told about the worst cell, not just the median
    outlet_worst = float(steps.max() / max(np.median(steps), 1e-9))
    def side(axis, value):
        pts = outer[np.abs(outer[:, axis] - value) < 1e-9]
        pts = pts[np.argsort(pts[:, 1 - axis])]
        if len(pts) < 2:
            return float('nan'), float('nan')
        steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        return float(np.median(steps)), float(steps.max() / max(np.median(steps), 1e-9))
    (inlet_gap, inlet_worst), (bottom_gap, bottom_worst) = side(0, x0), side(1, y0)
    side_worst = float(np.nanmax([inlet_worst, bottom_worst, outlet_worst,
                                  widths.max() / max(np.median(widths), 1e-9)]))
    return _Layout(outer, (a, u, le, l, b), _adjacent_ratio(widths),
                   float(widths.max() / widths.min()), n_lower + k, outlet_gap, outlet_worst,
                   float(np.median(widths)), inlet_gap, bottom_gap, side_worst,
                   seam_mismatch)


def _rails(ring, outer, inner_normal, f, chord, last, curve):
    distance, magnitude, decay, bend = curve
    delta = outer - ring
    length = np.linalg.norm(delta, axis=1)[:, None]
    # Local reparameterization brings the first core row near the last inflation height.
    ratio = np.clip(last / (f[1] * length * magnitude), .3, 6.)
    t = f + (ratio - 1) * f * np.exp(-f / .012)
    t = np.array(t)
    t[-1] = 1
    near = t * (1 - t) * np.exp(-(t * length / (distance * chord))**decay)
    points = ring + t * delta + near * (length * magnitude * inner_normal - delta)
    if bend:
        points -= bend * (t * (1-t))**2 * (length * _outward(outer) - delta)
    points[-1] = outer
    return points


def _corner_quality(points):
    """Smallest signed corner sine in each cell, including the wraparound column."""
    tang = _unit(np.roll(points, -1, axis=1) - points)
    rail = _unit(np.diff(points, axis=0))
    nxt = np.roll(rail, -1, axis=1)
    cross = cgrid._cross
    return np.minimum.reduce((cross(rail, tang[:-1]), cross(nxt, tang[:-1]),
                              cross(rail, tang[1:]), cross(nxt, tang[1:])))


# Generic geometry-relative starting layouts. Search these algebraically without
# rebuilding inflation or invoking Gmsh. Curve entries control characteristic
# bend length (chords), inner speed, decay exponent, and outer curvature.
_PROFILES = (
    # nose, upper/lower wake attachment, top interval bias, lower outlet share, curve
    (.10, 1.04, 1.02, 7, .00, (1.30, .43, .70, .00)),
    (.15, 1.01, 1.00, 7, .00, (1.10, .56, .75, .00)),
    (.10, 1.04, 1.02, 8, .00, (1.70, .39, .60, -.12)),
    (.12, .98, 1.02, 12, .23, (.54, .34, .60, .00)),
    (.24, 1.04, 1.02, 6, .24, (.63, .83, .60, .00)),
    (.26, 1.01, 1.00, 7, .18, (1.76, .33, .59, .00)),
    (.16, .94, .96, 10, .00, (.24, .98, .60, -.05)),
    (.18, .94, 1.04, 13, .26, (1.35, .25, .62, .00)),
    (.24, .78, 1.04, 2, .00, (.31, .55, .60, -.42)),
    (.26, .84, 1.03, 13, .20, (.35, .50, .59, -.42)),
    (.10, .99, 1.04, -6, .00, (.64, .60, .59, -.67)),
    (.24, .99, 1.05, -12, .00, (1.07, .35, .78, -1.15)),
    (.09, .99, 1.04, 0, .25, (1.30, .28, .70, -1.16)),
    (.22, .99, .82, -5, .00, (1.60, .30, .60, -.90)),
    # Balanced far-field candidates: pulling the wake attachments forward (toward mid
    # chord) gives the wake block enough stations for the outlet to match the inlet.
    (.10, .90, .85, 0, .00, (.37, .48, .57, -.02)),
    (.10, .90, .85, 2, .00, (.30, .55, .60, -.15)),
    (.12, .92, .86, 1, .00, (.45, .45, .65, .00)),
    (.10, .94, .88, 0, .00, (.60, .40, .70, -.10)),
    (.14, .90, .84, 0, .00, (.55, .42, .62, .00)),
    (.10, .88, .82, -1, .00, (.70, .38, .58, -.20)),
    # measured balance points: outlet within 2 % of the inlet on MSHD at 0 deg
    (.09, .88, .82, 0, .00, (.54, .57, .48, -.75)),
    (.09, .90, .85, 0, .00, (.38, .67, .46, -.77)),
    (.09, .93, .87, 0, .00, (.61, .53, .45, -.89)),
    (.11, .90, .85, 0, .00, (.61, .52, .46, -.65)),
    # Forward attachments provide more independently spaced far-field intervals.
    (.32, .99, .88, 14, .23, (.37, .48, .57, -.02)),
    (.31, 1.00, .74, 15, .20, (.41, .42, .62, -.05)),
    (.31, .87, .91, 16, .29, (.44, .35, .54, -.04)),
    (.29, .98, .88, 13, .07, (.37, .88, .56, -.03)),
    (.32, 1.04, .98, 7, .43, (1.66, .21, .47, -1.01)),
    (.29, 1.04, 1.04, 5, .42, (.92, .21, .81, -1.42)),
    (.31, 1.00, 1.02, 3, .38, (1.01, .21, .82, -1.35)),
    (.27, .99, .90, -1, .39, (.97, .24, .49, -.76)),
)


def _fit(ring, wall_count, le, station, box, seam, chord, last, rows, sectors,
         first_mult=1.0, far=12.0):
    first = last * first_mult
    f = _fractions(rows, first / (4.75 * chord),
                   far / (4.75 * chord))[:, None, None]
    normals = _outward(ring)
    best = None
    best_smooth = None

    def penalty(bd):
        return (.16 * max(bd.gap_ratio - 1.15, 0) + .22 * np.log(bd.gap_spread)
                + .004 * max(12 - bd.outlet_cells, 0)
                # keep the rear wall from becoming a coarse afterthought: its cells are
                # not allowed to run far above the top edge's
                + .35 * max(bd.outlet_gap / max(bd.top_gap, 1e-9) - 1.6, 0)
                + .60 * max(bd.outlet_worst - 1.8, 0)
                # the operator wants the exit at least as fine as the inlet (0.92x) and
                # no side allowed to coarsen toward its corners
                + 1.20 * abs(np.log(bd.outlet_gap / max(0.90 * bd.inlet_gap, 1e-9)))
                + 0.55 * max(np.log(bd.inlet_gap / 13.0), 0.0)
                + 0.80 * max(bd.side_worst - 1.25, 0.0)
                + 0.90 * max(bd.seam_mismatch - 1.20, 0.0))

    def rank(sj, bd):
        return (sj >= quality.SJ_FLOOR, bd.gap_ratio <= 1.35, sj - penalty(bd))

    @lru_cache(maxsize=64)
    def layout(nose, up, down, shift, share):
        return _layout(ring, wall_count, le, station, box, seam, nose, up, down, shift, share)

    def score(nose, up, down, shift, share, curve):
        nonlocal best, best_smooth
        bd = layout(nose, up, down, shift, share)
        if bd is None or not np.isfinite(bd.gap_ratio):
            return
        pts = _rails(ring, bd.outer, normals, f, chord, first, curve)
        with np.errstate(invalid='ignore', divide='ignore'):
            sj = float(_corner_quality(pts).min())
        if not np.isfinite(sj) or sj <= 0:
            return
        key = rank(sj, bd)
        inputs = (nose, up, down, shift, share, curve)
        if best is None or key > best[0]:
            best = key, sj, pts, bd, inputs
        if sj >= .10 and bd.gap_ratio <= 1.35:
            # Rank plausible low-SJ candidates by spacing too, so relaxation can
            # rescue a better-distributed grid rather than keeping a coarse seam.
            key = sj - penalty(bd)
            if best_smooth is None or key > best_smooth[0]:
                best_smooth = key, sj, pts, bd, inputs

    for nose, up, down, shift, share, curve in _PROFILES:
        shift = round(shift * np.sqrt(sectors / 16))
        for step in (0, -2, 2, -4, 4):
            score(nose, up, down, shift + step, share, curve)
    if best is None:
        raise ValueError('Structured core cannot connect the inflation stack to this far field without folding')
    for _ in range(2):
        nose, up, down, shift, share, curve = best[4]
        for delta in ((-.04,0,0,0,0), (.04,0,0,0,0), (0,-.018,0,0,0), (0,.018,0,0,0),
                      (0,0,-.035,0,0), (0,0,.035,0,0), (0,0,0,-1,0), (0,0,0,1,0),
                      (0,0,0,0,-.09), (0,0,0,0,.09)):
            dn, du, dd, ds, dh = delta
            score(nose+dn, up+du, down+dd, shift+ds, max(0, share+dh), curve)

    # Balance pass: the curve is kept, the block cuts move. The four box sides are fed by
    # different blocks, so equalising them means trading stations between the blocks —
    # the operator wants a rear wall at least as fine as the inlet and no side allowed to
    # coarsen toward its corner.
    def spacing_cost(bd):
        # aim at outlet = 0.90 x inlet, banded: too fine wastes columns and coarsens the front
        return (1.20 * abs(np.log(bd.outlet_gap / max(0.90 * bd.inlet_gap, 1e-9)))
                + 0.55 * max(np.log(bd.inlet_gap / 13.0), 0.0)
                + 0.80 * max(bd.side_worst - 1.25, 0.0)
                + 0.90 * max(bd.seam_mismatch - 1.20, 0.0)
                + 0.12 * (max(bd.sides) / max(min(bd.sides), 1e-9) - 1.0))

    def balanced(x):
        bd = layout(*x[:5])
        if bd is None:
            return None
        pts = _rails(ring, bd.outer, normals, f, chord, first, x[5])
        with np.errstate(invalid='ignore', divide='ignore'):
            sj = float(_corner_quality(pts).min())
        if not np.isfinite(sj) or sj <= 0:
            return None
        score = sj - spacing_cost(bd) - 2.0 * max(quality.SJ_FLOOR + 0.01 - sj, 0.0)
        return score, sj, pts, bd, x

    current = best[4]
    for _ in range(3):
        improved = False
        for index, steps in ((0, (0.02, 0.05, 0.09)), (1, (0.015, 0.035, 0.06)),
                             (2, (0.015, 0.035, 0.06)), (3, (1, 2))):
            for step in steps:
                for sign in (-1, 1):
                    trial = list(current)
                    trial[index] = max(0.0, trial[index] + sign * step) if index < 3 \
                        else trial[index] + sign * step
                    candidate = balanced(tuple(trial))
                    if candidate is None:
                        continue
                    now = balanced(current)
                    if now is None or candidate[0] > now[0] + 1e-9:
                        current = tuple(trial)
                        improved = True
        if not improved:
            break
    candidate = balanced(current)
    if candidate is not None:
        score, sj, pts, bd, inputs = candidate
        if sj < 0.28:
            # the balanced layout can be a little skewed; relax only the interior rows and
            # keep it if the quality recovers, so a borderline case is not thrown away
            pts, sj = cgrid_relax.relax(pts, goal=.32)
            candidate = (sj - spacing_cost(bd), sj, pts, bd, inputs)
        key = rank(candidate[1], candidate[3])
        if key > best[0]:
            best = key, candidate[1], candidate[2], candidate[3], candidate[4]

    if best[1] < .30 or best[3].gap_ratio > 1.35:
        for candidate in (best, best_smooth):
            if candidate is None or (candidate is best_smooth and candidate[2] is best[2]):
                continue
            _, _, points, bd, inputs = candidate
            pts, sj = cgrid_relax.relax(points, goal=.34)
            key = rank(sj, bd)
            if key > best[0]:
                best = key, sj, pts, bd, inputs
    return best[2], best[3], best[1], best[0], best[4]


def _boundaries(xy, ids, box):
    x0, y0, x1, y1 = box
    tol = 1e-10 * max(x1-x0, y1-y0)
    frame = (('inlet', 0, x0), ('outlet', 0, x1), ('bottom', 1, y0), ('top', 1, y1))
    zones = {name: [] for name, _, _ in frame}
    for a, b in zip(ids, np.roll(ids, -1)):
        for name, axis, edge in frame:
            if np.all(np.abs(xy[[a, b], axis] - edge) <= tol):
                zones[name].append((a, b))
                break
        else:
            raise ValueError('Structured core perimeter misses a rectangular corner')
    return zones


def build_grid(contour, params):
    wall, outward, downstream, chord = cgrid._wall_frame(contour)
    cgrid._check_interface(wall[:-1], chord)
    xy, layers, interface, edges, fan, *_ = cgrid._structured(wall, outward, downstream, params)
    ring = xy[interface]
    cgrid._check_interface(ring, chord)
    xmin, ymin = wall.min(axis=0)
    xmax, ymax = wall.max(axis=0)
    span = xmax - xmin
    x0, y0 = xmin - params.inlet_c * span, ymin - params.bottom_c * span
    x1, y1 = xmax + params.outlet_c * span, ymax + params.top_c * span
    box = (x0, y0, x1, y1)
    if np.any(ring <= (x0, y0)) or np.any(ring >= (x1, y1)):
        raise ValueError('Structured core needs clearance between the inflation stack and the far field')

    # _wall_frame sets CCW orientation; the interface then continues around the
    # lower-to-upper fan after the two sampled wall surfaces.
    wall_count = len(wall)
    le = int(np.argmin(ring[:wall_count, 0]))
    if not 3 <= le <= wall_count - 4:
        raise ValueError('Structured core could not identify both surface chains')
    station = (ring - wall[le]) @ _unit(wall[0] - wall[le]) / chord
    rows, sectors = params.cgrid_block_rows, params.cgrid_wake_columns
    last = params.dy1_mm * params.growth ** (params.layers - 1)
    far = 2.0 * ((x1 - x0) + (y1 - y0)) / max(len(ring), 1)   # perimeter / columns
    # The upper/wake division is searched, not fixed: a seam only disappears if the two
    # fans run at a similar width either side of it, and which position does that depends
    # on the section. Each candidate costs one layout search.
    chosen = None
    trouble = None
    for seam in (0.55, 0.65, 0.75, 0.85):
        try:
            cand = _fit(ring, wall_count, le, station, box, seam,
                        chord, last, rows, sectors,
                        getattr(params, 'cgrid_core_first_mult', 1.5), far)
        except ValueError as exc:
            trouble = exc
            continue
        if chosen is None or cand[3] > chosen[3]:
            chosen = cand
    if chosen is None:
        raise trouble if trouble else ValueError('Structured core could not be blocked')
    points, layout = chosen[0], chosen[1]
    # The rails leave the ring near-normal, then the
    # rows above the first few are harmonically relaxed so a column beside the dense LE/TE
    # fan arc does not fall behind its neighbours — that disparity is the stretched band
    # along the four block diagonals. Kept only if it does not cost block quality.
    n = len(ring)
    cuts = (*layout.cuts, n + layout.cuts[0])
    full_ids = np.vstack((interface, len(xy) + np.arange(rows * n).reshape(rows, n)))

    def block_floor(strip):
        known_t = np.vstack((xy, strip[1:].reshape(-1, 2)))
        return min(float(quality.quad_sj(known_t, cgrid._quads_for_strip(
            full_ids[:, np.arange(a, b + 1) % n])[:, ::-1]).min())
            for a, b in zip(cuts, cuts[1:]))

    even = cgrid_relax.smooth(points)
    if even is not points and block_floor(even) >= block_floor(points) - .01:
        points = even
    ids = np.vstack((interface, len(xy) + np.arange(rows * n).reshape(rows, n)))
    known = np.vstack((xy, points[1:].reshape(-1, 2)))
    blocks = [cgrid._quads_for_strip(ids[:, np.arange(a, b+1) % n])[:, ::-1]
              for a, b in zip(cuts, cuts[1:])]
    block_sj = [float(quality.quad_sj(known, block).min()) for block in blocks]
    if not all(np.isfinite(sj) and sj > 0 for sj in block_sj):
        raise ValueError('Structured core has folded cells')
    core = np.vstack(blocks)
    quads = np.vstack((layers, core))
    aspect = None
    if getattr(params, "aspect_cap", 0) and params.aspect_cap > 0:
        known, aspect = cgrid_aspect.apply_to_grid(known, quads, len(core), box,
                                                   float(params.aspect_cap))
        block_sj = [float(quality.quad_sj(known, block).min()) for block in blocks]
    tris = np.empty((0, 3), dtype=np.int64)
    boundary = _boundaries(known, ids[-1], box)
    boundary['airfoil_1_wall'] = edges
    cgrid._check_connectivity(quads, tris, boundary)
    sj = quality.quad_sj(known, layers)
    tip = len(layers) - fan
    cap_end = tip + sectors // 2
    return known, quads, tris, boundary, {
        'cgrid_wake_quads': fan, 'cgrid_core_quads': len(core),
        'cgrid_core_sj': min(block_sj), 'cgrid_cap_sj': float(sj[tip:cap_end].min()),
        'cgrid_layer_sj': float(np.r_[sj[:tip], sj[cap_end:]].min()),
        'cgrid_blocks': len(blocks), 'cgrid_block_rows': rows,
        'cgrid_block_sj': [round(s, 4) for s in block_sj],
        'cgrid_far_ratio': round(cgrid_relax.far_ratio(points), 3),
        'cgrid_top_gap_ratio': layout.gap_ratio,
    }