"""Quality relaxation for a valid, boundary-fitted periodic quad strip."""
import numpy as np


def strip_sj(points):
    """Minimum corner sine over the strip's quads."""
    rows, n, _ = points.shape
    node = np.arange(rows * n).reshape(rows, n)
    inner, outer = node[:-1], node[1:]
    cells = np.stack((inner, outer, np.roll(outer, -1, axis=1),
                      np.roll(inner, -1, axis=1)), axis=-1).reshape(-1, 4)
    a = points.reshape(-1, 2)[cells]
    out = None
    for i in range(4):
        d1 = a[:, (i + 1) % 4] - a[:, i]
        d2 = a[:, (i + 2) % 4] - a[:, (i + 1) % 4]
        sj = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (
            np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1) + 1e-30)
        out = sj if out is None else np.minimum(out, sj)
    return float(out.min())


def far_ratio(points, skip=3):
    """Worst neighbouring-column width ratio above the near-wall rows."""
    widths = np.linalg.norm(np.diff(points, axis=1), axis=-1)
    if len(widths) <= skip:
        return 1.0
    w = widths[skip:]
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.maximum(w / np.roll(w, 1, axis=1), np.roll(w, 1, axis=1) / w)
    ratio = ratio[np.isfinite(ratio)]
    return float(np.percentile(ratio, 99.9)) if ratio.size else 1.0


def equalise(points, keep=3, iterations=260):
    """Harmonic row solve that equalises far-field column widths.

    A rail map pushes every column outward by a fraction of *its own* length, so a
    column beside a dense ring patch (a leading-edge or trailing-edge fan arc, a
    slot shoulder) fans out much more slowly than its neighbour. Mid field that is
    a 2.5-7x adjacent-width disparity, which is what reads as cells pulling away
    from the block diagonals. Solving Laplace for the nodes above ``keep`` with
    those rows and the outer boundary fixed brings the disparity under ~2x while
    leaving the near-wall start alone.
    """
    rows = points.shape[0]
    if rows <= keep + 3:
        return points
    n = points.shape[1]
    inner = points[keep:rows-1].copy()
    for _ in range(iterations):
        # True periodic five-point Laplace: both tangential neighbours must be
        # refreshed from the current sweep, not the ones from before the loop
        # (a frozen left/right pair only smooths in one direction and stalls).
        left = inner[:, np.roll(np.arange(n), 1), :]
        right = inner[:, np.roll(np.arange(n), -1), :]
        up = np.vstack((points[keep-1:keep], inner[:-1]))
        down = np.vstack((inner[1:], points[-1:]))
        inner = .25 * (left + right + up + down)
    out = points.copy()
    out[keep:rows-1] = inner
    for j in range(3):                       # ramp away the Dirichlet kink
        w = (j + 1) / 4
        out[keep+j] = (1 - w) * points[keep+j] + w * out[keep+j]
    return out


SJ_FLOOR = 0.2


def _acceptable(candidate, base_sj, base_ratio):
    """A smoothed strip must stay finite, unfolded and no worse than the input."""
    if not np.isfinite(candidate).all():
        return False
    sj = strip_sj(candidate)
    if not np.isfinite(sj) or sj <= 0.0:
        return False
    floor = min(base_sj, SJ_FLOOR) if base_sj > 0.0 else SJ_FLOOR
    if sj < floor - 1e-9:
        return False
    # "Improving" is measured on the far-field width disparity this pass exists
    # to equalise; never accept a result that makes it worse.
    if far_ratio(candidate) > base_ratio * (1.0 + 1e-6):
        return False
    return True


def smooth(points, goal=.45):
    """Equalise the columns, then polish corners, accepting only an improvement.

    The input is returned unchanged when the candidate is non-finite, folds a
    cell, drops the minimum corner sine below the floor, or worsens the
    far-field width ratio.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 3 or not np.isfinite(points).all():
        return points
    base_sj, base_ratio = strip_sj(points), far_ratio(points)
    even = equalise(points)
    if not _acceptable(even, base_sj, base_ratio):
        return points
    polished, sj = relax(even, goal=goal, max_steps=90)
    if (_acceptable(polished, base_sj, base_ratio)
            and sj > strip_sj(even) + .005):
        return polished
    return even


def relax(points, goal, max_steps=72):
    """Raise low corner sines while pinning both boundaries and the first core row.

    The hinge loss acts only below ``goal``. A displacement penalty in local cell
    units preserves the analytic grading. Line search never accepts a folded quad.
    """
    rows, columns, _ = points.shape
    original = points.reshape(-1, 2)
    node = np.arange(len(original)).reshape(rows, columns)
    inner, outer = node[:-1], node[1:]
    cells = np.stack((inner, outer, np.roll(outer, -1, axis=1),
                      np.roll(inner, -1, axis=1)), axis=-1).reshape(-1, 4)
    current = cells.ravel()
    after = np.roll(cells, -1, axis=1).ravel()
    before = np.roll(cells, 1, axis=1).ravel()

    along = np.linalg.norm(np.roll(points, -1, axis=1) - points, axis=-1)
    across = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    h = np.minimum(np.vstack((across[:1], across)), np.vstack((across, across[-1:])))
    h = np.minimum(h, np.minimum(along, np.roll(along, 1, axis=1))).reshape(-1, 1)
    anchor = .008

    def cost(xy, gradient=False):
        v, w = xy[after] - xy[current], xy[before] - xy[current]
        v2, w2 = np.square(v).sum(axis=1), np.square(w).sum(axis=1)
        den = np.sqrt(v2 * w2)
        with np.errstate(divide='ignore', invalid='ignore'):
            sj = (v[:, 0]*w[:, 1] - v[:, 1]*w[:, 0]) / den
        err = np.maximum(goal - sj, 0)
        displacement = (xy - original) / h
        loss = np.square(err).sum() + anchor * np.square(displacement).sum()
        minimum = float(sj.min())
        if not gradient:
            return loss, minimum, None
        active = err > 0
        # Analytic gradient of cross(v,w) / (|v|*|w|) at each active corner.
        dloss = -2 * err[active, None]
        dv = dloss * (w[active, ::-1]*[1,-1]/den[active, None]
                      - sj[active, None]*v[active]/v2[active, None])
        dw = dloss * (v[active, ::-1]*[-1,1]/den[active, None]
                      - sj[active, None]*w[active]/w2[active, None])
        a, b, c = after[active], before[active], current[active]
        g = 2 * anchor * displacement / h
        for k in range(2):
            g[:, k] += (np.bincount(a, dv[:, k], len(xy)) + np.bincount(b, dw[:, k], len(xy))
                        - np.bincount(c, dv[:, k] + dw[:, k], len(xy)))
        g[:2*columns] = g[-columns:] = 0
        return loss, minimum, g

    xy = best = original
    _, best_sj, _ = cost(xy)
    step = .85
    for _ in range(max_steps):
        loss, minimum, grad = cost(xy, gradient=True)
        if minimum >= goal - .01:
            break
        direction = -grad * h**2
        for _ in range(6):
            candidate = xy + step * direction
            trial, sj, _ = cost(candidate)
            if sj > 0 and trial < loss:
                xy = candidate
                step = min(step * 1.25, 1.)
                if sj > best_sj:
                    best, best_sj = xy, sj
                break
            step *= .43
        else:
            break
    return best.reshape(points.shape), best_sj
