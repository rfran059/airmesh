"""Aspect-limited smoothing for the structured core.

The mapped blocks grade rows off one global series, so a column that leaves the
dense channel mouth can be squeezed to a fraction of a millimetre while its
neighbour stays millimetres wide: measured 540:1 on the BE122 100/85 stack, and a
540:1 ribbon still scores a scaled Jacobian of 0.59, so no Jacobian gate sees it.

This pass moves only the free core nodes - the inflation stack, the te fan and the
box boundary are pinned - and drives every core cell to at most ``cap`` times its
shortest edge, subject to an area margin that keeps the cells convex. The cap is
taken from the wall-attached stack, so the core never carries a cell thinner (by
aspect) than the boundary layer that justifies it.
"""

from __future__ import annotations

import numpy as np

from . import quality


def cap_aspect(xy: np.ndarray, quads: np.ndarray, free: np.ndarray, cap: float,
               sj_floor: float = 0.2, iters: int = 800, rounds: int = 5) -> tuple[np.ndarray, dict]:
    """Limit the aspect ratio of every free cell.

    ``free`` is a boolean node mask; pinned nodes are never moved. Returns the new
    coordinates and a report, whose ``ok`` says whether ``cap`` was actually reached
    with the quality floor intact (the pass declines rather than lying).
    """
    from scipy.optimize import minimize

    xy = np.asarray(xy, dtype=float)
    quads = np.asarray(quads, dtype=int)
    if not len(quads) or not free.any():
        return xy, {"ok": True, "cap": float(cap), "max_before": None, "max_after": None,
                    "cap_met": True, "valid": True, "sj_floor_preserved": True,
                    "moved": 0}

    c = quads.ravel()                       # the corner each edge starts at
    a = np.roll(quads, -1, axis=1).ravel()  # ... and the corner it points to
    b = np.roll(quads, 1, axis=1).ravel()   # the other edge at that corner
    k0 = np.linalg.norm(xy[a] - xy[c], axis=1)
    k1 = np.linalg.norm(xy[b] - xy[c], axis=1)
    ref = k0 * k1                           # the cell's own area scale at this corner
    h = np.full(len(xy), np.inf)
    np.minimum.at(h, c, np.minimum(k0, k1))
    # A pinched node has a tiny shortest edge and would barely be allowed to move;
    # 0.04 mm is the floor that let the prototype unwind 540:1.
    h = np.maximum(np.where(np.isfinite(h), h, 1.0), 4e-2)

    idx = np.flatnonzero(free)
    start = xy[free].copy()
    P = xy.copy()
    log_lim = [np.log(cap * f) for f in (1.6, 1.1, 1.0, .92, .85)][:max(1, rounds)]

    def objective(delta, stage):
        # stage 0..n-1 tighten the width limit; the last stage is a convexity pass
        weight = 60.0 if stage >= len(log_lim) else 20.0
        limit = log_lim[min(stage, len(log_lim) - 1)]
        d = delta.reshape(-1, 2)
        P[free] = start + d * h[idx, None]
        v = P[a] - P[c]
        w = P[b] - P[c]
        v2 = np.square(v).sum(1) + 1e-20
        w2 = np.square(w).sum(1) + 1e-20
        den = np.sqrt(v2 * w2)
        area = v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
        scale = np.maximum(ref, 3e-3)
        excess = np.maximum((.32 * den - area) / scale, 0.0)
        ratio = .5 * np.log(v2 / w2)
        skew = np.sign(ratio) * np.maximum(np.abs(ratio) - limit, 0.0)
        gv = (2 * skew / v2)[:, None] * v
        gw = (-2 * skew / w2)[:, None] * w
        g = weight * excess / scale
        gv += g[:, None] * (.32 * (den / v2)[:, None] * v - w[:, ::-1] * [1, -1])
        gw += g[:, None] * (.32 * (den / w2)[:, None] * w - v[:, ::-1] * [-1, 1])
        deriv = np.column_stack([
            np.bincount(a, gv[:, i], len(xy)) + np.bincount(b, gw[:, i], len(xy))
            - np.bincount(c, gv[:, i] + gw[:, i], len(xy)) for i in range(2)])
        value = (np.square(skew).sum() + 0.5 * weight * np.square(excess).sum()
                 + 1e-5 * np.square(d).sum())
        grad = (deriv[free] * h[idx, None] + 2e-5 * d).ravel()
        return value, grad

    delta = np.zeros(2 * len(idx))
    for stage in range(len(log_lim) + 1):
        res = minimize(objective, delta, args=(stage,), jac=True, method="L-BFGS-B",
                       options={"maxiter": iters, "ftol": 1e-11})
        delta = res.x

    moved = xy.copy()
    moved[free] = start + delta.reshape(-1, 2) * h[idx, None]
    before = quality.quad_aspect(xy, quads)
    after = quality.quad_aspect(moved, quads)
    sj_before = float(quality.quad_sj(xy, quads).min())
    sj_after = float(quality.quad_sj(moved, quads).min())
    cap_met = bool(after.max() <= cap * (1 + 1e-3))
    # Keep the last *valid* grid: a stage that folds a cell or leaves NaN in the
    # coordinates must not replace a valid input.  The returned aspect is never
    # worse than the input's, and the SJ floor is reported separately so a
    # caller can decide whether the widening is acceptable.
    finite = bool(np.isfinite(moved).all())
    # The SJ floor is part of validity: a candidate that widens the slivers at
    # the cost of folding or softening a corner below the mesh floor is rejected
    # and the original grid returned.
    valid = bool(finite and sj_after >= sj_floor and after.max() <= before.max())
    out = moved if valid else xy
    after_out = after if valid else before
    sj_out = sj_after if valid else sj_before
    ok = bool(valid and cap_met and sj_out >= sj_floor)
    return out, {
        "ok": ok, "cap": float(cap),
        "cap_met": cap_met,
        "valid": valid,
        "max_before": float(before.max()), "max_after": float(after_out.max()),
        "cells_over_before": int((before > cap).sum()),
        "cells_over_after": int((after_out > cap * (1 + 1e-3)).sum()),
        "sj_before": sj_before, "sj_after": sj_out,
        "sj_floor_preserved": bool(sj_out >= sj_floor),
        "moved": int(free.sum()),
    }


def apply_to_grid(xy, quads, n_core, box, cap, sj_floor=0.2):
    """Cap the aspect of the core cells of a built structured grid.

    ``n_core`` is how many trailing quads are core (the rest are the inflation stack and
    the te fan, which the operator exempts); ``box`` pins the far-field boundary.
    """
    quads = np.asarray(quads, dtype=int)
    core = quads[len(quads) - int(n_core):] if n_core else quads[:0]
    if not len(core):
        return xy, {"ok": True, "cap": float(cap), "cap_met": True, "moved": 0}
    x0, y0, x1, y1 = box
    tol = 1e-9 * max(x1 - x0, y1 - y0)
    on_box = ((np.abs(xy[:, 0] - x0) <= tol) | (np.abs(xy[:, 0] - x1) <= tol)
              | (np.abs(xy[:, 1] - y0) <= tol) | (np.abs(xy[:, 1] - y1) <= tol))
    pinned = on_box.copy()
    if len(quads) > len(core):
        pinned[np.unique(quads[:len(quads) - len(core)])] = True
    free = ~pinned
    out, info = cap_aspect(xy, core, free, cap=cap, sj_floor=sj_floor)
    # A warm second pass on a dense mesh (20 layers, growth 1.1) costs minutes and was
    # measured to make the Jacobian worse (0.29 -> 0.11) without closing the cap, so the
    # pass reports what it achieved instead of chasing the last few percent.
    # Diagnostics are always computed on the grid actually returned, not on the
    # candidate that may have been rejected.
    returned = out
    before = quality.quad_aspect(xy, core)
    after = quality.quad_aspect(returned, core)
    sj_before = float(quality.quad_sj(xy, core).min())
    sj_after = float(quality.quad_sj(returned, core).min())
    cap_met = bool(after.max() <= cap * 1.002)
    info.update({
        "max_before": float(before.max()), "max_after": float(after.max()),
        "cells_over_before": int((before > cap).sum()),
        "cells_over_after": int((after > cap * 1.002).sum()),
        "sj_before": sj_before, "sj_after": sj_after,
        "cap_met": cap_met,
        "sj_floor_preserved": bool(sj_after >= sj_floor),
    })
    # Keep cap_aspect's ok (it also encodes the SJ floor and the validity of the
    # returned grid); only AND the measured cap status into it.
    info["ok"] = bool(info.get("ok", True) and cap_met)
    if not info["ok"]:
        raise ValueError(
            f"aspect cap {cap:g} could not be met without violating the SJ floor "
            f"(max aspect {info.get('max_before')} -> {info.get('max_after')}, "
            f"min sj {info.get('sj_before')} -> {info.get('sj_after')})")
    return returned, info
