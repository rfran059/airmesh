"""Geometry-based sizing for an inter-element gap and its aft-facing surface."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MARGIN_C = 0.006      # keep this far (in chords) off any surface
MIN_WIDTH_C = 0.004   # a band thinner than this is the sections touching, not a channel


@dataclass(frozen=True)
class Corridor:
    """Streamwise stations and the lower/upper edge of the fine band, in millimetres."""

    x: np.ndarray
    low: np.ndarray
    high: np.ndarray


def _inside(poly: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon test, vectorised over the probe points."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    a, b = poly[None, :, :], np.roll(poly, -1, axis=0)[None, :, :]
    crosses = (a[..., 1] > y) != (b[..., 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = a[..., 0] + (y - a[..., 1]) * (b[..., 0] - a[..., 0]) / (b[..., 1] - a[..., 1])
    return (np.count_nonzero(crosses & (x < xc), axis=1) % 2).astype(bool)


def intersections(poly: np.ndarray, probe: float) -> np.ndarray:
    """Vertical-section crossings of a closed contour, ascending in y."""
    other = np.roll(poly, -1, axis=0)
    lo = np.minimum(poly[:, 0], other[:, 0])
    hi = np.maximum(poly[:, 0], other[:, 0])
    hit = (probe >= lo) & (probe <= hi) & (poly[:, 0] != other[:, 0])
    if not hit.any():
        return np.empty(0)
    a, b = poly[hit], other[hit]
    t = (probe - a[:, 0]) / (b[:, 0] - a[:, 0])
    return np.sort(a[:, 1] + t * (b[:, 1] - a[:, 1]))


def free_interval(fore: np.ndarray, aft: np.ndarray, probe: float,
                  te_y: float) -> tuple[float, float] | None:
    """The empty vertical interval between two sections nearest the fore trailing edge.

    A pitched flap can overlap the main element in x, so the gap is not "upper surface of
    one minus lower surface of the other": the sections' bodies lie between them. Take every
    crossing, keep intervals whose probe points are outside both contours, and pick the one
    closest to the trailing edge.
    """
    ys = np.unique(np.r_[intersections(fore, probe), intersections(aft, probe)])
    if len(ys) < 2:
        return None
    mids = 0.5 * (ys[:-1] + ys[1:])
    fractions = np.array([.1, .3, .5, .7, .9])
    probes = np.column_stack([np.repeat(probe, len(mids) * len(fractions)),
                              (ys[:-1][:, None] + fractions[None, :]
                               * (ys[1:] - ys[:-1])[:, None]).ravel()])
    free = ~_inside(fore, probes) & ~_inside(aft, probes)
    free = free.reshape(len(mids), len(fractions)).all(axis=1)
    good = np.flatnonzero(free & (ys[1:] - ys[:-1] > 1e-9))
    if not len(good):
        return None
    best = good[np.argmin(np.abs(mids[good] - te_y))]
    return float(ys[best]), float(ys[best + 1])


def _clean(stations, lows, highs, chord: float):
    """Drop stations that are too thin or that graze a surface, and keep long runs."""
    keep = [k for k, (lo, hi) in enumerate(zip(lows, highs))
            if hi - lo >= MIN_WIDTH_C * chord]
    if len(keep) < 3:
        return None
    lo_lim = MARGIN_C * chord
    low = np.array([lows[k] + min(lo_lim, .3 * (highs[k] - lows[k])) for k in keep])
    high = np.array([highs[k] - min(lo_lim, .3 * (highs[k] - lows[k])) for k in keep])
    x = np.array([stations[k] for k in keep])
    # The chosen empty interval can jump to the other side of a section where the two
    # bodies nearly touch (a 0 deg flap sits a few millimetres off the main element).
    # Split at those jumps and keep the longest continuous run.
    centre = .5 * (low + high)
    width = high - low
    runs, start = [], 0
    for k in range(1, len(x)):
        jump = abs(centre[k] - centre[k - 1])
        if jump > .8 * (width[k] + width[k - 1]) / 2 + 2 * lo_lim:
            runs.append((start, k - 1))
            start = k
    runs.append((start, len(x) - 1))
    a, b = max(runs, key=lambda r: (x[r[1]] - x[r[0]], r[1] - r[0]))
    if b - a < 2:
        return None
    return x[a:b + 1], low[a:b + 1], high[a:b + 1]


def _pair(fore: np.ndarray, aft: np.ndarray, chord: float, finish: float) -> Corridor | None:
    start = float(aft[:, 0].min())
    end = float(fore[:, 0].max())
    aft_end = float(aft[:, 0].max())
    te_y = float(fore[np.argmax(fore[:, 0]), 1])
    overlap_end = min(end, aft_end, finish)
    stations, lows, highs = [], [], []
    if overlap_end > start + 1e-6 * chord:
        for probe in np.linspace(start, overlap_end, 41):
            span = free_interval(fore, aft, float(probe), te_y)
            if span is None:
                continue
            stations.append(float(probe))
            lows.append(span[0])
            highs.append(span[1])
    else:
        if finish < start or min(end, aft_end) > start:
            return None
        y1 = float(aft[np.argmin(aft[:, 0]), 1])
        half = np.clip(.22 * (start - end), .012 * chord, .055 * chord)
        for probe in np.linspace(end, start, 9):
            stations.append(float(probe))
            centre = float(np.interp(probe, [end, start], [te_y, y1]))
            lows.append(centre - half)
            highs.append(centre + half)
    cleaned = _clean(stations, lows, highs, chord)
    if cleaned is None:
        return None
    x, low, high = cleaned
    if finish <= x[-1]:
        return Corridor(x, low, high)
    # Continue along the facing side of the aft foil rather than extending the
    # forward-TE direction into the wake. The gap itself determines the side.
    ref = intersections(aft, x[-1])
    if not len(ref):
        return Corridor(x, low, high)
    below = abs(high[-1] - ref[0]) <= abs(low[-1] - ref[-1])
    ext = np.linspace(x[-1], finish, 33)[1:]
    width0 = high[-1] - low[-1]
    tail = []
    for probe in ext:
        cross = intersections(aft, probe)
        if not len(cross):
            break
        skin = cross[0] if below else cross[-1]
        hug = skin + (-1 if below else 1) * MARGIN_C * chord
        t = np.clip((probe - x[-1]) / (.12 * chord), 0., 1.)
        end_t = np.clip((finish - probe) / (.10 * chord), 0., 1.)
        width = (1 - t) * width0 + t * min(width0, .04 * chord) * (.25 + .75 * end_t)
        lo, hi = (hug - width, hug) if below else (hug, hug + width)
        tail.append((probe, lo, hi))
    if not tail:
        return Corridor(x, low, high)
    ex, elo, ehi = np.asarray(tail).T
    return Corridor(np.r_[x, ex], np.r_[low, elo], np.r_[high, ehi])


def band_is_clear(band: Corridor, elements: list[np.ndarray], samples: int = 160) -> bool:
    """True when no point inside the band falls inside an element.

    A tight placement (a flap a few millimetres off the chord line) can leave only a
    hairline gap; there the corridor would graze a wall, so it is dropped instead of
    refining the inside of a section.
    """
    xs = np.linspace(band.x[0], band.x[-1], samples)
    low = np.interp(xs, band.x, band.low)
    high = np.interp(xs, band.x, band.high)
    fractions = np.array([.1, .25, .4, .5, .6, .75, .9])
    pts = np.column_stack([np.repeat(xs, len(fractions)),
                           (low[:, None] + fractions[None, :]
                            * (high - low)[:, None]).ravel()])
    return not any(_inside(poly, pts).any() for poly in elements)


def corridors(elements, box, length_c: float) -> list[Corridor]:
    """Cover neighbouring gaps and extend along the facing side of the aft foil."""
    if len(elements) < 2:
        return []
    chord = float(np.ptp(elements[0][:, 0]))
    if not chord > 0:
        return []
    ordered = sorted(elements, key=lambda e: float(e[:, 0].min()))
    result = []
    for fore, aft in zip(ordered, ordered[1:]):
        end = float(fore[:, 0].max())
        finish = min(end + length_c * chord, float(aft[:, 0].max()), box[2] - .02 * chord)
        band = _pair(fore, aft, chord, finish)
        if band is not None and len(band.x) >= 2 and band_is_clear(band, elements):
            result.append(band)
    return result


def _field_expression(band: Corridor) -> str:
    """A bounded per-station trapezoid, combined with min so the band has no stripe."""
    parts = []
    for x0, x1, lo0, lo1, hi0, hi1 in zip(band.x, band.x[1:], band.low, band.low[1:],
                                           band.high, band.high[1:]):
        t = f'min(max((x-({x0:.10g}))/({x1 - x0:.10g}),0),1)'
        low = f'({lo0:.10g})+({lo1 - lo0:.10g})*{t}'
        high = f'({hi0:.10g})+({hi1 - hi0:.10g})*{t}'
        parts.append(f'max(max(({x0:.10g})-x,x-({x1:.10g})),max(({low})-y,y-({high})))')
    while len(parts) > 1:
        pairs = [f'min({a},{b})' for a, b in zip(parts[::2], parts[1::2])]
        parts = pairs + (parts[-1:] if len(parts) % 2 else [])
    return parts[0]


def add_fields(gmsh, bands: list[Corridor], p, chord: float) -> list[int]:
    """Constrain a target size inside each corridor and grade back to the far-field size.

    A Threshold interpolates SizeMin..SizeMax linearly in distance, and ``s(d) = target +
    (g-1) d`` is exactly a geometric ramp that grows by ``g`` per cell. The old single ramp
    reached max_size over 0.055*chord, i.e. a slope near 1.8 -- a 2.8x jump per cell right
    at the band edge, which is why the cells leaving the layers into the refined channel
    came out an order too large.

    Two ramps, joined where they cross: ``target + k1*d`` near the band (g1 per cell) and a
    steeper ``mid + k2*(d - d1)`` beyond it. A plain Threshold cannot express this -- its
    SizeMax applies everywhere, so a second stage always caps the whole domain -- hence one
    MathEval carrying the piecewise size itself. Chosen so the first rows off the band grow
    at ~1.3 per cell and the far field takes the rest at ~1.8.
    """
    target = p.channel_size_mm
    if not target or not bands:
        return []
    area = sum(float(np.trapezoid(b.high - b.low, b.x)) for b in bands)
    if area / target ** 2 > 150_000:
        # Rather than killing the worker on a stale/very fine saved target, raise it to
        # the finest size the 150,000-cell corridor budget allows and tell the user.
        target = min(p.max_size_mm, float(np.sqrt(area / 150_000)))
        p.channel_size_clamped_mm = target
    k1, k2 = 0.30, 0.80
    mid = min(p.max_size_mm, 4. * target)
    d1 = max((mid - target) / k1, 1e-6)
    field = gmsh.model.mesh.field
    result = []
    for band in bands:
        # Inside the band the distance expression goes negative (it is the distance to the
        # nearest edge), so the size must be clamped from below or gmsh reads a negative
        # target and meshes the whole corridor at min_size.
        distance = f'max(({_field_expression(band)}),0)'
        size = field.add('MathEval')
        near = f'{target:.10g}+{k1:.10g}*({distance})'
        far = f'{mid:.10g}+{k2:.10g}*(({distance})-{d1:.10g})'
        field.setString(size, 'F',
                        f'min({p.max_size_mm:.10g},max({target:.10g},max({near},{far})))')
        result.append(size)
    return result
