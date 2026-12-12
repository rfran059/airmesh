"""Linear thin-airfoil theory for an isolated two-dimensional section."""
from math import atan2, degrees, pi, radians

import numpy as np


def section_lift(camber_mm) -> dict[str, float]:
    """Estimate lift from ordered LE-to-TE camber points in the placed frame.

    Flow is along global +x. Positive aerodynamic incidence is nose-up, so
    it is the negative of the LE-to-TE chord angle in the placement view.

    Flags in the result:
    ``within_linear_range`` is True when the *effective* incidence
    ``alpha - alpha_L0`` is within +/-15 deg, which is the range linear theory
    actually assumes; camber alone is reported separately as ``high_camber``
    (|alpha_L0| > 15 deg) so a highly cambered section is not mistaken for a
    steeply pitched one.
    """
    points = np.asarray(camber_mm, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("thin-airfoil analysis needs finite LE-to-TE camber coordinates")
    relative = points - points[0]
    chord = relative[-1]
    length = float(np.linalg.norm(chord))
    if length <= 0:
        raise ValueError("thin-airfoil analysis needs a positive chord")
    tangent = chord / length
    normal = np.array([-tangent[1], tangent[0]])
    x = relative @ tangent / length
    z = relative @ normal / length
    dx = np.diff(x)
    if np.any(dx <= 0):
        raise ValueError("camber stations must increase along the chord")
    # x/c = (1-cos(theta))/2. Each piecewise-linear camber segment has
    # constant dz/dx, so integrate (1-cos(theta)) exactly on that segment.
    theta = np.arccos(np.clip(1 - 2*x, -1, 1))
    theta[0], theta[-1] = 0, pi
    alpha_zero = float(np.dot(np.diff(z)/dx, np.diff(theta - np.sin(theta))) / pi)
    alpha = -atan2(chord[1], chord[0])
    cl = 2*pi*(alpha-alpha_zero)
    # Linear theory is valid for small *effective* incidence, alpha - alpha_L0.
    # Camber enters through alpha_L0, so a highly cambered section is flagged by
    # its alpha_L0 magnitude separately (``high_camber``) and is not silently
    # conflated with a steeply pitched section.
    effective = float(alpha - alpha_zero)
    linear = abs(effective) <= radians(15)
    high_camber = abs(alpha_zero) > radians(15)
    return {"cl": cl, "downforce_coefficient": -cl, "alpha_deg": degrees(alpha),
            "zero_lift_alpha_deg": degrees(alpha_zero),
            "effective_alpha_deg": degrees(effective),
            "chord_mm": length,
            "within_linear_range": bool(linear),
            "high_camber": bool(high_camber),
            "camber_pct": float(np.abs(z).max())*100}
