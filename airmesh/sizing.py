"""Boundary-layer sizing: y+ <-> first-layer height, growth, totals.

Both directions are supported and must round-trip:

* mode ``yplus``  : freestream state + target y+ -> first-layer height
* mode ``height`` : first-layer height -> resulting y+

Turbulent flat-plate local skin friction (Schlichting):

    Cf = 0.0592 * Re_x ** -0.2

which is the correlation Fluent's own y+ guide uses for first-cell estimation.
Everything is SI internally; lengths are reported in mm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Flow:
    """Freestream state. Air defaults; give ``mu`` to override Sutherland."""

    U: float = 50.0            # m/s
    rho: float = 1.225         # kg/m^3
    T_c: float = 15.0          # deg C, used when mu is None
    mu: float | None = None    # Pa.s
    chord_mm: float = 240.5    # reference chord (a single element)

    def viscosity(self) -> float:
        if self.mu is not None:
            return self.mu
        try:
            t_k = float(self.T_c) + 273.15
        except (TypeError, ValueError) as exc:
            raise ValueError("air temperature must be a finite number") from exc
        return sutherland(t_k)


def _positive(name: str, value) -> float:
    """Finite positive float or ValueError (bad types must not leak TypeError)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive number")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not np.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be a positive number")
    return out


def sutherland(T_k: float) -> float:
    """Sutherland's law for air viscosity, Pa.s."""
    if not np.isfinite(T_k) or T_k <= 0:
        raise ValueError("air temperature in kelvin must be finite and positive")
    return 1.458e-6 * T_k ** 1.5 / (T_k + 110.4)


def skin_friction(re: float) -> float:
    """Turbulent flat-plate local skin friction coefficient."""
    if re <= 0:
        raise ValueError("Reynolds number must be positive")
    return 0.0592 * re ** -0.2


@dataclass
class Sizing:
    mode: str
    dy1_mm: float
    y_plus: float
    re_chord: float
    cf: float
    tau_w: float
    u_tau: float
    layers: int
    growth: float
    total_mm: float
    last_layer_mm: float
    first_aspect: float | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode, "dy1_mm": round(self.dy1_mm, 6), "y_plus": round(self.y_plus, 4),
            "re_chord": round(self.re_chord, 1), "cf": self.cf, "tau_w": round(self.tau_w, 4),
            "u_tau": round(self.u_tau, 5), "layers": self.layers, "growth": self.growth,
            "total_mm": round(self.total_mm, 6), "last_layer_mm": round(self.last_layer_mm, 6),
            "first_aspect": None if self.first_aspect is None else round(self.first_aspect, 2),
            "notes": self.notes,
        }


def solve(
    flow: Flow, *, mode: str = "yplus", y_plus: float = 1.0,
    dy1_mm: float | None = None, layers: int = 15, growth: float = 1.2,
    surface_spacing_mm: float | None = None, cf: float | None = None,
) -> Sizing:
    """Solve the inflation sizing in either direction.

    ``mode='yplus'`` needs ``y_plus``; ``mode='height'`` needs ``dy1_mm``.
    """
    # Reject non-physical inputs as ValueError (the API maps that to a 400): a zero
    # density used to surface as a ZeroDivisionError traceback, and a negative y+
    # quietly produced a negative first-layer height.  Non-numeric values (None,
    # strings, bools) must also raise ValueError, never TypeError.
    rho = _positive("density", flow.rho)
    chord_mm = _positive("chord_mm", flow.chord_mm)
    u = _positive("freestream velocity", flow.U)
    mu = _positive("viscosity", flow.viscosity())
    nu = mu / rho
    chord_m = chord_mm / 1000.0
    re_chord = u * chord_m / nu

    if cf is None:
        cf_used = skin_friction(re_chord)
    else:
        if isinstance(cf, bool):
            raise ValueError("skin-friction coefficient must be finite and positive")
        try:
            cf_used = float(cf)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "skin-friction coefficient must be finite and positive") from exc
        if not np.isfinite(cf_used) or cf_used <= 0:
            raise ValueError("skin-friction coefficient must be finite and positive")
    tau_w = 0.5 * rho * u * u * cf_used
    u_tau = float(np.sqrt(tau_w / rho))
    if u_tau <= 0:
        raise ValueError("u_tau is zero: check velocity/density")

    if mode == "yplus":
        y_plus = _positive("y_plus", y_plus)
        dy1_m = y_plus * nu / u_tau
        yp = float(y_plus)
    elif mode == "height":
        if dy1_mm is None:
            raise ValueError("mode='height' requires dy1_mm")
        dy1_mm = _positive("first-layer height", dy1_mm)
        dy1_m = dy1_mm / 1000.0
        yp = dy1_m * u_tau / nu
    else:
        raise ValueError(f"unknown mode {mode!r}")

    if isinstance(layers, bool) or not isinstance(layers, (int, np.integer)):
        raise ValueError("layers must be an integer >= 1")
    layers = int(layers)
    if layers < 1:
        raise ValueError("layers must be >= 1")
    if isinstance(growth, bool):
        raise ValueError("growth must be in (1, 3]")
    try:
        growth = float(growth)
    except (TypeError, ValueError) as exc:
        raise ValueError("growth must be in (1, 3]") from exc
    if not np.isfinite(growth) or not 1.0 < growth <= 3.0:
        raise ValueError("growth must be in (1, 3]")

    total_m = dy1_m * (growth ** layers - 1.0) / (growth - 1.0)
    last_m = dy1_m * growth ** (layers - 1)

    notes: list[str] = []
    aspect = None
    if surface_spacing_mm is not None:
        surface_spacing_mm = _positive("surface_spacing_mm", surface_spacing_mm)
        aspect = (surface_spacing_mm / 1000.0) / dy1_m
        # A y+ ~ 1 wall cell is ~100-300x longer than it is thick; that is correct, not a
        # defect. Only warn where the transition to the core actually gets hard.
        if aspect > 1000:
            notes.append(f"first-layer aspect ratio {aspect:.0f}:1 — very high; the wall "
                         "cells get this shape from y+ and surface spacing. Raise the first "
                         "height or use fewer surface points if the core transition struggles")
    return Sizing(
        mode=mode, dy1_mm=dy1_m * 1000.0, y_plus=yp, re_chord=re_chord, cf=cf_used,
        tau_w=tau_w, u_tau=u_tau, layers=layers, growth=growth,
        total_mm=total_m * 1000.0, last_layer_mm=last_m * 1000.0,
        first_aspect=aspect, notes=notes,
    )


def solve_elements(flow: Flow, chords_mm: list[float], **kwargs) -> list[Sizing]:
    """Solve one inflation stack per element, each at its own chord Reynolds number.

    ``Re_c = U c / nu`` uses that element's chord, so a shorter flap runs at a
    lower Reynolds number, higher skin friction and so a slightly *thinner*
    first layer for the same target y+. Measured at 30 m/s: 100 mm → Re 205k,
    Cf 0.00513, dy1 0.007694 mm; 70 mm → Re 144k, Cf 0.00551, dy1 0.007424 mm
    (×0.965 = (0.7)^0.1, since ``Cf ~ Re^-0.2`` and ``dy1 ~ Cf^-0.5``).
    Small, but it keeps y+ consistent on every element instead of letting the
    smaller one run below target.

    In ``mode='height'`` the first-layer height is the input, so a sequence for
    ``dy1_mm`` gives each element its *own* layer thickness (its y+ then follows
    from its own chord). A single number is shared by every element, which is why
    the height-mode panel used to print the same value N times.
    """
    dy1 = kwargs.get("dy1_mm")
    series = isinstance(dy1, (list, tuple))
    if series and len(dy1) != len(chords_mm):
        raise ValueError("dy1_mm has one value per element")
    out = []
    for index, chord in enumerate(chords_mm):
        element_flow = Flow(U=flow.U, rho=flow.rho, T_c=flow.T_c, mu=flow.mu,
                            chord_mm=_positive("chord_mm", chord))
        call = dict(kwargs)
        if series:
            if dy1[index] is None:
                raise ValueError("every element needs a first-layer height in height mode")
            call["dy1_mm"] = float(dy1[index])
        out.append(solve(element_flow, **call))
    return out


def time_step_reference(U: float, length_mm: float, *, steps_per_pass: int = 100,
                        passes_to_flush: int = 10) -> dict:
    """Reference transient time-step scales from stack length and airspeed.

    Not used by the steady journal — it is a planning readout: one convective
    pass over the placed stack takes ``L / U``; stepping that pass in
    ``steps_per_pass`` equal steps (100 gives 0.01 L/U, a common URANS starting
    point) gives ``dt = L / (U * steps_per_pass)``; flushing the domain takes
    roughly ``passes_to_flush`` passes.
    """
    if not (np.isfinite(U) and U > 0):
        raise ValueError("freestream velocity must be a positive number")
    if not (np.isfinite(length_mm) and length_mm > 0):
        raise ValueError("stack length must be a positive number")
    if type(steps_per_pass) is not int or steps_per_pass < 1:
        raise ValueError("steps per pass must be a positive integer")
    if type(passes_to_flush) is not int or passes_to_flush < 1:
        raise ValueError("passes to flush must be a positive integer")
    convective = (length_mm / 1000.0) / float(U)
    return {
        "U": float(U),
        "length_mm": float(length_mm),
        "steps_per_pass": steps_per_pass,
        "convective_time_s": convective,
        "suggested_dt_s": convective / steps_per_pass,
        "flush_time_s": convective * passes_to_flush,
    }
