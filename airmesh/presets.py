"""Shared boundary-mode, Fluent zone-type and turbulence presets.

One source of truth for the lateral boundary presets (mesh geometry + Fluent
zone types + settings documentation) and the turbulence demo presets, so the
exporter, journal, runner and settings record cannot drift apart.
"""
from __future__ import annotations

BOUNDARY_MODES = ("free_air", "ground_effect", "wind_tunnel")

# (numeric face BC type, Fluent zone type string) for the named standard zones.
BC_CODES = {
    "interior": (2, "interior"),
    "inlet": (10, "velocity-inlet"),
    "outlet": (5, "pressure-outlet"),
}

# Domain presets for the lateral boundaries (top/bottom).  The mesh geometry is
# identical; only the zone types written for the Fluent export change.
MODE_BC = {
    "free_air": {"top": (7, "symmetry"), "bottom": (7, "symmetry")},
    "ground_effect": {"top": (7, "symmetry"), "bottom": (3, "wall")},
    "wind_tunnel": {"top": (3, "wall"), "bottom": (3, "wall")},
}

BOUNDARY_LABELS = {
    "free_air": "free air — symmetry top and bottom",
    "ground_effect": "ground effect — moving wall bottom, symmetry top",
    "wind_tunnel": "wind tunnel — no-slip walls top and bottom",
}

BOUNDARY_ZONES = {
    "free_air": ("symmetry", "symmetry"),
    "ground_effect": ("symmetry", "moving wall"),
    "wind_tunnel": ("no-slip wall", "no-slip wall"),
}

TURBULENCE_PRESETS = (
    ("Front wing — clean air", 1.0, 10.0),
    ("Rear wing — wake air", 4.0, 15.0),
)

# Inlet/outlet boundary values. Fluent's TUI takes turbulence intensity in percent
# ("turb-intensity 1" stores an intensity of 0.01 in the case).
DEFAULT_TURBULENCE_INTENSITY_PCT = 1.0
DEFAULT_TURBULENT_VISCOSITY_RATIO = 10.0
MAX_TURBULENCE_INTENSITY_PCT = 50.0
MAX_TURBULENT_VISCOSITY_RATIO = 1000.0


def normalize_mode(mode) -> str:
    """Canonical boundary preset name; absent/blank means the historical free air."""
    if mode is None or mode == "":
        return "free_air"
    if not isinstance(mode, str) or mode not in MODE_BC:
        raise ValueError(
            f"boundary_mode must be one of {', '.join(BOUNDARY_MODES)}; got {mode!r}")
    return mode
