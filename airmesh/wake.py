"""Wake refinement shape helpers shared by the mesher and size-map preview."""

from __future__ import annotations

import math

LEGACY_FLARE_PER_CHORD = 0.10
MIN_WAKE_LENGTH_C = 1e-3
MAX_WAKE_LENGTH_C = 20.0
MAX_WAKE_START_C = 5.0
MIN_WAKE_WIDTH_C = 1e-4


def resolve_widths(wake_length_c: float, wake_width_c: float = 0.25,
                   wake_width_start_c: float | None = None,
                   wake_width_end_c: float | None = None) -> tuple[float, float]:
    """Return (start, end) half-widths in main chords.

    Explicit values win. With neither supplied, the historical single-width
    behaviour is preserved: the half-width grows by 0.10 per chord downstream
    (the old mesher's ``w0 + 0.10 * u``). With only a start width supplied,
    that same linear flare is used from the start width.
    """
    w0 = wake_width_c if wake_width_start_c is None else wake_width_start_c
    if wake_width_end_c is not None:
        w1 = wake_width_end_c
    else:
        w1 = float(w0) + LEGACY_FLARE_PER_CHORD * float(wake_length_c)
    return float(w0), float(w1)


def validate(length_c: float, start_c: float, wake_width_c: float = 0.25,
             width_start_c: float | None = None,
             width_end_c: float | None = None,
             *, ratio: float = 0.25, shift_deg: float = 0.0) -> None:
    explicit = start_c != 0.0 or width_start_c is not None or width_end_c is not None
    if not math.isfinite(length_c) or length_c < (0.0 if not explicit else MIN_WAKE_LENGTH_C):
        if not explicit:
            raise ValueError("Wake length must be finite and non-negative")
        raise ValueError(
            f"Wake length must be between {MIN_WAKE_LENGTH_C:g} and {MAX_WAKE_LENGTH_C:g} main chords")
    if explicit:
        if not MIN_WAKE_LENGTH_C <= length_c <= MAX_WAKE_LENGTH_C:
            raise ValueError(
                f"Wake length must be between {MIN_WAKE_LENGTH_C:g} and {MAX_WAKE_LENGTH_C:g} main chords")
        if not math.isfinite(start_c) or not -MAX_WAKE_START_C <= start_c <= MAX_WAKE_START_C:
            raise ValueError(
                f"Wake start offset must be between -{MAX_WAKE_START_C:g} and {MAX_WAKE_START_C:g} main chords")
    if not math.isfinite(start_c):
        raise ValueError("Wake start offset must be finite")
    if not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError("Wake cell size ratio must be finite and positive, at most 1")
    if not math.isfinite(shift_deg):
        raise ValueError("Wake shift angle must be finite")
    w0, w1 = resolve_widths(length_c, wake_width_c, width_start_c, width_end_c)
    if not math.isfinite(w0) or not math.isfinite(w1) or w0 < 0 or w1 < 0:
        raise ValueError("Wake start and end half-widths must be finite and non-negative")
    if explicit:
        for width in (w0, w1):
            if 0 < width < MIN_WAKE_WIDTH_C:
                raise ValueError(
                    f"Non-zero wake half-widths must be at least {MIN_WAKE_WIDTH_C:g} main chords")
        if w0 == 0 and w1 == 0:
            raise ValueError("Wake start and end half-widths cannot both be zero")


def _opt_float(mapping: dict, key: str) -> float | None:
    value = mapping.get(key)
    return None if value is None else float(value)


def _flag(value, default: bool = False) -> bool:
    """Boolean coercion shared by the runner and size-map API paths."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("", "0", "false", "no", "off"):
            return False
    return bool(value)


def parse_wake(mesh_block: dict, *, default_ratio: float = 0.25) -> dict:
    """Parse and validate wake controls from a ``mesh`` payload block."""
    enabled = _flag(mesh_block.get("wake"))
    length_c = float(mesh_block.get("wake_length_c", 2.0))
    start_c = float(mesh_block.get("wake_start_c", 0.0))
    width_c = float(mesh_block.get("wake_width_c", 0.25))
    width_start_c = _opt_float(mesh_block, "wake_width_start_c")
    width_end_c = _opt_float(mesh_block, "wake_width_end_c")
    ratio = float(mesh_block.get("wake_ratio", default_ratio))
    shift_deg = float(mesh_block.get("wake_shift_deg", 0.0))
    if enabled:
        validate(length_c, start_c, width_c, width_start_c, width_end_c,
                 ratio=ratio, shift_deg=shift_deg)
    return {
        "wake": enabled,
        "length_c": length_c,
        "start_c": start_c,
        "width_c": width_c,
        "width_start_c": width_start_c,
        "width_end_c": width_end_c,
        "ratio": ratio,
        "shift_deg": shift_deg,
    }
