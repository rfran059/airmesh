"""Replayable Fluent 2026 R1 journal for an Airmesh 2D solver mesh."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .export_fluent import normalize_mode
from .sizing import Flow

DEFAULT_ITERATIONS = 300
# Inlet/outlet boundary values. Fluent's TUI takes turbulence intensity in percent
# ("turb-intensity 1" stores an intensity of 0.01 in the case).
DEFAULT_TURBULENCE_INTENSITY_PCT = 1.0
DEFAULT_TURBULENT_VISCOSITY_RATIO = 10.0
MAX_TURBULENCE_INTENSITY_PCT = 50.0
MAX_TURBULENT_VISCOSITY_RATIO = 1000.0


def _number(value: float) -> str:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Fluent freestream values must be finite and positive")
    return format(value, ".15g")


def _turbulence_value(raw, default: float, label: str, upper: float) -> float:
    """One positive, finite turbulence input; absent/null means the documented default."""
    if raw is None:
        return float(default)
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be a number, not a boolean")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number") from exc
    if not math.isfinite(value) or not 0 < value <= upper:
        raise ValueError(f"{label} must be greater than 0 and at most {upper:g}")
    return value


def parse_turbulence(flow: dict | None) -> tuple[float, float]:
    """(turbulence intensity %, turbulent viscosity ratio) from a payload's flow block.

    Absent keys keep the historical 1 % / 10 defaults so older payloads render
    the same journal they always did.
    """
    cfg = flow if isinstance(flow, dict) else {}
    intensity = _turbulence_value(cfg.get("turbulence_intensity_pct"),
                                  DEFAULT_TURBULENCE_INTENSITY_PCT,
                                  "flow.turbulence_intensity_pct",
                                  MAX_TURBULENCE_INTENSITY_PCT)
    ratio = _turbulence_value(cfg.get("turbulent_viscosity_ratio"),
                              DEFAULT_TURBULENT_VISCOSITY_RATIO,
                              "flow.turbulent_viscosity_ratio",
                              MAX_TURBULENT_VISCOSITY_RATIO)
    return intensity, ratio


def _path(path: Path) -> str:
    text = path.as_posix()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError("Fluent journal paths must not contain control characters")
    return json.dumps(text, ensure_ascii=False)


def render(mesh: Path, result_stem: Path, flow: Flow, boundary_mode: str,
           *, iterations: int = DEFAULT_ITERATIONS,
           turbulence_intensity_pct: float = DEFAULT_TURBULENCE_INTENSITY_PCT,
           turbulent_viscosity_ratio: float = DEFAULT_TURBULENT_VISCOSITY_RATIO) -> str:
    """Load, configure, initialize, solve and save, leaving Fluent open.

    The original absolute path binds a downloaded journal to its own job's mesh.
    In a moved package, launch Fluent with the package as its working directory.
    """
    if type(iterations) is not int or not 1 <= iterations <= 10_000:
        raise ValueError("Fluent iteration cap must be an integer in 1..10000")
    mode = normalize_mode(boundary_mode)
    intensity = _turbulence_value(turbulence_intensity_pct, DEFAULT_TURBULENCE_INTENSITY_PCT,
                                  "turbulence intensity", MAX_TURBULENCE_INTENSITY_PCT)
    ratio = _turbulence_value(turbulent_viscosity_ratio, DEFAULT_TURBULENT_VISCOSITY_RATIO,
                              "turbulent viscosity ratio", MAX_TURBULENT_VISCOSITY_RATIO)
    speed, rho, viscosity = map(_number, (flow.U, flow.rho, flow.viscosity()))
    turbulence = f"turb-intensity {format(intensity, '.15g')} turb-viscosity-ratio {format(ratio, '.15g')}"
    lines = [
        "; Airmesh | Fluent 2026 R1 | fresh 2D double-precision solver (2ddp)",
        f"; Steady, isothermal air, SST k-omega, {format(intensity, '.15g')}% turbulence/"
        f"{format(ratio, '.15g')} viscosity ratio.",
        "; Freestream normal to the left inlet (+X); AoA is in the mesh geometry.",
        "; The iteration cap starts a run; it is not a convergence guarantee.",
        "; If the original mesh path is gone, launch Fluent in the bundle folder.",
        '(define airmesh-previous-error-mode *cx-exit-on-error*)',
        '(set! *cx-exit-on-error* #t)',
        '/file/set-tui-version "26.1"',
        f'(define airmesh-original-mesh {_path(mesh)})',
        '(define airmesh-original? (file-exists? airmesh-original-mesh))',
        ('(define airmesh-mesh (if airmesh-original? airmesh-original-mesh '
         f'{_path(Path(mesh.name))}))'),
        '(ti-menu-load-string (format #f "/file/read-case ~s" airmesh-mesh))',
        '/mesh/check',
        '/define/models/viscous/kw-sst yes',
        f'/define/materials/change-create air air yes constant {rho} no no yes constant {viscosity} no no no',
        ('/define/boundary-conditions/set/velocity-inlet inlet () '
         f'vmag no {speed} {turbulence} quit'),
        ('/define/boundary-conditions/set/pressure-outlet outlet () '
         f'gauge-pressure no 0 {turbulence} quit'),
    ]
    if mode == "ground_effect":
        lines.append('/define/boundary-conditions/set/wall bottom () '
                     f'motion-bc yes motion-bc-moving vmag no {speed} ni 1 nj 0 quit')
    lines.extend([
        '/solve/initialize/hyb-initialization',
        f'/solve/iterate {iterations}',
        ('(define airmesh-stem (if airmesh-original? '
         f'{_path(result_stem)} {_path(Path(result_stem.name))}))'),
        '(define (airmesh-available-stem n)',
        '  (let ((stem (if (= n 0) airmesh-stem (format #f "~a-~a" airmesh-stem n))))',
        '    (if (or (file-exists? (string-append stem ".cas.h5"))',
        '            (file-exists? (string-append stem ".dat.h5")))',
        '        (airmesh-available-stem (+ n 1)) stem)))',
        '(ti-menu-load-string (format #f "/file/write-case-data ~s"',
        '                             (string-append (airmesh-available-stem 0) ".cas.h5")))',
        '(set! *cx-exit-on-error* airmesh-previous-error-mode)',
    ])
    return "\n".join(lines) + "\n"
