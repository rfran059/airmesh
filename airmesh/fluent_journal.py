"""Replayable Fluent 2026 R1 journal for an Airmesh 2D solver mesh."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .export_fluent import normalize_mode
from .sizing import Flow

DEFAULT_ITERATIONS = 300


def _number(value: float) -> str:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Fluent freestream values must be finite and positive")
    return format(value, ".15g")


def _path(path: Path) -> str:
    text = path.as_posix()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError("Fluent journal paths must not contain control characters")
    return json.dumps(text, ensure_ascii=False)


def render(mesh: Path, result_stem: Path, flow: Flow, boundary_mode: str,
           *, iterations: int = DEFAULT_ITERATIONS) -> str:
    """Load, configure, initialize, solve and save, leaving Fluent open.

    The original absolute path binds a downloaded journal to its own job's mesh.
    In a moved package, launch Fluent with the package as its working directory.
    """
    if type(iterations) is not int or not 1 <= iterations <= 10_000:
        raise ValueError("Fluent iteration cap must be an integer in 1..10000")
    mode = normalize_mode(boundary_mode)
    speed, rho, viscosity = map(_number, (flow.U, flow.rho, flow.viscosity()))
    lines = [
        "; Airmesh | Fluent 2026 R1 | fresh 2D double-precision solver (2ddp)",
        "; Steady, isothermal air, SST k-omega, 1% turbulence/10 viscosity ratio.",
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
         f'vmag no {speed} turb-intensity 1 turb-viscosity-ratio 10 quit'),
        ('/define/boundary-conditions/set/pressure-outlet outlet () '
         'gauge-pressure no 0 turb-intensity 1 turb-viscosity-ratio 10 quit'),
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
