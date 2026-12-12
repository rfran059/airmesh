"""Where results land.

One place that decides the folder tree, so single runs, sweeps and the Fluent
copies cannot drift apart:

    <root>/mesh/<case>.msh              a normal run (or a sweep case)
    <root>/fluent/<case>_fluent.msh     the same case in Fluent's 2D format
    <root>/mesh/<label>/                one labelled folder per parametric sweep
    <root>/fluent/<label>/
    <root>/mesh/<label>/manifest.csv    the sweep's index

``layout`` is opt-in: a payload without it keeps the flat behaviour the app had
before (mesh written straight into the chosen directory), so old scripts and
saved runs still land where they used to.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

KINDS = ("mesh", "fluent")
MAX_SEGMENT = 90


def _safe(segment: str) -> str:
    """One filesystem-safe path segment: no separators, no traversal, no dotfiles."""
    text = str(segment).strip()
    for bad in ("/", "\\", ":", "*", "?", '"', "<", ">", "|", "\0"):
        text = text.replace(bad, "_")
    text = text.replace(" ", "_")
    text = "_".join(part for part in text.split(".") if part) if text.startswith(".") else text
    while ".." in text:
        text = text.replace("..", ".")
    text = text.strip(" .")
    if not text:
        raise ValueError("output name is empty after sanitising")
    return text[:MAX_SEGMENT]


def _number(value: float) -> str:
    """0.0 -> 0p0, -2.5 -> m2p5: readable and safe on every filesystem."""
    text = f"{float(value):g}".replace("-", "m").replace(".", "p")
    return text


def layout(root: str | Path, kind: str = "mesh") -> Path:
    """``<root>/mesh`` or ``<root>/fluent``, created on demand."""
    if kind not in KINDS:
        raise ValueError(f"unknown output kind {kind!r}; expected one of {KINDS}")
    path = Path(root).expanduser().resolve() / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def sweep_label(knob: str, start: float, stop: float, step: float) -> str:
    """``sweep_stack_aoa_0p0_to_10p0_step2p5`` — obvious in a file browser."""
    return _safe(f"sweep_{knob}_{_number(start)}_to_{_number(stop)}_step{_number(step)}")


def sweep_dirs(root: str | Path, knob: str, start: float, stop: float,
               step: float) -> tuple[Path, Path]:
    """(mesh, fluent) folders for one sweep, created on demand."""
    label = sweep_label(knob, start, stop, step)
    mesh = layout(root, "mesh") / label
    fluent = layout(root, "fluent") / label
    mesh.mkdir(parents=True, exist_ok=True)
    fluent.mkdir(parents=True, exist_ok=True)
    return mesh, fluent


def case_name(base: str, index: int, knob: str, value: float) -> str:
    """``BE122_case03_stack_aoa_p2p5`` — the case's file stem inside a sweep.

    The case index/knob/value suffix is what makes the file unique, so it is
    reserved room first: a 90-character base used to be truncated *after* the
    suffix and every case in the sweep collapsed onto the same name.
    """
    suffix = f"_case{index + 1:02d}_{_safe(knob)}_{_number(value)}"
    room = max(1, MAX_SEGMENT - len(suffix))
    stem = _safe(base)[:room]
    return _safe(f"{stem}{suffix}")


def fluent_name(stem: str) -> str:
    return f"{stem}_fluent.msh"


@dataclass(frozen=True)
class Plan:
    """Resolved destinations for one run."""

    base: str
    mesh_dir: Path
    fluent_dir: Path
    want_fluent: bool
    labelled: bool = False

    @property
    def msh(self) -> Path:
        return self.mesh_dir / f"{self.base}.msh"

    @property
    def fluent_msh(self) -> Path:
        return self.fluent_dir / fluent_name(self.base)


def resolve(payload: dict) -> Plan:
    """Read a job payload's ``output`` block into a Plan.

    Explicit ``mesh_dir``/``fluent_dir`` win (a sweep sets both), then
    ``layout == "standard"``, then the legacy flat folder.
    """
    block = payload.get("output") or {}
    base = _safe(block.get("base_name") or "airfoil")
    root = Path(block.get("dir") or ".").expanduser().resolve()
    if block.get("mesh_dir") or block.get("fluent_dir"):
        mesh = Path(block.get("mesh_dir") or root).expanduser().resolve()
        fluent = Path(block.get("fluent_dir") or (mesh.parent / "fluent")).expanduser().resolve()
    elif block.get("layout") == "standard":
        mesh, fluent = layout(root, "mesh"), layout(root, "fluent")
    else:
        mesh = root
        fluent = root
    mesh.mkdir(parents=True, exist_ok=True)
    if block.get("fluent"):
        fluent.mkdir(parents=True, exist_ok=True)
    return Plan(base=base, mesh_dir=mesh, fluent_dir=fluent,
                want_fluent=bool(block.get("fluent")),
                labelled=bool(block.get("mesh_dir") or block.get("fluent_dir")
                              or block.get("layout") == "standard"))
