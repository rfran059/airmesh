"""The five C-grid topologies behind one interface.

Every topology builds the structured wall strips, radial tail fans and nose
guides as geometry (the C-grid blocking in :mod:`airmesh.cgrid`), so the
inflation stack, the wake channel and the core interface are real geometry
boundaries instead of a gmsh BoundaryLayer field. The topology selects what
fills the core outside the interface rings:

``triangular``     an isotropic triangular core (gmsh Frontal-Delaunay).
``quadrilateral``  a recombined quad-dominant core (Frontal-Delaunay for quads
                   or Delaunay + Blossom full-quad recombination).
``polyhedral``     the triangular core agglomerated into 4-8 sided convex
                   polygons (:mod:`airmesh.polycore`), written as Gmsh polygon
                   elements (MSH 4.2, type 34) and Fluent 2D polyhedral cells.
``hexagonal``      a hexagon-dominant dual of the recombined quad core
                   (:mod:`airmesh.hexcore`): every quad is triangulated with its
                   diagonal chosen to make interior vertices valence 6, then each
                   primal vertex becomes one convex 4-8 sided dual cell. Written
                   as MSH 4.2 polygons / Fluent polyhedral cells like polyhedral.
``hex_penta``      the hexagonal dual with an experimental, quality-first
                   geometry pass on shared core vertices (:mod:`airmesh.hexpenta`).

The legacy unstructured ``quad``/``tri`` modes (gmsh BoundaryLayer field) and
the single-element mapped ``cgrid_blocks`` mode were removed in 5.0: the
former were always promoted to the C-grid modes by the default geometry-layer
setting, and the latter only worked for one airfoil. Their names are accepted
as aliases where an old payload still uses them, except ``cgrid_blocks``.
"""

from __future__ import annotations

MAX_ELEMENTS = 7
TOPOLOGIES = ("triangular", "quadrilateral", "hexagonal", "polyhedral", "hex_penta")
CGRID_MODES = TOPOLOGIES

# Old payload / script names kept as aliases; they map onto the C-grid mode
# with the same cell type (the old quad/tri modes ended up C-grid builds once
# geometry layers were on by default).
_ALIASES = {
    "cgrid": "triangular",
    "tri": "triangular",
    "cgrid_quad": "quadrilateral",
    "quad": "quadrilateral",
    "cgrid_poly": "polyhedral",
    "poly": "polyhedral",
    "cgrid_hex": "hexagonal",
    "hex": "hexagonal",
}
_REMOVED = {
    "cgrid_blocks": ("The structured all-quad blocks topology was removed in 5.0; "
                     "choose 'quadrilateral' (C-grid + quad-dominant core) instead."),
}


def canonical(name: str) -> str:
    """Canonical topology name; old names map onto their C-grid successor."""
    if name in TOPOLOGIES:
        return name
    if name in _REMOVED:
        raise ValueError(_REMOVED[name])
    if name in _ALIASES:
        return _ALIASES[name]
    raise ValueError(f"topology must be one of {', '.join(TOPOLOGIES)}; got {name!r}")


def validate_element_count(mode: str, count: int) -> None:
    """Every C-grid topology builds a stack of 1..MAX_ELEMENTS elements."""
    canonical(mode)
    if not 1 <= count <= MAX_ELEMENTS:
        raise ValueError(f"C-grid requires 1 to {MAX_ELEMENTS} elements")
