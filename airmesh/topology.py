"""The gmsh topologies behind one interface.

``quad``       quad boundary layers + a recombined (Blossom) quad-dominant core.
``tri``        quad boundary layers + an isotropic triangular core.
``cgrid``      structured wall strips, radial tail fans and nose guides, then a
               triangular core outside all interface rings.
``cgrid_quad`` the same structured blocks with a recombined quad-dominant core.

``quad`` and ``tri`` are configured on a gmsh session (:func:`configure`).
C-grid blocking is analytic (:mod:`airmesh.cgrid`). The legacy all-structured
O-grid was removed: its shell blending could not produce a valid grid, and the
C-grid replaces it with a blocking that actually conforms.
"""

from __future__ import annotations

MAX_ELEMENTS = 7
CGRID_MODES = ("cgrid", "cgrid_quad", "cgrid_blocks")


def validate_element_count(mode: str, count: int) -> None:
    if mode == "cgrid_blocks" and count != 1:
        raise ValueError("Structured quad blocks require a single element. Choose another topology for multiple elements.")
TOPOLOGIES = ("quad", "tri", *CGRID_MODES)


# --------------------------------------------------------------------------
# gmsh topologies
# --------------------------------------------------------------------------
def configure(gmsh, params) -> None:
    """Mesh options for the unstructured topologies (call before generate)."""
    quad = params.topology == "quad"
    gmsh.option.setNumber("Mesh.Algorithm", 8 if quad else 6)
    gmsh.option.setNumber("Mesh.RecombineAll", 1 if quad else 0)
    if quad:
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
    gmsh.option.setNumber("Mesh.BoundaryLayerFanElements", int(params.bl_fan_elements))


def optimize(gmsh, topology: str) -> list[str]:
    """Smoothing passes; returns the names actually applied."""
    wanted = ("Laplace2D", "Laplace2D") if topology == "quad" else ("Laplace2D",)
    done = []
    for name in wanted:
        try:
            gmsh.model.mesh.optimize(name)
            done.append(name)
        except Exception:
            pass
    return done
