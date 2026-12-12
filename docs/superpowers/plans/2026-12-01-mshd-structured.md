# MSHD structured mesh implementation plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans. The operator asked for implementation without design checkpoints.

**Goal:** Export a passing, conforming, all-quad structured mesh for the actual MSHD profile at the existing settings and remove the top-edge spacing step.

**Architecture:** Keep the exact inflation strip and angular TE fan. Replace the independent straight-sided fan search in `airmesh/cgrid_blocks.py` with a single periodic logical grid divided into five blocks. Map the inner ring normally at first, then bend rails toward a rectangular perimeter with a shared spacing condition at the movable top seam. Unlike the rejected quad-dominant fallback, this preserves logical rows/columns and never changes topology on failure. Alternative considered: elliptic PDE smoothing of a seed, but straight rails did not supply a sound seed and the analytic curved map already passes the MSHD cases.

**Tech stack:** NumPy for mapping and Jacobian scoring; Gmsh for the existing export; pytest and the local HTTP app for verification. No new dependency.

**Constraints:** Keep first-cell height, growth, layer/sector counts, core rows and rectangular domain as requested; no extra triangles, no ignored inverted core cells, no exception for MSHD; keep user-selected top seam exactly.

- [x] Reproduce fixture failures in `tests/test_cgrid.py`: 0° fails core quality, +12° refuses the build.
- [x] Choose a bounded geometry-relative layout search and shared curved rails in `cgrid_blocks.build_grid`; keep the existing return format and block metrics.
- [x] Validate every emitted core corner, fixed boundary edges and connectivity; test the requested seam position and neighbouring edge sizes in the exported mesh.
- [x] Test MSHD at 0° and +12°, extreme seams, reversed/high-incidence reference contours, and the other mesher topologies. Verify first-layer height and exact box area.
- [x] Restart the app; run real uploaded MSHD cases through its worker, read back the exported meshes and previews, and document the relevant research.
