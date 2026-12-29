# airmesh

Multi-element 2D airfoil mesher: **Gmsh 5.0 → Fluent MSH 2.2 / MSH 4.2**, driven by a
local browser UI. Upload 1–7 coordinate files, place the elements, size the boundary
layer from y⁺ or a first-layer height, and build a C-grid mesh with named zones.

Five topologies are available: `triangular`, `quadrilateral`, `hexagonal`, `polyhedral`
and the experimental `hex_penta`. Legacy names (`cgrid`/`tri`, `cgrid_quad`/`quad`,
`cgrid_hex`/`hex`, `cgrid_poly`/`poly`) are accepted as aliases.

**Full guide:** [docs/README.md](docs/README.md) — quickstart, requirements, workflow,
topology details, Fluent journal use, verification notes, limits and repository layout.

```bash
python -m pip install numpy scipy fastapi "uvicorn[standard]" matplotlib python-multipart pytest gmsh==5.0.0
python airmesh.py                      # serves http://127.0.0.9:8090/
```

Tests live under `tests/` (pytest suite + hermetic `tests/fixtures/` and the Node
browser harness); run `python -m pytest` from the repository root.
