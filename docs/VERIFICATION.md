# What is verified

Verification evidence for airmesh: the pytest suite, exported-file
geometry checks, historical benchmarks, and Fluent replay checks.
The user guide is [docs/README.md](README.md).

## Automated verification

- The pytest suite includes a real Gmsh run that asserts **the first
  cell row is dy₁ thick** (0.0105 mm measured against a 0.0105 mm
  y⁺=1 target) and that the exported MSH re-opens with all seven
  zones, plus the publication-hardening regressions (descriptor-bound
  downloads/conversions, journaled rollback, migration provenance).
- C-grid geometry, checked on the exported file: cell areas sum to
  the domain area minus the airfoil to 1e-9, every edge is shared by
  one or two cells and the single-sided set equals the declared zones
  exactly, no triangle touches either cusp, and the fan ring counts
  match the sector setting. (Nose structure lines are NOT used:
  `cgrid.build_grid` deliberately clears them — measured to split a
  cell row without ordering the core. Historical runs below that
  report nose guides predate that removal.)
- Stack-layout sweeps put each case's two meshes, journal and
  settings list alongside the sweep manifest, whose artifact paths
  are relative to that folder.
- Launcher instance locking is covered per OS family: POSIX tests
  exercise `flock`, descriptor-bound legacy leaves and directory-swap
  resistance; Windows tests exercise `msvcrt` byte-range marker locks
  and refusal of reparse-point and directory-junction lock leaves.
  Windows ACL cleanup tests skip where the `icacls` fixture is
  unavailable.

## Historical benchmarks

- Historical pre-5.0 live jobs on the same C-grid blocking (then
  named `cgrid` / `cgrid_quad`): two-element BE122 125 + BE153 105
  stack — 310 fan quads per element, 0 inverted, gates pass; the
  recombined core left 8 triangles. Twenty-four single-element runs
  (4 sections × 0/±18°, × both C-grid modes) pass with 0 inverted and
  tip sj 0.365–0.375 at the default 16 sectors. Browser end-to-end:
  upload → C-grid + quad core → 10 230 cells, 7 zones, gates pass,
  both previews rendered.
- **Quadrilateral core** (Frontal-Delaunay for Quads with Blossom
  full-quad recombination): 99.99 % quads and a core minimum scaled
  Jacobian of 0.64 on BE122, versus 0.48 for
  triangulate-then-recombine.
- **Hexagonal core**: on the Be 153-155 case that motivated the
  change, the heavy 4-sided/heptagonal far-field cells are gone:
  core polygon cells are 6,973 hexagons, 1,379 pentagons, 622
  heptagons, 6 octagons and 71 quad polygons (8 box-corner cells
  plus small transition quads), interior hexagon aspect mean 1.75 /
  p90 2.02 and wall pentagon aspect mean 1.92 (max 2.27). Every
  outer wall cell is now a pentagon except the 8 box-corner quads:
  65 pentagons and no hexagonal wall cell; the Be 153-156 free-air
  case likewise has 58 pentagons + 8 corner quads, with all 18
  non-corner top-wall cells pentagonal and aspect max 3.39.
- **Polyhedral core**: a 35-surface-point single-element C-grid
  (6 layers, 25 mm max size) builds as 2216 polygons + 3 leftover
  triangles + 496 quads (2715 cells, 3816 nodes); a pre-repair build
  of the same case was 1664 polygons + 326 leftover triangles + 496
  quads (2486 cells, 3002 nodes) and passed Fluent 2026 R1
  `/mesh/check` (5488 faces, 6 face zones). The neighbourhood repair
  pass dissolves only the cells around a leftover triangle and
  exact-covers that patch with convex fan polygons, which is what cut
  the leftovers from 326 to 3. On Be 123-155 at 80 Surface pts,
  merging grows existing clusters before pairing spare triangles,
  which cuts the core's 4-sided cells from 3,953 to 3,480 and raises
  6–7 sided cells from 372 to 603 (same 0.259 polygon `sj`).
- **Hex–Penta**: on Be 123-125 (100 Surface pts), the outlet went
  from 11 pentagons and one hexagon to 12 pentagons, with both
  corner-transition quads unchanged. On Be 123-126 at 18 Surface
  pts, the 99th-percentile longest/shortest edge ratio fell from
  11.32 to about 3.6, with all 6,786 cells retained. No wall edit is
  kept if it fails the corner floor or exceeds the core aspect-ratio
  budget.
- **Channel cell size** (BE122 100/85, 20 layers, growth 1.1): the
  two-slope ramp measured a median neighbour area ratio of 1.10 at
  0.45 mm and 0.30 mm targets, and 1.06 at 0.20 mm (gap median area
  0.041 mm²), versus 2.09 for the old single ramp — which failed the
  gate outright (min scaled J 0.193, so the whole corridor was
  rebuilt away and the setting silently did nothing). No cell under
  15° appeared in any of the three builds; the worst scaled Jacobian
  in each sits at a far-field box corner, not in the corridor.
- **Smooth outline**: measured curve-to-polyline deviation is 0.18 %
  of chord on BE122 and 0.03–0.35 % on the other fixtures; BE122's
  included cusp angle goes 4.50° → 4.72° (inside a fifth of a
  degree). For an open/blunt TE the two physical endpoints are moved
  to their midpoint *before* cosine resampling, so dense stations
  follow the collapsed cusp instead of kinking around the old
  endpoints. A sparse 33-point open-TE file such as Be 183-055 goes
  18 → 30 → 40 `Surface pts` = 143 → 239 → 319 wall stations.

## Fluent replay checks

Fluent 2026 R1 2D double precision: generated journals loaded the
native mesh, initialized, ran 300 iterations, and saved reopenable
case/data for free air, ground effect, and wind tunnel. The
ground-effect case used a moving lower wall at the inlet speed.
These are replay checks, not convergence checks.
