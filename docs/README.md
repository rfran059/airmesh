# airmesh

A local web app for building **2D multi-element airfoil meshes** for ANSYS Fluent.

Upload 1–7 airfoil coordinate files, place the elements (main element + flaps/slats),
size the boundary layer from a target y⁺, pick a C-grid topology, and generate a
Fluent-ready mesh with named zones, a solver journal, and a readable settings
record for every run. Built on **Gmsh 5.0**; exports Fluent MSH 2.2 and MSH 4.2.

## Quickstart (Windows)

1. **Get the whole folder.** Clone the repo or download the ZIP and extract it.
   `airmesh.py` must stay beside the `airmesh/`, `static/`, `docs/`, `desktop/`
   and `tests/` folders — copying only `airmesh.py` will not run.
2. **Install Python 3.12** from python.org and use that interpreter for everything
   (including `pip`).
3. **Install the packages** once:

   ```bash
   python -m pip install numpy scipy fastapi "uvicorn[standard]" matplotlib python-multipart pytest gmsh==5.0.0
   ```

   Gmsh **5.0.0** is required — polygonal cells use the 5.0 `addPolygons` API
   and element type 34. A project-local `gmsh/` folder (`gmsh.py` + native
   library) takes precedence over the pip package. A Gmsh 5 download unpacked
   in the project root (`gmsh-5.0.0-Windows64/gmsh.exe`) is found automatically
   for **Open in Gmsh**.
4. **Run it:**

   ```bash
   python airmesh.py
   ```

   The browser opens at `http://127.0.0.9:8090/`. Double-clicking
   `airmesh.py` on Windows hands it to `desktop/airmesh.pyw` (no console
   window); you can also double-click that file directly. `/api/health`
   reports the Gmsh Python module version in use.

Useful flags:

```bash
python airmesh.py --port 9000       # any port
python airmesh.py --host 127.0.0.1  # loopback alias
python airmesh.py --no-browser      # don't open a window
python airmesh.py --stop --host 127.0.0.9 --port 8090   # stop the detached host
```

Port 1 is deliberately never the default: Chromium refuses to navigate to it
(`ERR_UNSAFE_PORT`), so the UI would not load.

## What you get

Every successful **Generate mesh** or **Run sweep** writes a self-documenting
bundle:

```text
output/<case>/
  <case>.msh               Gmsh mesh, millimetres
  <case>_fluent.msh        Fluent 2D mesh, metres
  <case>.jou               Fluent solver journal
  <case>_settings.md       readable record of every effective setting
  previews/                mesh renders
  sweeps/<sweep label>/    one subfolder per sweep case, plus _manifest.csv
```

`<case>_settings.md` records the files, flow, turbulence, boundary-layer
sizing, per-element placement and surface points, mesh topology and sizes,
domain, boundary preset, journal settings, and the mesh result — each folder
documents itself without the UI.

## Workflow

The UI has six sections. You can move between them freely; the **Placement**
panel updates live from the coordinates without building a mesh.

1. **Coordinates.** Drop 1–7 files (`.dat`, `.txt`, `.csv`; 2 or 3 columns,
   comma/space/tab separated, any chord scale). Each file is normalised to
   unit chord (leading edge at 0,0, trailing edge at 1,0), so a file in
   0–100 units and one in 0–1 give identical geometry. A 3-column
   `x, upper, lower` table is read as one section, not two.
2. **Elements.** The main element plus flap/slat elements: chord (mm), AoA,
   position, rotation centre (default 25 % chord). Every element after the
   first is **relative** by default: the gap runs along the previous
   element's chord and normal, anchored **tail-to-leading-edge (TE→LE)** —
   the default spacing. Absolute offsets from the main element's pivot and
   relative **front-to-front (LE→LE)** are selectable per element. A
   relative element's AoA adds to the previous element's angle, so changing
   the main incidence rotates the whole stack. A global stack AoA can be
   applied at generate time or swept.
3. **Flow & boundary layer.** Speed U, density, temperature (Sutherland
   viscosity), then either a target **y⁺** or a first-layer height, plus
   layer count and growth. The readout shows Re, dy₁, y⁺ and total stack
   thickness. Each element sizes its own stack from its own chord
   Reynolds number, so a short flap is not forced to the main element's y⁺.
   **Wing position** (front wing / rear wing) fills the inlet turbulence
   intensity and viscosity ratio used by the journal; both stay editable.
4. **Mesh.** Topology (see below), max/min size, TE fan sectors, optional
   channel cell size between elements, optional wake refinement, and
   **Surface pts** — the wall-resolution control. `Surface pts` sets the
   wall stations and therefore the number of inflation columns per element.
5. **Domain.** Inlet/outlet/top/bottom extents as multiples of chord, and
   the top/bottom boundary preset (see below).
6. **Output.** Folder, case name, and optionally a parametric sweep of
   stack AoA or the last element's AoA.

After a successful generation, **Open in Gmsh** opens that job's
Gmsh-format export on the local desktop. UI settings are saved to browser
storage when a mesh runs.

### Orientation (auto / as drawn / force inverted)

Airfoil files don't always agree on which way is "up". Airmesh determines
each element's orientation from the geometry automatically, so a section
drawn as a normal lifting wing (camber up) is used inverted for downforce
work. You can override per element: **auto**, **as drawn**, or
**force inverted**.

### Smooth outline

Imported files are often coarse (BE122 125 has 33 points), so the wall
reads as a polygon. **Smooth outline** (on/off, in the Elements section)
fits an interpolating arclength cubic through every file point — one C2
patch per surface. Because it interpolates, the section is not moved:
measured curve-to-polyline deviation is 0.18 % of chord on BE122 and
0.03–0.35 % on the other fixtures. The trailing edge stays sharp: each
patch is pinned to its own surface's endpoint secant (BE122's included
cusp angle goes 4.50° → 4.72°). On fits the curve and samples it at
**4× `Surface pts` per side** (the station cap), so raising `Surface pts`
refines both the outline and the wall stations; off uses the straight
segments between imported points at `Surface pts` per side
(`2 × Surface pts − 1` wall stations). Smooth outline works in every
topology. Open/blunt trailing edges (e.g. Be 183-056) are smoothed from
their two physical TE endpoints, keeping the short TE face a straight
bridge.

## Topologies

All five topologies build the same structured **C-grid** around each
sharp-trailed element: wall-normal quad inflation strips and radial quad
tail fans. They differ in the **core** outside the interface rings, which
Gmsh 5.0 meshes. Default is `quadrilateral`.

| Topology | Core | When to use |
|---|---|---|
| `triangular` | Isotropic Frontal-Delaunay triangles | Fastest, most robust; good for scoping and convergence checks |
| `quadrilateral` (default) | Frontal-Delaunay for Quads + Blossom recombination | Best measured quality: ~99.99 % quads, core minimum scaled Jacobian 0.64 on BE122 |
| `hexagonal` | Quad core → MILP diagonal choice → dual polygon complex | Hexagon-dominant polygonal core (4–8 sided cells); true polygons, not agglomerated triangles |
| `polyhedral` | Triangular core agglomerated into convex 4–8 sided polygons | Polyhedral core like ANSYS polyhedral; wall rows stay quads by design |
| `hex_penta` (experimental) | Hexagonal core + shared-vertex quality pass | Wall-adjacent pentagons with upright, well-graded transition rows; verify before production use |

Legacy names are accepted as aliases: `cgrid`/`tri` → `triangular`,
`cgrid_quad`/`quad` → `quadrilateral`, `cgrid_hex`/`hex` → `hexagonal`,
`cgrid_poly`/`poly` → `polyhedral`.

**Quality gates.** A valid mesh that misses a quality target is exported
for inspection with a **check** grade; invalid geometry, inverted cells,
and unstitched meshes are rejected before export. Polygon topologies gate
on core polygon scaled Jacobian ≥ 0.20 and every core polygon 4–8 sided.
Worst-cell quality sits around 0.20–0.24 at a sharp trailing edge (99.9 %
of quads are above 0.6) — that is the cusp, not a defect. The fan tip is
graded separately (`fan-tip min sj`, floor 0.15), so a fine fan is not
reported as a broken mesh.

**Hexagonal and Hex–Penta specifics.** Both write MSH 4.2 polygon cells
and native Fluent 2D polyhedral cells (type 7), and report cell-type
counts (tri/quad/penta/hex/septa/octa) in the UI and settings file. The
hexagonal core's dual construction keeps every outer wall cell a pentagon
except the 8 box-corner quads. `hex_penta` adds a wall pass (three-way
junctions preserved), perpendicular-side/equal-eave/centred-roof shaping,
and a transition pass that keeps the last inflation row fixed and shortens
the first polygons perpendicular to their base, aiming for a height close
to the last inflation quad. Corner quads can remain; in narrow domains an
unsafe edit is skipped. This is geometric optimisation, not a structured
honeycomb or a hard aspect-ratio cap.

**Removed in 5.0:** the legacy all-structured O-grid (its analytic shell
blending produced 78 inverted quads), the `cgrid_blocks` topology, the
unstructured gmsh BoundaryLayer-field construction, the **Geometry
layers** checkbox, and the `Wall cells per surface` / `Curvature pts` /
`TE layer cutoff` controls. There are deliberately **no embedded
structure lines**: inlet-to-leading-edge and wake lines were both built
and measured and did not order the core.

## Mesh controls that matter

- **Surface pts** — the only wall-resolution control. Sets wall stations
  and therefore inflation columns per element. The station distributor
  blends cosine with uniform arc length at 80 % cosine (`nose_cluster =
  0.8`, shown in the settings list). At 80–100 Surface pts the cosine
  clustering leaves micrometre-scale stations at the TE and LE; a shallow
  top edge with a wake guide can drop the guide and cap the min-size
  floor, both reported as job warnings.
- **TE fan sectors** (even, 4–80; UI default 10, Python API default 16) —
  angular subdivisions in each fan. The first ring pairs sectors into
  quads at the cusp; subsequent rings use one quad per sector. More
  sectors means thinner tip cells: measured minimum tip sj is 0.69 at 8
  sectors, 0.37 at 16, 0.30 at 20, 0.15 at 40, while layer and core
  cells stay above 0.36 and 0.38.
- **Core start size** (`core_far_mult`, × last layer, default auto/0) —
  honoured by all five topologies: the core resumes at
  `dy1 · growth^(layers−1) · multiple` instead of jumping straight to max
  size. The core is graded from 2× the last layer thickness at the
  interface ring out to max size over 4× max size.
- **Min size** is a floor for the free core, not for the fixed layer
  interface. If it exceeds the smallest ring target prescribed at the
  wall (at most twice the outer layer thickness), the ring target caps it
  and the job log notes the cap.
- **Channel cell size** refines the gap between elements. It takes a
  target size in millimetres and builds a geometry-only corridor from
  the facing surfaces of neighbouring elements, following the exposed
  facing surface of the aft element up to `channel_length_c` main chords
  past the forward trailing edge, but never beyond the aft trailing edge.
  In quad-dominant mode, stations on the channel-facing inflation strips
  are subdivided before extrusion, keeping the same first-layer height
  and growth, and the recombined core shares their exact outer edges.
  The field ramps in two slopes (gentle off the band, steeper to max
  size) so cells leaving the layers into the refined channel don't jump
  in area. Measured on BE122 100/85 (20 layers, growth 1.1): a 0.20 mm
  target holds 0.2 mm cells from the gap past the second trailing edge
  with a median neighbour area ratio of 1.06.
- **Wake refinement** (experimental, off by default) sizes the core
  (triangular, quadrilateral and polygonal). It is a background size
  field, so the wake is only moderately denser than the surrounding
  core; strong, inversion-free wake control needs a wake block in the
  blocking. Its band takes a start offset along the wake axis (negative
  moves it ahead of the trailing edge) and separate start/end half-widths,
  so it can be shaped as a triangle, trapezoid or square.
- **Wake guide line** (on/off, default on) embeds one curve from the
  outer fan arc to the outlet, so the core behind the airfoil is split
  into ordered bands. One line only. A guide is placed only where it can
  reach the far field with a full max-cell-size clearance and span at
  least 15 % of the chord; one that would clip the next element or pinch
  against a shallow far-field edge is dropped, not left as a stub. For
  the quad core, if a guide degrades recombination below the core floor
  the mesh is rebuilt without it and the job log says so.

Five elements mesh in ~1.7 s (tri core) / 2.2 s (quad core). Rectangular
domains and a sharp, closed TE (included angle below 60°) are required.

## Domain and boundary presets

Domain extents are multiples of chord (inlet/outlet/top/bottom). The
top/bottom preset sets the lateral zone types and whether the active
walls get the same structured inflation stack as the airfoil (first layer
`dy1`, `Layers`, `Growth`):

| Preset | Top | Bottom | Inflation |
|---|---|---|---|
| **Free air** (default) | symmetry | symmetry | none |
| **Ground effect** | symmetry | wall | bottom only |
| **Wind tunnel** | stationary no-slip wall | stationary no-slip wall | both |

The preset changes both the mesh and the Fluent export, and is recorded
on the job (and as `boundary_mode` in sweep manifests). For ground
effect, the journal sets the bottom wall moving at freestream U in the
inlet direction (+X); the `.msh` alone carries only the zone type, not
wall motion.

## Running in Fluent

In a fresh **Fluent 2026 R1, 2D, double-precision** solver, choose
**File → Read → Journal** and open the `.jou`. No separate mesh import or
boundary setup is needed. The journal reads and checks the Fluent mesh,
sets steady isothermal air with the run's inlet speed, density and
dynamic viscosity, a 0 Pa gauge outlet and SST k–ω with the run's
inlet/outlet turbulence, hybrid-initializes, runs up to 300 iterations,
and saves a `_solution.cas.h5` / `_solution.dat.h5` pair in the case
folder. Replays use a new numbered name rather than overwriting an
existing result. Check the residuals and your force quantities before
treating the result as converged — this is a replay check, not a
convergence check.

Inlet turbulence: **Front wing — clean air** uses 1 % / 10 intensity /
viscosity ratio; **Rear wing — wake air** uses 4 % / 15 (the middle of
the 3–5 % / 10–20 band used as a secondary check for a wing sitting in
the front wing, halo and helmet wake). Both boxes stay editable. When
the wing is set to Front and the domain inlet is under 5 chords upstream,
the help line suggests 0.5 % / 5.

**Time-step reference (section 3, read only).** The readout shows the
placed stack's chordwise length L, the convective time L/U, a suggested
transient step Δt = L / (U × 100), and a flush time of 10 L/U. It exists
for planning only and is not written to the `.jou`: the generated
journal is a steady run whose pseudo-transient time step Fluent computes
itself.

The journal finds its original job's mesh regardless of the Fluent
working directory. If the original path no longer exists, keep the
journal and Fluent mesh together and start Fluent with that folder as
its working directory. Older Fluent versions have not been verified.

## Sweeps

**Run sweep** varies one knob — stack AoA or the last element's AoA —
over a range. Every case writes its own mesh, Fluent mesh, journal and
settings list into `sweeps/<sweep label>/`, and the manifest CSV
(`_manifest.csv`) records the mesh, Fluent mesh, journal, settings list
and boundary preset per case. The label encodes the knob and range, e.g.
`sweep_stack_aoa_0_to_10_step2p5`.

## Troubleshooting

- **Job fails before export with a specific message** (normal-offset
  layers fold, two elements' outer blocks overlap, blocks reach the far
  field): reduce stack thickness, increase clearance, inspect the
  contour for sharp kinks, or enlarge the domain.
- **A mesh comes back with a "check" grade**: it is valid but missed a
  quality target. Inspect it before use; common fixes are fewer Surface
  pts, fewer fan sectors, or a larger domain.
- **Restart needed after editing backend Python**: the header shows a
  **Restart server** button. It refuses while mesh/sweep work is in
  progress, otherwise drains admission, closes the socket and re-execs
  the same interpreter; the page polls `/api/health` until the new
  `boot` id appears and reloads itself. Opening the app again while a
  detached host runs stale code updates it in place the same way.
  `--reload` mode and bare uvicorn hosts cannot self-restart and return
  a clear 503; foreground Ctrl-C and detached `--stop` still work.
- **A worker start is unresolved**: a 503 with `... start ambiguous`
  alone is not the recovery trigger — the dispatched worker may still be
  running. The trigger is the job's current marker: `/api/jobs/{id}`
  still showing `"start_unresolved": true`. While set, new mesh/sweep
  requests are refused and the authenticated shutdown refuses. When the
  job settles, completion clears the marker. If the marker persists,
  recovery is operator-directed termination of the server (foreground:
  Ctrl-C in the terminal; detached: verify the recorded pid's command
  line and listening port independently before killing it). See
  [docs/LAUNCHER.md](LAUNCHER.md) for the full procedure.
- **Orphaned pending launch record blocks relaunch** (launcher crashed
  before binding):

  ```bash
  python airmesh.py --clear-pending-record --host 127.0.0.9 --port 8090
  python airmesh.py --clear-pending-record --host 127.0.0.9 --port 8090 --confirm
  ```

  `--confirm` clears the record only when its state is `"pending"` AND
  the endpoint is affirmatively absent (connection refused). A `running`
  record is never cleared this way — stop it with `--stop`.
- **`/api/health` reports a Gmsh version other than 5.0.0**: a
  project-local `gmsh/` folder takes precedence over the pip package.
  Remove or fix the local folder, or `pip install gmsh==5.0.0`.
- **A guide or min-size cap warning in the job log**: the guide was
  dropped (or the min-size floor capped by the ring target) to keep the
  mesh valid. The job log says which and why.

## Known limits

- **Legacy O-grid is gone.** Its analytic shell blending produced 78
  inverted quads and cells up to 1.6e6 mm², so the mode could only ever
  raise. The C-grid supersedes it.
- **Wake refinement** is experimental and off by default (see above).
- **Polyhedral core** is new with Gmsh 5.0 / airmesh 5.0: MSH 4.2
  polygon cells (type 34) round-trip in Gmsh 5.0 and the native Fluent
  exporter writes polyhedral cells (type 7). Verify in your Fluent
  version before production use.
- **Element limit is seven**: upload, placement and the browser UI accept
  up to seven elements for every topology. Seven-element meshing and
  export was verified end-to-end by a real `/api/mesh` matrix on a
  seven-element synthetic stack (NACA-like profiles, chords 100, 80,
  55, 70, 90, 110, 65 mm, vertical offsets 2.2 chord each, AoA 0), with
  each reopened MSH having 118 boundary lines in every
  `airfoil_1_wall`…`airfoil_7_wall` zone plus a non-empty 2D `fluid`
  zone.
- **The gap grading is floored against the along-surface spacing.**
  Grading the inter-element band from the last layer alone means a very
  fine y⁺ thins it without limit: at y⁺ 0.3 the band grew to 80 rows
  across a 14 mm gap and the worst interior angle fell from 23.6° to
  21.1°. Flooring the grading at a tenth of the column spacing clamps
  that (21.1° → 26.3°, 80 → 67 rows) and leaves the default case
  untouched.
- **Programmatic callers**: older API layouts are not migrated;
  programmatic callers opt into the new bundle with
  `output.layout: "stack"`.

## Verifying it yourself

The pytest suite includes a real Gmsh run asserting the first cell row is
dy₁ thick and that the exported MSH re-opens with all seven zones, plus
geometry checks on the exported file (cell areas sum to the domain minus
the airfoil to 1e-9, every edge shared by one or two cells, the
single-sided set equals the declared zones exactly, no triangle touches
either cusp). Run it from the repository root:

```bash
python -m pytest
```

See [docs/VERIFICATION.md](VERIFICATION.md) for what is verified,
historical benchmarks, and the Fluent replay checks.

## Layout

```text
airmesh.py                    headless entry point — the only file at the top level
docs/README.md                this guide
docs/LAUNCHER.md              detached-host lifecycle, records and recovery
docs/VERIFICATION.md          verified results, benchmarks, Fluent replay checks
desktop/airmesh.pyw           optional no-console Windows double-click wrapper
airmesh/api.py                FastAPI: upload, sizing, mesh, batch, jobs, preview, fs,
                              downloads + on-demand Fluent export (registry-authorized)
airmesh/output.py             output plans, publication primitives, journals, locks,
                              descriptor-bound identity helpers, shared conventions
airmesh/runner.py             job manager: params → script → subprocess → journaled
                              publication → results; legacy history migration
airmesh/io_airfoil.py         parse / normalise / resample contours
airmesh/placement.py          element transforms (chord, AoA, offsets, TE treatment)
airmesh/placement_preview.py  placement SVG + outline/camber reference geometry
airmesh/sizing.py             y⁺ ↔ first layer, growth, totals
airmesh/sizefield.py          legacy size-field helper (size-map preview retired in 5.0)
airmesh/spline.py             smooth-outline interpolation (arclength cubic)
airmesh/thin_airfoil.py       thin-airfoil outline lift estimate
airmesh/mesher.py             gmsh 5.0 model, C-grid build, MSH 2.2/4.2 export
airmesh/cgrid*.py             C-grid wall strips, fans, guides, relaxation, aspect cap
airmesh/polycore.py           triangular core → convex 4–8 sided polygons
airmesh/hexcore.py            recombined quad core → hexagon-dominant dual polygons
airmesh/hexpenta.py           Hex–Penta shared-vertex quality pass
airmesh/hexjunction.py        primal triangle flip repair for wall junctions
airmesh/channel_size.py       inter-element channel size field
airmesh/quality.py            signed Jacobian, polygon metrics, gates
airmesh/topology.py           triangular / quadrilateral / hexagonal / polyhedral / hex_penta
airmesh/settings_doc.py       per-case settings Markdown report

airmesh/export_msh.py         MSH 2.2 and 4.2 (polygon) writer/readers
airmesh/export_fluent.py      native Fluent MSH writer
airmesh/fluent_cli.py         subprocess converter for Fluent export
airmesh/fluent_journal.py     renders the Fluent solver journal for each case
airmesh/gmsh_open.py          Open-in-Gmsh desktop launch
airmesh/script_emit.py        regenerable case script emission
airmesh/preview.py            crop/overview rendering
airmesh/preview_cli.py        preview subprocess entry
airmesh/processes.py          subprocess/headless helpers
static/                       single-page UI (no build step)
tests/                        pytest suite (unit + gmsh integration + hardening),
                              hermetic tests/fixtures/, and the Node/Playwright
                              browser harness (scripts in tests/package.json)
pytest.ini                    root pytest config: testpaths=tests, slow marker
```
