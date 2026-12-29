# airmesh

Multi-element 2D airfoil mesher: **Gmsh 5.0 → Fluent MSH 2.2 / MSH 4.2**, driven from a local
browser UI. Upload 1–7 coordinate files, place the elements (each element after the
first is spaced tail-to-leading-edge, TE → LE, by default), set the boundary layer from
y⁺ (or a first-layer height), pick a C-grid core topology — triangular,
quadrilateral, hexagonal, polyhedral, or experimental Hex–Penta — and get a Fluent-ready mesh with named zones plus a
regenerable script.

## Quickstart (Windows)

1. **Download the entire pack.** On GitHub choose **Code → Download ZIP** and extract
   everything (or clone the repository). The headless entry point `airmesh.py` sits alone
   at the top of the folder; keep it beside the `airmesh/`, `static/`, `docs/`, `desktop/`
   and `tests/` folders — copying only `airmesh.py` will not run.
2. **Install Gmsh 5.0.** The Python API comes from pip into the Python 3.12 interpreter
   that runs airmesh:

   ```bash
   python -m pip install gmsh==5.0.0
   ```

   Alternatively copy a Gmsh installation folder (`gmsh.py` + its native library) into
   the project as `gmsh/`. A Gmsh 5 download unpacked straight into the project root
   (`gmsh-5.0.0-Windows64/gmsh.exe`, as on this machine) is found automatically for
   **Open in Gmsh**; `/api/health` reports the Python module's version (must be 5.0.0 —
   polygonal cells use the 5.0 `addPolygons` API and element type 34).
3. **Run `python airmesh.py` from the top folder** — it starts airmesh, serves
   `http://127.0.0.9:8090/` and opens your browser. Double-clicking `airmesh.py` on
   Windows is detected and handed to `pythonw.exe` (`desktop/airmesh.pyw`), so no
   console waits for the launch; if anything goes wrong (for example the port is
   occupied or the Python packages are missing), a message box explains what happened.
   You can also double-click `desktop/airmesh.pyw` directly.

On a fresh machine, install Python 3.12 and the packages once:

```bash
python -m pip install numpy scipy fastapi "uvicorn[standard]" matplotlib python-multipart pytest
```


## Requirements

| | |
|---|---|
| Python | 3.12 — install from python.org (Windows: `%LOCALAPPDATA%\Programs\Python\Python312\python.exe`); use the same interpreter for airmesh and `pip` |
| Packages | `numpy`, `scipy`, `fastapi`, `uvicorn`, `matplotlib`, `python-multipart`, `pytest` — Gmsh is **not bundled**; see below |
| Fluent | not required to build meshes; exported `.msh` is Fluent 2D binary/ASCII format (mixed quad/tri section, or polygon cells in MSH 4.2 for polyhedral/hexagonal) |
| Gmsh | **5.0.0** Python package (`pip install gmsh==5.0.0`) or a project-local `gmsh/` 5.0 folder |

### Gmsh 5.0 is required

The mesher targets **Gmsh 5.0.0**: polygons use `gmsh.model.mesh.addPolygons`
(element type 34) and MSH 4.2, so the Python package must be 5.0.0 and `/api/health`
reports the selected module version. A project-local `gmsh/` folder (`gmsh.py` plus
the native library) takes precedence over the pip package, and **Open in Gmsh**
also accepts a Gmsh 5 download unpacked in the project root
(`gmsh-5.0.0-Windows64/gmsh.exe`).

## Run

```bash
cd path/to/airmesh
python airmesh.py                      # http://127.0.0.9:8090/
python airmesh.py --port 9000          # or any port
python airmesh.py --host 127.0.0.1     # loopback alias -> the usual 127.0.0.1
python airmesh.py --no-browser         # don't open a window
```

### Restarting from the UI

After editing backend Python files, the header shows **“restart needed”** and the
**Restart server** button highlights. Clicking it posts `/api/restart`; the server
refuses while mesh/sweep work is in progress, otherwise drains admission, lets
uvicorn close the socket, and `os.execv`s the same interpreter/command so every
module is imported fresh. The page polls `/api/health` until the new process's
`boot` id appears and then reloads itself — no closing the terminal or browser is
needed. `--reload` mode and bare uvicorn hosts cannot self-restart and return a
clear 503; foreground Ctrl-C and detached `--stop` still work as before.

Opening the app again while its detached host is running stale code does the
same one-click update **in place**: the launcher authenticates to the old host
and posts `/api/restart` (with the local-only restart header) instead of
shutting it down and spawning another interpreter. uvicorn closes the socket
and `os.execv`s the same process, the existing credential record stays
byte-for-byte valid, and the launcher reopens the page as soon as the fresh
`boot` id answers — no multi-second stop/absence wait and no second server
startup. The header chip also shows **restart needed** on its own.

### If a worker start is unresolved

If a thread cannot be started (or any exception escapes at the thread-launch
boundary), the request returns HTTP **503** with `... start ambiguous`. An
ambiguous launch is never rolled back. **A 503 alone is not the recovery
trigger**: the dispatched worker may still be running and may settle before or
after the response arrives. The trigger is the job's CURRENT marker —
`/api/jobs/{id}` still shows `"start_unresolved": true`, whatever the
reported `status` is. While the marker is set, new mesh/sweep requests are
refused (the error names the blocking job id) and the authenticated shutdown
endpoint refuses. When the job settles, completion clears the marker and
everything resumes.

If `/api/jobs/{id}` keeps showing `"start_unresolved": true`, recovery is an
**operator-directed termination** of the server, not a coordinated shutdown:

1. Recheck the marker itself (`GET /api/jobs/{id}`): only
   `"start_unresolved": true` being FALSE or absent means resolved. Do NOT
   infer resolution from `status` — the snapshot can report
   `"status": "error"` together with `"start_unresolved": true` while the
   worker is still finalizing (the marker clears at worker completion, not
   when a terminal status is recorded).
2. **Foreground instance:** stop it where you started it — press Ctrl-C in
   that terminal or close the console window. Any live work is interrupted.
3. **Detached instance:** the authenticated stop refuses while the job is
   unresolved (by design). To end the server from the operating system you
   must first establish the process identity independently:
   - read the recorded pid in `runs/airmesh.pid` (and, if your launcher
     records instance files under `runs/instances/`, match the recorded
     `pid` / `token` fingerprint there too);
   - confirm that pid's **command line** is this `airmesh.py` with
     `--foreground` and the expected `--host`/`--port` — on Windows, e.g.
     `powershell -Command "Get-CimInstance Win32_Process -Filter 'ProcessId=<pid>' | Select-Object -ExpandProperty CommandLine"`;
   - confirm the same pid owns the listening port, e.g.
     `Get-NetTCPConnection -LocalPort 8090 -State Listen | Select-Object OwningProcess`;
   - a stale pid can be reused by another Python process, and a pid or image
     name alone does not prove launch identity. If the command line and port
     do not match the server you launched, **do not kill that process** —
     find the server by its listening port instead;
   - only after the identity is confirmed, terminate the verified process
     (e.g. `taskkill /PID <pid> /T /F`, or Ctrl-C/close its console when it
     runs in the foreground).
   Note: the authenticated launcher's `airmesh.py --stop --host <h> --port <p>`
   verifies the live instance's identity (challenge-response over the
   per-launch token) and asks it to stop itself; it refuses while the job is
   unresolved. Neither `--stop` nor `--clear-pending-record` is a substitute
   for the identity checks above when a forced kill is actually required.
   `--stop` also refuses (exit code 1) when no launch record exists but the
   endpoint is not affirmatively absent — it never reports success for a
   listener it could not authenticate.
4. Expect any in-flight mesh or sweep to be interrupted and staged files on
   disk to be incomplete. Launch airmesh again (the unresolved job lived only
   in memory), then inspect the output folder for partial files before
   re-running.

Port **1** is deliberately not the default: Chromium refuses to navigate to it
(`ERR_UNSAFE_PORT`), so the UI would not load in a browser even though the OS allows
the bind.

### Stopping the detached host and orphaned launch records

```bash
python airmesh.py --stop --host 127.0.0.9 --port 8090   # authenticated stop
```

Each detached launch gets a per-endpoint launch record under
`runs/instances/` and a per-launch token delivered to the server through the
environment (`AIRMESH_INSTANCE_TOKEN`, never through the command line). The
serving process also holds an OS file lock on the record's `.live` marker for
its whole lifetime, so a crashed or killed host is recognised on the next
launch even when dead loopback ports time out instead of refusing. `--stop`
verifies the instance's identity before asking it to shut down gracefully,
clears the record only when the instance is confirmably gone, and returns
success (0) only on confirmed stop or an affirmatively absent endpoint.

If a launcher crashed (or its child died before binding), an orphaned
**pending** launch record can block relaunch. Recover explicitly, once you
know nothing is serving that endpoint:

```bash
python airmesh.py --clear-pending-record --host 127.0.0.9 --port 8090
#   reports the record path and the exact command; leaves the record unchanged
python airmesh.py --clear-pending-record --host 127.0.0.9 --port 8090 --confirm
#   clears the record ONLY when its state is "pending" AND the endpoint is
#   affirmatively absent (connection refused); refused otherwise
```

A record whose state is `running` is never cleared this way — stop that
instance with `--stop` or follow the operator-directed termination steps
above.

## Workflow

1. **Coordinates** — drop 1–7 files (`.dat/.txt/.csv`; 2 or 3 columns, comma/space/tab,
   any chord scale). Each file is normalised to unit chord (LE at 0,0, TE at 1,0), so a
   file in 0–100 units and one in 0–1 give identical geometry.
2. **Elements** — main element + flap/slat: chord (mm), AoA, position, rotation centre
   (default 25 % chord). Every element after the first is **relative** by default: the
   gap runs along the previous element's chord and normal, anchored **tail to front**
   (previous TE→LE) — the default spacing is TE→LE. **absolute** offsets from the main
   element's pivot, and relative **front to front** (LE→LE), are still selectable per
   element. A relative element's AoA adds to the previous element's angle, so changing
   the main incidence rotates the whole stack. A global stack AoA can still be applied at
   generate time or swept. **Smooth outline** (on/off; see the spline section) sits here
   because it shapes the wall outline of every element.
3. **Flow & boundary layer** — U, ρ, T (Sutherland viscosity) and either target y⁺ or a
   first-layer height; layer count and growth. The readout shows Re, dy₁, y⁺ and the
   total stack thickness, with a live cross-section sketch.
4. **Mesh** — topology: **C-grid + triangular core**, **C-grid + quad-dominant core**
   (default), **C-grid + hex-dominant polygonal core**, **C-grid + polyhedral core**, or
   **C-grid + Hex–Penta (experimental)**. Max/min size, TE fan sectors, optional
   channel cell size (multi-element) and optional wake refinement. Every topology builds
   the C-grid layers as geometry; there is no Geometry-layers switch any more.
5. **Domain** — inlet/outlet/top/bottom as multiples of chord, and the Fluent top/bottom
   boundary preset.
6. **Output** — folder, base name, and optionally a parametric sweep of stack AoA or the
   last element's AoA.

The **Placement** panel updates from the coordinates as you edit, without building a
mesh. It shows the full domain and a close view of the stack. To compare a reference
section, choose **outline file…**. Its leading edge starts at the origin; its chord,
offsets, angle and visibility are independent, and its orientation follows the same
auto / as drawn / force inverted rule as the meshed elements. It never adds mesh
cells or changes the domain. The header's theme switch remembers light or dark mode. After a successful
generation, **Open in Gmsh** opens that job's Gmsh-format export on the local desktop.

The chosen output folder defaults to `<project>/output`. Airmesh names the stack folder from
the editable **Case name**, initially generated from the loaded airfoils and their chords.

```text
output/<case>/
  <case>.msh                     Gmsh, millimetres
  <case>_fluent.msh              Fluent 2D, metres
  <case>.jou                     Fluent solver journal
  <case>_settings.md             readable settings list for this case
  previews/                      mesh renders
  sweeps/<sweep label>/
    <case>_case01_stack_aoa_0.msh
    <case>_case01_stack_aoa_0_fluent.msh
    <case>_case01_stack_aoa_0.jou
    <case>_case01_stack_aoa_0_settings.md
    <case>_manifest.csv
```

Both **Generate mesh** and **Run sweep** write all four files automatically: the Gmsh
mesh, the Fluent mesh, the Fluent journal and `<case>_settings.md`. The settings list is a
plain Markdown record of the effective run settings — files, flow, turbulence and wing
preset, boundary-layer sizing and per-element Reynolds/first-layer values, every
element's chord, angle, orientation, placement, surface points and smooth outline, mesh
topology and sizes, wake and channel settings, domain extents, the top/bottom preset, what
the Fluent journal sets, the read-only time-step reference, sweep context and the mesh
result — so each folder documents itself. A sweep label
such as `sweep_stack_aoa_0_to_10_step2p5` encodes the knob and range; every case writes
its own settings list beside its mesh, and the manifest records the mesh, Fluent mesh,
journal, settings list and boundary preset per case. Old files and API layouts are not migrated;
programmatic callers opt into the new bundle with `output.layout: "stack"`.

The default case name includes each airfoil's file stem and chord (for example,
`BE122_125mm_E174_80mm`). UI settings are saved to browser storage when a mesh runs.

The generated `.py` and params JSON are temporary job files; a successful run
keeps the simulation bundle, each settings list and any previews.

## Topologies: C-grid families

All five topologies build the same structured C-grid geometry around each sharp-trailed
element: wall-normal quad inflation strips, radial quad tail fans, and nose guides. The
core outside the interface rings is meshed with Gmsh 5.0 and differs by topology:

- **C-grid + triangular core** (`triangular`) — isotropic Frontal-Delaunay triangles.
- **C-grid + quad-dominant core** (`quadrilateral`, default) — Frontal-Delaunay for Quads
  with Blossom full-quad recombination; the best measured core: 99.99 % quads and a core
  minimum scaled Jacobian of 0.64 on BE122, versus 0.48 for triangulate-then-recombine.
- **C-grid + hex-dominant polygonal core** (`hexagonal`, third option) —
  starts from the same recombined quad core as `quadrilateral`, triangulates every quad
  with the diagonal chosen by a small MILP so interior triangle valences cluster at 6,
  and builds the **dual** cell complex: each interior primal vertex becomes one convex
  4-8 sided polygon, and each boundary vertex owns one ring edge so the interface stays
  conforming without moving or adding ring nodes. Outer domain-wall cells use
  forward-apex diagonals and relaxed dual centers aimed at upright, uniform house
  pentagons (90°/120° corners) instead of leaning cells. Before the dual pass,
  the raw core is checked for outer-wall valence: Algorithm 8 usually gives every
  non-corner wall vertex exactly two quads, but when it leaves a valence-3 node
  (which becomes a skewed hexagonal wall cell and a pinched neighbour cluster),
  the core retries with Gmsh Algorithm 9 (Packing of Parallelograms) and keeps it
  only when the wall valence is regular and the raw-quality gates still pass.
  If the dual pass itself fails (MILP infeasible or polygon quality floor
  missed — for example a coarse 17-station wall leaves tiny triangular pockets
  near the ring), the core keeps trying the remaining algorithms and only
  accepts a candidate whose polygons are all 4-8 sided and pass the quality
  floor; a wall-plan diagonal is a high-weight preference rather than a hard
  pin, so a planned diagonal that would make an interior node's 4-8 degree
  range infeasible is relaxed minimally instead of failing the whole job.
  Residual raw triangles are consumed by the dual polygon construction. The
  diagonal MILP keeps
  every polygon 4-8 sided but puts a steep soft penalty on 4-sided and 8-sided
  interior cells whose local edge is large relative to the mesh median, so the
  solver removes oversized quads/octagons in the core without trading them for a
  wave of far-field pentagon-heptagon pairs; small local transition defects near
  the airfoil/wake are cheaper to leave than to spread. Wall pentagon centers
  also relax their edge lengths toward the house-pentagon ratio
  (base : roof/side = 1 : 1/√3) within a small tolerance band, which removes the
  long thin cells and leaning spikes. After the wall pass, interior dual centers
  are relaxed in a separate L-BFGS pass that freezes every wall and
  inflation-interface center, pulling interior corners toward their regular 120°
  target and equalising edge lengths. On the Be 153-155 case that motivated the
  change, the heavy 4-sided/heptagonal far-field cells are gone: core polygon
  cells are 6,973 hexagons, 1,379 pentagons, 622 heptagons, 6 octagons and 71
  quad polygons (8 box-corner cells plus small transition quads), interior
  hexagon aspect mean 1.75 / p90 2.02 and wall pentagon aspect mean 1.92
  (max 2.27). Every outer wall cell is now a pentagon except the 8 box-corner
  quads: 65 pentagons and no hexagonal wall cell; the Be 153-156 free-air case
  likewise has 58 pentagons + 8 corner quads, with all 18 non-corner top-wall
  cells pentagonal and aspect max 3.39. The result
  is a true polygon core in which hexagons are the large majority, not
  occasional agglomerated cells. Dual cell centers are placed inside their
  primal triangles by a softmax barycentric map and relaxed with L-BFGS on
  small-angle, interior-shape and wall-shape penalties, with a hinge term
  keeping every corner convex, so the cells are convex and well-shaped. It has
  the same layer/fan and polygon gates as `polyhedral` (`min polygon sj >= 0.20`,
  every core polygon 4-8 sides), writes MSH 4.2 polygon cells and Fluent 2D
  polyhedral cells, and reports cell-type counts (tri/quad/penta/hex/septa/octa)
  in the UI and settings file. The topology selector shows a one-line
  description of the currently selected topology only. The standard
  `polyhedral` option is unchanged.
- **C-grid + polyhedral core** (`polyhedral`, fourth option) — the triangular core is agglomerated into
  convex 4–8 sided polygons by `airmesh/polycore.py` (greedy convex merging, no node
  added, every triangulation boundary edge kept whole so the core stays conforming with
  the quad layers). Seed polygons are node stars of valence 5–8, selected valence-first;
  a 4-sided seed star is never planted because it would just look like a quad. Merging
  grows existing clusters before pairing spare triangles, which cuts the core's 4-sided
  cells from 3,953 to 3,480 and raises 6–7 sided cells from 372 to 603 on Be 123-155 at
  80 Surface pts (same 0.259 polygon `sj`). Written as Gmsh 5.0 polygon elements (MSH 4.2
  ASCII, element type 34) and as native Fluent 2D polyhedral cells (cell type 7, MSH 2.2).
  Quality gates: layer and fan-tip `sj`, core polygon `sj >= 0.20` (corner sine =
  `sin(min interior angle)`, positive only for convex CCW polygons), and every core
  polygon has 4–8 sides. Any triangles that cannot be merged remain triangles and are
  reported. Each result also reports the core polygon side histogram and cell-type
  counts, and the app labels the wall/fan rows as C-grid quads separately from core
  polygons. This is a hybrid like an ANSYS polyhedral mesh: quad/prism inflation at the
  wall plus a polygonal core; the wall rows are quads by design. The polygonal core is
  new in 5.0; verify it in your Fluent version before production use.
- **C-grid + Hex–Penta (experimental)** (`hex_penta`, fifth option) — starts with the
  hexagonal core's 4–8 sided cells, then moves their shared vertices to reduce short
  edges, irregular angles and abrupt changes in cell area. The structured wall
  rows keep their boundary edges and inflation coordinates.
  The Hex–Penta-specific wall pass flips an excess wall spoke in the triangular
  seed before building the dual. It keeps three-way junctions by construction
  instead of collapsing two vertices into a point contact. If a flip would
  damage a triangle or the dual, an extra-sided wall cell can remain. The
  subsequent shape pass aims for perpendicular sides, equal eaves and centred
  roofs. A transition pass locks every wall cell and reduces edge stretch and low
  area relative to perimeter in the next few core rows, with the strongest weight on the cells
  directly behind the pentagons. A final size pass uses adjacent cell area ratios,
  including the edges between the fixed walls and the core, to shrink oversized
  transition cells. The final band solve also penalises skewed shared faces and
  stretched polygons across several rows. It checks corner-angle spread, face
  non-orthogonality and area grading in rows 2–4 rather than straightening one
  row at the expense of the next. Corner quads can remain; in narrow domains an
  unsafe edit is skipped. At each airfoil's C-grid seam a separate pass keeps
  the last inflation row fixed and shortens the first polygons perpendicular to
  their base, aiming for a height close to the last inflation quad. The height
  target is relaxed for long fixed bases. The surrounding rows are graded
  together, and a change that would fold cells or degrade the transition beyond
  its skew and area-ratio limits is rejected.
  On Be 123-125 (100 Surface pts), the outlet went from 11 pentagons and one
  hexagon to 12 pentagons, with both corner-transition quads unchanged. No wall
  edit is kept if it fails the corner floor or exceeds the core aspect-ratio budget.
  On Be 123-126 at 18 Surface pts, the 99th-percentile longest/shortest edge ratio
  fell from 11.32 to about 3.6, with all 6,786 cells retained. This is geometric
  optimisation, not a structured honeycomb or a hard aspect-ratio cap. The settings
  report includes core edge-aspect percentiles and maximum. Gmsh MSH 4.2 and native
  Fluent exports are the same formats as Hexagonal.

All five modes and all eight old payload aliases are supported:

| Mode | Aliases |
|---|---|
| `triangular` | `cgrid`, `tri` |
| `quadrilateral` | `cgrid_quad`, `quad` |
| `hexagonal` | `cgrid_hex`, `hex` |
| `polyhedral` | `cgrid_poly`, `poly` |
| `hex_penta` | (none) |

The structured `cgrid_blocks` topology and the old
unstructured gmsh BoundaryLayer-field construction were removed in 5.0.
There are deliberately **no embedded structure lines**: an inlet-to-leading-edge line
and a wake line were both built and measured and did not order the core.

**Smooth outline (spline).** Imported coordinate files are often coarse — BE122 125 is 33
points — so the wall reads as a polygon, facets and all. *Smooth outline* fits an
interpolating arclength cubic through **every** file point, one C2 patch per surface
(TE→LE and LE→TE), and hands that curve to the station distributor. Because it
interpolates, the section is not moved: the measured curve-to-polyline deviation is
0.18 % of chord on BE122 and 0.03-0.35 % on the other fixtures. The trailing edge stays
sharp because each patch is pinned to its own surface's endpoint secant — BE122 goes
4.50° → 4.72° on the included cusp angle, inside a fifth of a degree — and a closed
section keeps its cusp while an open one gets exactly one straight TE bridge. Open/blunt
TE files such as Be 183-056 are smoothed from their two physical TE endpoints before the
loader's closure duplicate is appended: the short TE face remains a straight bridge
instead of being fitted as a cubic surface edge, which previously overshot by about
1.14 % chord on sparse Benzing points and tripped the deviation gate.
*Smooth outline* is an on/off switch in section 2 (Elements), next to each element's
orientation, because it shapes the wall outline rather than a mesh size. On fits the curve
and samples it at **4× `Surface pts` per side** (the documented station cap), so raising
`Surface pts` refines both the spline outline between the file knots and the wall stations:
a sparse 33-point open-TE file such as Be 183-055 goes 18 → 30 → 40 `Surface pts` =
143 → 239 → 319 wall stations. For an open/blunt TE the two physical endpoints are moved
to their midpoint *before* cosine resampling, so dense stations follow the collapsed cusp
instead of kinking around the old endpoints. Off uses the straight segments between the
imported points at `Surface pts` per side (`2 × Surface pts − 1` wall stations) and is
byte-identical.

Every topology builds C-grid geometry layers, so **Surface pts** is the only wall-resolution
control: it sets the wall stations and therefore the number of inflation columns per
element. The station distributor blends cosine with uniform arc length at 80 % cosine
(`nose_cluster = 0.8`, shown in the settings list); full cosine puts quadratic clustering
at both ends, and at 80–100 Surface pts that leaves micrometre-scale stations at the TE
and LE. Those tiny ring edges made the core's triangles and recombination leftovers
fail the SICN gate. A shallow top edge with a wake guide can still drop the guide and cap
the min-size floor; both are reported as job warnings.

The old `Wall cells per surface`, `Curvature pts` and `TE layer cutoff` controls
and the Geometry layers checkbox were removed in 5.0 (they only existed for the retired
gmsh BoundaryLayer-field path). The legacy `spline_density` payload is still accepted.
Smooth outline works in every topology, independently of the older gmsh `curveMode`
spline, which is not used.

### Run the Fluent journal

In a fresh **Fluent 2026 R1, 2D, double-precision** solver, choose **File → Read → Journal**
and open the `.jou`. No separate mesh import or boundary setup is needed. The folder also
carries `<case>_settings.md`, a readable Markdown list of every effective setting for the
case (the flow and turbulence inputs, sizing, elements, mesh, domain, boundary preset and
what the journal sets), so the bundle documents itself without the UI. The journal reads
and checks the Fluent mesh, sets steady isothermal air with the run's inlet speed, density
and dynamic viscosity, a 0 Pa gauge outlet and SST k–ω with the run's inlet/outlet
turbulence. It hybrid-initializes, runs up to 300 iterations, and saves a `_solution.cas.h5`
and `_solution.dat.h5` pair in the case folder. Replays without concurrent writers use a new
numbered name rather than overwriting an existing result. Check the residuals and your force
quantities before treating the result as converged.

**Inlet turbulence (section 3).** `Wing position` fills `Turbulence intensity (%)` and
`Turbulent viscosity ratio`, which the journal writes as `turb-intensity` (Fluent takes the
percent value) and `turb-viscosity-ratio` on both the velocity inlet and the pressure
outlet. **Front wing — clean air** uses 1 % / 10; **Rear wing — wake air** uses 4 % / 15, the
middle of the 3–5 % / 10–20 band used as a secondary check for a wing sitting in the front
wing, halo and helmet wake. The boxes stay editable (the selector shows `Custom values` when
they no longer match a preset) for tunnel-measured values. When the wing is set to Front and
the domain inlet is under 5 chords upstream, the help line suggests 0.5 % / 5, the cleaner
recommendation at that distance. The payload carries them as
`flow.turbulence_intensity_pct` and `flow.turbulent_viscosity_ratio`; values outside
0 < intensity ≤ 50 and 0 < ratio ≤ 1000 are rejected with a 400. The top/bottom boundary
preset does **not** change inlet turbulence — it only sets the lateral zone types and the
optional moving road. Older payloads without the two keys keep 1 % / 10.

**Time-step reference (section 3, read only).** The readout under the inflation numbers
shows the placed stack's chordwise length `L`, the convective time `L / U`, a suggested
transient step `Δt = L / (U × 100)` (100 steps for the flow to cross the stack; the help
text says halve or double for finer or coarser) and a flush time of `10 L / U`. It exists for
planning only and is not written to the `.jou`: the generated journal is a steady run whose
pseudo-transient time step Fluent computes itself, and a steady run needs no time step. The
sizing endpoint computes the same numbers from `U` and `stack_length_mm` (defaulting to the
main chord when the client has not placed the stack yet) as `time_step` in its response.

The journal finds its original job's mesh regardless of the Fluent working directory. If the
original path no longer exists, keep the journal and Fluent mesh together and start Fluent
with that folder as its working directory. Older Fluent versions have not been verified.

**Top/bottom boundary (mesh + Fluent)** in section 5 sets the lateral zone types and wall
inflation layers recorded with each job (defaults to Free air, matching older jobs):

- **Free air** — `top` and `bottom` are symmetry (slip far-field boundaries).
- **Ground effect** — `top` is symmetry and `bottom` is a wall. The journal sets the
  bottom wall moving at freestream `U` in the inlet direction (+X); the `.msh` alone
  carries only the zone type, not wall motion.
- **Wind tunnel** — both `top` and `bottom` are stationary no-slip walls.

The preset changes both the mesh and the Fluent export. The active walls get the same
structured inflation stack as the airfoil (first layer `dy1`, `Layers`, `Growth`): free air
adds none, ground effect adds layers on the bottom wall only, and wind tunnel adds layers on
both top and bottom. The wall layers meet the core at its boundary nodes, and the wall zone
edges move to the outer wall row. The preset is recorded on the job and, for sweeps, as
`boundary_mode` in the manifest CSV, and the moving-wall command stays in the journal.

Each element sizes its own inflation stack from its own chord Reynolds number, so a
short flap is not forced to the main element's y⁺. At 30 m/s: 100 mm → Re 205,378,
Cf 0.00513, dy₁ 0.007694 mm; 70 mm → Re 143,765, Cf 0.00551, dy₁ 0.007424 mm. The
ratio is (c₂/c₁)^0.1 because Cf ∼ Re⁻⁰·² and dy₁ ∼ Cf⁻⁰·⁵, so it is a few percent,
not a factor — but y⁺ then matches on both elements instead of drifting on the
smaller one. The panel lists the per-element first layer, and the job log reports
each element's Re.

**The first core cell is `perimeter / surface points`, in every topology.** The old
`quad`/`tri` topologies meshed the wall with a gmsh BoundaryLayer field (gmsh ignored its
far size); those topologies, the **Geometry layers** checkbox it depended on, and the
`Wall cells`/`Curvature`/`TE layer cutoff`/`Core aspect cap` (UI) controls were removed
in 5.0. Every mesh is now built with the C-grid geometry layers. `Surface pts` per
element is the wall-resolution control; `core_far_mult`/`Core start size` and
`channel_size_mm` remain available through the API. **Channel cell size** is described
below.

**The gap grading is floored against the along-surface spacing.** Grading the
inter-element band from the last layer alone means a very fine y⁺ thins it without limit:
at y⁺ 0.3 the band grew to 80 rows across a 14 mm gap and the worst interior angle fell
from 23.6° to 21.1°. Flooring the grading at a tenth of the column spacing clamps that
(21.1° → 26.3°, 80 → 67 rows) and leaves the default case untouched (23.6°, 37 rows).

**Core start size** (`core_far_mult`) is honoured by all five C-grid topologies: the core
resumes at `dy1 · growth^(layers-1) · multiple` instead of jumping straight to max size.

**Channel cell size** refines the gap between elements. It takes a
target size in millimetres and builds a *geometry-only* corridor from the facing surfaces
of neighbouring elements, following the exposed facing surface of the aft element up to
`channel_length_c` main chords past the forward trailing edge, but never beyond the aft
trailing edge. In C-grid quad-dominant mode, stations on the channel-facing inflation strips
are subdivided **before** extrusion. The new stations keep the same first-layer height and
growth, and the recombined core shares their exact outer edges. No guide curves are embedded.
On the BE122 100/85 export with a 0.20 mm channel target, the 90th-percentile longest edge
of core cells sharing the last inflation layer was 0.197 mm in the tested overlap window
and 0.201 mm under the aft element.

The taper matters as much as the target. A Threshold is linear in distance, so a ramp that
reaches `max_size` over `0.055*chord` has a slope near 1.8 — a **2.8x jump per cell** right
at the corridor edge, which is what makes the cells leaving the layers into the refined
channel look an order too large. The field is now one MathEval carrying a two-slope ramp:
`target + 0.30 d` for the first rows off the band (~1.3 per cell), then `4*target + 0.80 (d
- d1)` for the far field (~1.8 per cell), clamped to `[target, max_size]`. Measured on the
BE122 100/85 stack, 20 layers, growth 1.1:

| channel size | quads | median neighbour area ratio | p99 | gap median area (100-160 mm) |
|---|---|---|---|---|
| 0.45 mm | 18,856 | 1.10 | 3.77 | 0.138-0.152 mm² |
| 0.30 mm | 20,939 | 1.10 | 3.46 | 0.090-0.091 mm² |
| 0.20 mm | 33,609 | 1.06 | 3.25 | **0.041 mm²** |

The old single ramp measured a median neighbour ratio of **2.09** at the same 0.2 mm target,
and it failed the gate outright (min scaled J 0.193, so the whole corridor was rebuilt away
and the setting silently did nothing). With the two-slope ramp 0.2 mm now builds, passes and
holds 0.2 mm cells from the gap all the way past the second trailing edge. No cell under 15°
appeared in any of the three builds; the worst scaled Jacobian in each sits at a far-field
box corner, not in the corridor.

[nasa-grid]: https://ntrs.nasa.gov/citations/19810006208


**Wake guide line** (on/off, default on) embeds one curve from the outer fan arc to the
outlet, so the core behind the airfoil is split into ordered bands. One line only: two
lines from the same arc degenerate (29,764 triangles, gates fail) and three do not
finish, so genuine multi-band wake control needs transfinite blocks rather than more
embedded lines. A guide is only
placed where it can reach the far field with a full max-cell-size clearance and still
span at least 15 % of the chord; a guide that would
clip the next element or pinch against a shallow far-field edge is dropped rather than
left as a stub (a stub measurably took the core SICN from 0.29 to 0.013, and a guide
ending 2 % short of a 0.1-chord-high top edge measured SICN 0.015). For the quad core, if
a guide degrades the recombination below the core floor the mesh is rebuilt without it
and the job log says so. The job log also notes when a requested guide is dropped.

**Core start size** (`core_far_mult`, × last layer, default auto/0) sets the core's first
ring target at each geometry-layer interface. A Distance/Threshold field grades the core
from 2× the last layer thickness at the interface ring out to max size over 4× max size,
so a shallow box cannot leave a sliver against its far-field edge.

**Min size** is a floor for the free core, not for the fixed layer interface. If it is
larger than the smallest ring target already prescribed at the wall (at most twice the
outer layer thickness), the ring target caps it and the job log notes the cap: a 20 mm
floor against a 0.088 mm outer layer forces near-collinear transition triangles (measured
SICN 0.060 on a 2-chord domain and 0.015 on a 0.1-chord top gap).

**TE fan sectors** (even, 4–80; default 10 in the UI and 16 in the Python API)
sets the angular subdivisions in each fan. The first ring pairs sectors into quads at the
cusp; subsequent rings use one quad per sector. Radial spacing follows the wall stack.
Because each cusp cell spans 4π/sectors, more sectors means thinner tip cells: measured
minimum tip sj is 0.69 at 8 sectors, 0.37 at 16, 0.30 at 20 and 0.15 at 40, while the layer
and core cells stay above 0.36 and 0.38. The tip is graded separately (`fan-tip min sj`,
floor 0.15) so a fine fan is not reported as a broken mesh. **Wake refinement** sizes the
core (triangular, quadrilateral and polygonal); the wake itself is the structured fan.
Min/max size applies to the core, not to the prescribed layers. Its band takes a start
offset along the wake axis (negative moves it ahead of the trailing edge) and separate
start/end half-widths, so it can be shaped as a triangle, trapezoid or square.

1–7 elements are supported, each with its own layers and fan, joined to one
shared core; five elements mesh in 1.7 s (tri core) / 2.2 s (quad core). Rectangular
domains and a sharp, closed TE (included angle below 60°) are required. If the
normal-offset layers fold, or two elements' outer blocks overlap, or the blocks reach the
far field, the job fails before export with that specific message: reduce stack thickness,
increase clearance, inspect the contour for sharp kinks, or enlarge the domain. The C-grid grades the fan-tip quads
separately from the regular layer quads because the included tip angles decrease as
sectors are added. Core triangles use SICN. A valid mesh that
misses a quality target is exported for inspection with a **check** grade; invalid
geometry, inverted cells, and unstitched meshes are rejected before export.

## What is verified

- The pytest suite includes a real Gmsh run that asserts
  **the first cell row is dy₁ thick** (0.0105 mm measured against a 0.0105 mm y⁺=1
  target) and that the exported MSH re-opens with all seven zones, plus the
  publication-hardening regressions (descriptor-bound downloads/conversions,
  journaled rollback, migration provenance).
- C-grid geometry, checked on the exported file: cell areas sum to the domain area minus
  the airfoil to 1e-9, every edge is shared by one or two cells and the single-sided set
  equals the declared zones exactly, no triangle touches either cusp, and the fan ring counts
  match the sector setting. (Nose structure lines are NOT used: `cgrid.build_grid`
  deliberately clears them — measured to split a cell row without ordering the core.
  Historical runs below that report nose guides predate that removal.)
- Historical pre-5.0 live jobs on the same C-grid blocking (then named `cgrid` /
  `cgrid_quad`): two-element BE122 125 + BE153 105 stack — 310 fan quads per element,
  0 inverted, gates pass; the recombined core left 8 triangles.
  Twenty-four single-element runs (4 sections × 0/±18°, × both C-grid modes) pass with 0
  inverted and tip sj 0.365–0.375 at the default 16 sectors.
  Browser end-to-end: upload → C-grid + quad core → 10 230 cells, 7 zones, gates pass, both
  previews rendered.
- Stack-layout sweeps put each case's two meshes, journal and settings list alongside the sweep
  manifest, whose artifact paths are relative to that folder.
- Fluent 2026 R1 2D double precision: generated journals loaded the native mesh,
  initialized, ran 300 iterations, and saved reopenable case/data for free air,
  ground effect, and wind tunnel. The ground-effect case used a moving lower
  wall at the inlet speed. These are replay checks, not convergence checks.
- Launcher instance locking is covered per OS family: POSIX tests exercise `flock`,
  descriptor-bound legacy leaves and directory-swap resistance; Windows tests
  exercise `msvcrt` byte-range marker locks and refusal of reparse-point and
  directory-junction lock leaves. Windows ACL cleanup tests skip where the
  `icacls` fixture is unavailable.

## Known limits

- **The legacy all-structured O-grid is gone.** Its analytic shell blending produced 78
  inverted quads and cells up to 1.6e6 mm², so the mode could only ever raise. The
  C-grid supersedes it with blocking that conforms.
- **Wake refinement** is experimental and **off** by default. It is a background size
  field, so the wake is only moderately denser than the surrounding core; strong,
  inversion-free wake control needs a wake block in the blocking.
- **Polyhedral core** is new with Gmsh 5.0 / airmesh 5.0: MSH 4.2 polygon cells (type 34)
  round-trip in Gmsh 5.0, and the native Fluent exporter writes polyhedral cells (type 7).
  Verified end to end: a 35-surface-point single-element C-grid (6 layers, 25 mm max size)
  builds as 2216 polygons + 3 leftover triangles + 496 quads (2715 cells, 3816 nodes);
  a pre-repair build of the same case was 1664 polygons + 326 leftover triangles + 496
  quads (2486 cells, 3002 nodes) and passed Fluent 2026 R1 `/mesh/check` (5488 faces,
  6 face zones). The neighbourhood repair pass dissolves only the cells around a leftover
  triangle and exact-covers that patch with convex fan polygons, which is what cut the
  leftovers from 326 to 3; any remaining triangle is reported in the job metrics and
  quality gates.
- **Trailing-edge fan**: C-grid topologies build an explicit quad patch at a sharp cusp.
- Worst-cell quality sits around 0.20–0.24 at a sharp trailing edge (99.9 % of quads are
  above 0.6) for the same reason.
- Element limit is seven: upload, placement, and the browser UI accept up to seven
  elements for every topology. Seven-element meshing and export was verified end-to-end
  by a real `/api/mesh` matrix on a seven-element synthetic stack (NACA-like profiles,
  chords 100, 80, 55, 70, 90, 110, 65 mm, vertical offsets 2.2 chord each, aoa 0), with
  each reopened MSH having 118 boundary lines in every `airfoil_1_wall`..`airfoil_7_wall`
  zone plus a non-empty 2D `fluid` zone. The browser harness uses its own synthetic
  seven-element fixture and checks the UI default (`quadrilateral`). The mesh and
  generated journal are 2D only.

## Layout

```
airmesh.py                    headless entry point — the only file at the top level
docs/README.md                this guide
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