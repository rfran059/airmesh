# airmesh

Multi-element 2D airfoil mesher: **Gmsh 4.15 → Fluent MSH 2.2**, driven from a local
browser UI. Upload 1–7 coordinate files (1–7 elements are supported), place the
elements, set the boundary layer from y⁺ (or a first-layer height), pick a topology, and
get a Fluent-ready mesh with named zones plus a regenerable script.


## Quickstart (Windows)

1. **Download the entire pack.** On GitHub choose **Code → Download ZIP** and extract
   everything (or clone the repository). Keep `airmesh.py`, `airmesh.pyw`, `airmesh/`,
   `static/` and the rest of the pack together in one folder — copying only `airmesh.py`
   will not run.
2. **Put Gmsh inside the airmesh folder.** Copy your Gmsh installation folder (the
   folder containing `gmsh.py` and the native Gmsh library) into the airmesh folder
   as `gmsh`, so the layout is:

   ```text
   airmesh/
     airmesh.py
     airmesh.pyw
     gmsh/
       gmsh.py             # Gmsh's Python API module
       gmsh-4.15.dll       # native Gmsh library (Windows)
       ...
   ```

   In other words, `airmesh\gmsh\gmsh.py` and `airmesh\gmsh\gmsh-4.15.dll` must exist.
   (If you use the pip `gmsh` package instead, see [Requirements](#requirements).)
3. **Double-click the Python script `airmesh.pyw`.** It starts airmesh without a
   console window and opens `http://127.0.0.9:8090/` in your browser. If anything goes
   wrong (for example the port is occupied or the Python packages are missing), a
   message box explains what happened. From a terminal you can also run
   `python airmesh.py`.

On a fresh machine, install Python 3.12 and the packages once:

```bash
python -m pip install numpy scipy fastapi "uvicorn[standard]" matplotlib python-multipart pytest
```


## Requirements

| | |
|---|---|
| Python | 3.12 — `C:\Users\rbf70\AppData\Local\Programs\Python\Python312\python.exe` |
| Packages | `numpy`, `fastapi`, `uvicorn`, `matplotlib`, `python-multipart`, `pytest` — Gmsh is **not bundled**; see below |
| Fluent | not required to build meshes; exported `.msh` follows the Fluent binary/ASCII format spec (mixed quad/tri section) — Fluent import itself is **not yet verified**, see below |

```bash
python -m pip install numpy scipy fastapi "uvicorn[standard]" matplotlib python-multipart pytest
```

### Gmsh is not bundled — place the Gmsh folder in the airmesh folder

This repository does **not** come with Gmsh. Before meshing, put your Gmsh
folder immediately inside the airmesh project folder, beside `airmesh.py`.
The Python interface needs **both** `gmsh.py` and the native Gmsh shared
library in that folder (`gmsh.py` loads the library from beside itself):

```text
airmesh/
  airmesh.py
  gmsh/
    gmsh.py             # the Gmsh Python API module
    gmsh-4.15.dll       # Windows native library (libgmsh.so.4.15 on Linux,
                        # libgmsh.4.15.dylib on macOS) — required
    ...                 # the rest of that Gmsh folder's files
```

On Windows, for example, copy `gmsh.py` from your Python
`Lib\site-packages\` and `gmsh-4.15.dll` from the same Python install's
`Lib\` folder (or from a Gmsh download that ships `gmsh.py` with its
library). In other words, the final layout must contain
`airmesh\gmsh\gmsh.py` and `airmesh\gmsh\gmsh-4.15.dll`. airmesh puts that
project-local `gmsh` folder first on the module search path when it starts
(both `--foreground` and detached), so a correctly placed folder works even
when the `gmsh` Python package is not installed with pip; `/api/health`
reports the selected module's version. If you use the pip alternative
instead, install it into the same Python 3.12 interpreter that runs airmesh:

```bash
python -m pip install gmsh==4.15.2
```

If both are present, the project-local `gmsh` folder takes precedence.

## Run

```bash
cd "C:\Users\rbf70\hermes workspace\projects\airmesh"
python airmesh.py                      # http://127.0.0.9:8090/
python airmesh.py --port 9000          # or any port
python airmesh.py --host 127.0.0.1     # loopback alias -> the usual 127.0.0.1
python airmesh.py --no-browser         # don't open a window
```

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
environment (`AIRMESH_INSTANCE_TOKEN`, never through the command line).
`--stop` verifies the instance's identity before asking it to shut down
gracefully, clears the record only when the instance is confirmably gone, and
returns success (0) only on confirmed stop or an affirmatively absent
endpoint.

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
   (default 25 % chord). Position is either **absolute** — x/y offset from the main
   element's pivot, in main chords or mm — or **relative** to the preceding element:
   the gap runs along that element's chord and normal, anchored **front to front**
   (LE→LE) or **tail to front** (previous TE→LE). A relative element's AoA adds to the
   previous element's angle, so changing the main incidence rotates the whole stack.
   A global stack AoA can still be applied at generate time or swept. **Smooth outline**
   (on/off; see the spline section) sits here because it shapes the wall outline of every
   element.
3. **Flow & boundary layer** — U, ρ, T (Sutherland viscosity) and either target y⁺ or a
   first-layer height; layer count and growth. The readout shows Re, dy₁, y⁺ and the
   total stack thickness, with a live cross-section sketch.
4. **Mesh** — topology (`quad` = quad BL + recombined core, `tri` = tri core + quad BL,
   `cgrid` / `cgrid_quad` = structured layers and tail fans + triangular or quad-dominant core), max/min size,
   and optional wake refinement. Quad and Tri also offer separate wall-geometry controls.
5. **Domain** — inlet/outlet/top/bottom as multiples of chord.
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

## C-grid: tail fans

Choose **C-grid + triangular core** or **C-grid + quad-dominant core**. Every imported,
resampled wall segment gets the requested number of geometric-growth quad layers,
including the last segment on each side of the tip. At the tip both stacks continue
into a radial, all-quad fan. The core outside those blocks is meshed as one region with
gmsh's Frontal-Delaunay-for-Quads (algorithm 8) and the full-quad recombination (algorithm
3), which measured best of the options tried: 99.99 % quads and a core minimum scaled
Jacobian of 0.64 on BE122, versus 0.48 for triangulate-then-recombine.

There are deliberately **no embedded structure lines**. An inlet-to-leading-edge line and
a wake line were both built and measured: they split a row of cells but did not order the
core (and clipped lines landed mid-edge, which broke the exported boundary set).

### C-grid + structured quad blocks

Use this mode for one sharp-tailed airfoil. For multiple elements, use either
C-grid core mode or the quad/tri modes. Existing mesh files remain usable.

For a single airfoil, five mapped blocks share one periodic grid outside the unchanged inflation
stack. The rails start close to normal to the inflation ring and curve toward the
rectangle. Rows above the first three are then solved harmonically with those rows and
the box held fixed, which removes the column-width disparity that otherwise shows as
stretched cells along all four block diagonals (BE122 100 mm at 5°: worst neighbouring
column ratio 2.46x → 1.68x, core sj 0.311 → 0.414). For difficult shapes, a bounded
quality smoother moves only interior core nodes; it cannot alter the inflation stack or
the domain. These follow the boundary angle and spacing principles described by
[Sorenson and Steger, NASA][nasa-grid].

The upper/wake block boundary is placed by the mesher and the two sides share the same
cell width there, with smooth grading toward the corners, so no seam or spacing step is
visible on the top edge. The wake can take additional stations from the aft surfaces;
far-field resolution is not set by the tip sectors alone.

**The rear wall gets its own share of the columns.** The wake block owns the whole outlet
and the columns are allocated by outer length between the top edge and the outlet, with the
worst outlet cell capped at 1.8x the median. Before that, one block took a geometric ramp up
the outlet and left a single 279 mm cell at the rear wall; now every outlet column is the
same size (MSHD 0 deg: 23 cells at 12.6-34.8 mm, median 17.3 mm) and the far-field rows are
also clustered at the outer end (`_fractions(..., two_sided=0.3)`), so the last row is
~28 mm instead of ~44 mm.

**All four box sides aim at one cell width.** The layout search measures the median cell on
the inlet, top, outlet and bottom and penalises their spread (`1.1 * (max/min - 1)`), which
also moves the wake attachments forward when the outlet needs more columns than the shared
ring currently gives it. Measured on MSHD at 0 deg: inlet 12.1 mm and outlet 13.5 mm
(ratio 1.12, 31 columns each) versus 7.8 and 17.3 before. Total column count is fixed by
the wall stations, so matching the two ends moves the mid-point: to refine both, raise
`Surface pts` (90 -> 140 gives 6.4 and 8.7 mm) or the TE sectors.

**No growth toward the corners.** Each side used to ramp geometrically from its seam gap to
the corner, so cells grew steadily along the top and inlet edges. The distribution now
transitions over six intervals and is flat after that (measured side spread max/min
1.17-1.72, was up to 2.0), and the balance pass moves the block cuts until the outlet is
**0.90x the inlet** — slightly finer, as requested. Across MSHD/BE122/BE153/E174/e423 the
outlet/inlet ratio is 0.89-0.92.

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
orientation, because it shapes the wall outline rather than a mesh size. On fits the curve and samples it at
**4× `Surface pts` per side** (the documented station cap), so raising `Surface pts`
refines both the spline outline between the file knots and the wall stations: a sparse
33-point open-TE file such as Be 183-055 goes 18 → 30 → 40 `Surface pts` = 143 → 239 →
319 wall stations, instead of plateauing at its knot count. Open/blunt contours are
sampled off-knot too; before this, `samples_per_edge = 1` returned only the original
knots until `Surface pts` exceeded them. For an open/blunt TE the two physical endpoints
are moved to their midpoint *before* cosine resampling, so dense stations follow the
collapsed cusp instead of kinking around the old endpoints; at stock 18 Surface pts Be
183-055 builds in quad + Geometry layers (promoted `cgrid_quad`), `cgrid`, `cgrid_quad`
and `cgrid_blocks` without the sharp-trailing-edge rejection. Off uses the straight segments between the
imported points at `Surface pts` per side (`2 × Surface pts − 1` wall stations) and is
byte-identical. In the geometry-layer modes (C-grid, or Geometry layers checked),
`Surface pts` is the numeric wall-resolution setting: it sets the wall stations and
therefore the number of inflation columns per element. When Geometry layers is unchecked
in the unstructured mode, `Wall cells per surface` remains the numeric target instead;
the two modes should not be conflated. Smoothing can change the resulting station count
by refining near the nose, but the wall-station count per side is capped at 4×
`Surface pts`, and when Smooth outline is on the spline is sampled at that cap
(`8 × Surface pts − 1` wall stations for a closed wall loop). The former numeric `Spline density` box was replaced by the switch: zero was off, positive
values fitted the spline, and positive values above 1 produced the same station count
once the cap applied. The API still accepts legacy `spline_density` integers
for older payloads and multi-element scripts (a single-element request is collapsed to
0/1), but it is not a UI control. The resampler refuses self-intersections, folded
outlines, non-finite input and subsampling below the knot count. Smooth outline works in
every topology including C-grid, independently of the older gmsh `curveMode` spline,
which is still gmsh-only.

**The core grades from the last layer to the far-field size and then holds it.** A single
geometric series over 56 rows spent 27 of them below 1 mm, which is the thick "extra
inflation" band the operator sees around the stack, and then overshot the far field (the
outermost row measured 24-27 mm against a 13 mm tangential cell). `_fractions` now grows the
rows at 1.30 until they reach `perimeter / columns` and keeps that size for the rest: 9 rows
are below 1 mm and the outlet's outer row is 10.7-11.6 mm, so the far-field cells are
nearly square. The first core row is 1.5x the last layer (`cgrid_core_first_mult`), which
removes the 0.15 mm first row without a visible jump. Core sj is unchanged (0.330 MSHD 0 deg).
Every adjoining block uses identical node IDs, including where the core meets the
inflation stack. No unstructured fallback is used. This five-block form takes a single
airfoil.

The core builds **one column per wall station**, so wall resampling affects how the
grid leaves the nose and tail. The structured mode blends cosine spacing toward uniform
(`nose_cluster = 0.3`).
Other topologies keep their original sampling.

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

**Top/bottom boundary (Fluent export)** in section 5 sets the lateral zone types
recorded with each job (defaults to Free air, matching older jobs):

- **Free air** — `top` and `bottom` are symmetry (slip far-field boundaries).
- **Ground effect** — `top` is symmetry and `bottom` is a wall. The journal sets the
  bottom wall moving at freestream `U` in the inlet direction (+X); the `.msh` alone
  carries only the zone type, not wall motion.
- **Wind tunnel** — both `top` and `bottom` are stationary no-slip walls.

The setting does not change Gmsh geometry. It is recorded on the job and, for sweeps,
as `boundary_mode` in the manifest CSV.

Each element sizes its own inflation stack from its own chord Reynolds number, so a
short flap is not forced to the main element's y⁺. At 30 m/s: 100 mm → Re 205,378,
Cf 0.00513, dy₁ 0.007694 mm; 70 mm → Re 143,765, Cf 0.00551, dy₁ 0.007424 mm. The
ratio is (c₂/c₁)^0.1 because Cf ∼ Re⁻⁰·² and dy₁ ∼ Cf⁻⁰·⁵, so it is a few percent,
not a factor — but y⁺ then matches on both elements instead of drifting on the
smaller one. The panel lists the per-element first layer, and the job log reports
each element's Re.

**The first core cell is `perimeter / surface points`, in every topology.** That is why a
"core start" multiplier never moved it: with geometry layers the ring spacing already
exceeds it (×2 and ×8 of the last layer both produced identical meshes), and in `quad`/`tri`
gmsh ignores the layer field's far size outright (0.24 / 0.94 / 8.0 mm gave identical
cores). The control is therefore disabled and points at the knob that does the job, each
element's **Surface pts**.

**Geometry layers** (default on for `quad`/`tri`) build the inflation stack as geometry —
the C-grid strips and fans — and let gmsh mesh or recombine what is left. That is the only
construction where the layer height, the per-element sizing and the inter-element grading
are real, and it removes the gmsh boundary-layer quirks; `Wall cells`, `Curvature` and
`Wake` are gmsh-field controls and are locked while it is on.

**The gap grading is floored against the along-surface spacing.** Grading the
inter-element band from the last layer alone means a very fine y⁺ thins it without limit:
at y⁺ 0.3 the band grew to 80 rows across a 14 mm gap and the worst interior angle fell
from 23.6° to 21.1°. Flooring the grading at a tenth of the column spacing clamps that
(21.1° → 26.3°, 80 → 67 rows) and leaves the default case untouched (23.6°, 37 rows).

**Core start size only exists where the layers are geometry.** In `quad`/`tri` the layer
stack is a gmsh `BoundaryLayer` field, and gmsh 4.15 ignores its `SizeFar`: 0.24, 0.94 and
8.0 mm gave byte-identical cores (26,290 quads, same sj). The documented alternative — a
Distance/Threshold background on the distance to the wall — inverts cells right where the
layers sit (measured 1,805 concave quads, min scaled Jacobian -1.0 and 4.6x the cell
count), and prescribing finer wall spacing kills the quad recombination (16 -> 1,991
triangles, sj 0.328 -> 0.287). The geometry-layer C-grid modes cannot move it either:
`setTransfiniteCurve(curve, 2)` pins one segment per interface edge, so ring point sizes
0 / 1 / 2 / 4 / 8 / 16 x the last layer gave identical meshes (3,866 core quads, first-row
median 1.862 mm every time). Only the mapped topologies have a real first-row control
(`cgrid_core_first_mult`), and the UI now locks "Core start size" in every topology where it
cannot act — it was still live in `cgrid`/`cgrid_quad`, which is where it was reported — with
the reason in the tooltip.

**Channel cell size** is what refines the gap in every non-mapped topology. It takes a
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

**Core aspect cap** defaults to 8 in the structured quad mode. It moves only core nodes,
leaving the inflation layers, fan and box fixed. Set it to 0 to skip the optimization.

**First core row** sets the ramp off the inflation stack as a multiple of the last
layer (default 1.5). It is the one control that moves the core's first cell: measured
on a 12-layer stack, the near-wall core thickness at the 5th percentile runs
0.072 / 0.109 / 0.221 / 0.391 mm for 1.0 / 1.5 / 3.0 / 6.0.

**The inter-element gap is held near-wall fine.** Each channel is graded from both
inflation faces with the widest cell capped at 4× the first core row, rather than
relaxing toward the far-field size in the middle, because that is where the two
boundary layers meet. On the BE122/MSHD pair the gap went from 36 rows (1.07 mm
median step) to 43 rows (0.71 mm widest).

For the MSHD test section at 100 mm, 16 layers, 16 TE sectors, 56 core rows, and a
2/4/2/2-chord domain, the structured mesh passes at −12°, 0°, and +12°. The core
minimum scaled Jacobian is around 0.44 at 0° and +12° (quality floor 0.20); every
cell is a quad.

[nasa-grid]: https://ntrs.nasa.gov/citations/19810006208


**Wake guide line** (on/off, default on) embeds one curve from the outer fan arc to the
outlet, so the core behind the airfoil is split into ordered bands. One line only: two
lines from the same arc degenerate (29,764 triangles, gates fail) and three do not
finish, so genuine multi-band wake control needs transfinite blocks rather than more
embedded lines. A guide is only
placed where it has at least half a chord of clear downstream room; a guide that would
clip the next element is dropped rather than left as a stub (a stub measurably took the
core SICN from 0.29 to 0.013). For the quad core, if a guide degrades the recombination
below the core floor the mesh is rebuilt without it and the job log says so.

**Core start size** (× last layer) is honoured by the C-grid: the core resumes at
`dy1 · growth^(layers-1) · multiple` instead of jumping straight to max size, capped at
6× the local ring spacing. Measured on BE122: 6431 / 6246 / 5975 cells for 0 / 2 / 6.

**TE fan sectors** (even, 4–80; default 10 in the UI and 16 in the Python API)
sets the angular subdivisions in each fan.
The first ring pairs sectors into quads at the cusp; subsequent rings use one quad per
sector. Radial spacing follows the wall stack. Because each cusp cell spans 4π/sectors,
more sectors means thinner tip cells: measured minimum tip sj is 0.69 at 8 sectors, 0.37
at 16, 0.30 at 20 and 0.15 at 40, while the layer and core cells stay above 0.36 and 0.38.
The tip is graded separately (`fan-tip min sj`, floor 0.15) so a fine fan is not reported
as a broken mesh. **Wake refinement** sizes only the unstructured core; the wake itself
is the structured fan. Min/max size applies to the core, not to the prescribed layers.
Its band takes a start offset along the wake axis (negative moves it ahead of the
trailing edge) and separate start/end half-widths, so it can be shaped as a triangle,
trapezoid or square.
TE thickness and native fan settings are not offered. Controls the C-grid block cannot
honour (wall splines, the global wall-cell count, curvature sizing, the TE layer cutoff)
stay visible but disabled, with the reason in the tooltip, so the difference between
topologies is explained rather than hidden. Wall density comes from each element's
**Surface pts** field, and the approximate size-map preview is not available for C-grid.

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
- Live jobs: two-element BE122 125 + BE153 105 stack, both C-grid modes — 310 fan quads
  per element, 0 inverted, gates pass; quad-dominant leaves 8 triangles.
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

## Known limits

- **The legacy all-structured O-grid is gone.** Its analytic shell blending produced 78
  inverted quads and cells up to 1.6e6 mm², so the mode could only ever raise. The
  C-grid supersedes it with blocking that conforms.
- **Wake refinement** is experimental and **off** by default. gmsh's `BoundaryLayer`
  field cannot be combined in a `Min`, so wake sizing is registered as the background
  field instead (this does keep the layers: dy₁ stays correct). Measured on NACA2405:
  with `wake_strict=False` (default) the mesh stays clean — 0 inverted, 24 triangles —
  but the wake is only ~1.15x denser than the surrounding field; with
  `wake_strict=True` the wake is 3.6x denser and one cell inverts. Strong, inversion-free
  wake refinement needs a wake block in the blocking, not a size field.
- **Trailing-edge fan**: the classic Gmsh boundary-layer modes do not build one
  at a sharp cusp. C-grid modes build an explicit quad patch instead.
- Worst-cell quality sits around 0.20–0.24 at a sharp trailing edge (99.9 % of quads are
  above 0.6) for the same reason.
- Element limit is seven: upload, placement, and the browser UI accept up to seven elements
  for every topology (they are topology-agnostic). `cgrid_blocks` (structured quad blocks)
  mesh requests reject stacks with more than one element — that topology takes one
  sharp-tailed airfoil. Seven-element meshing and export was verified end-to-end by a
  four-topology matrix of real `/api/mesh` jobs on a seven-element synthetic stack
  (NACA-like profiles, chords 100, 80, 55, 70, 90, 110, 65 mm, vertical offsets 2.2 chord
  each, aoa 0): `cgrid` and `cgrid_quad` with default sizing; classic `quad` and classic
  `tri` (`layered_core` off) with height-mode sizing (dy1 0.02 mm, 12 layers, growth 1.2).
  All four jobs finished `done` (the enforced quality gates passed) and each reopened
  MSH 2.2 had 118 boundary lines in every `airfoil_1_wall`..`airfoil_7_wall` zone plus a
  non-empty 2D `fluid` zone. The browser harness uses its own synthetic seven-element
  fixture and verifies only the UI default (`quad` + Geometry layers checked): it posts
  `layered_core=true` and the completed job reports effective topology `cgrid_quad`
  (positive `cgrid_core_quads` and wake rows/columns, seven wall zone names in job
  metadata) without reading the MSH artifact. Classic `quad`/`tri` at the default y+1
  16-layer sizing are not part of the verified matrix; not every placement is meshable.
  The mesh and generated journal are 2D only.

## Layout

```
airmesh.py                    entry point (host/port/browser)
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
airmesh/sizefield.py          background size field for previews
airmesh/spline.py             smooth-outline interpolation (arclength cubic)
airmesh/thin_airfoil.py       thin-airfoil outline lift estimate
airmesh/mesher.py             gmsh model, BL field, topologies, MSH export
airmesh/cgrid*.py             C-grid blocks, relaxation, aspect cap
airmesh/block_tfi.py          transfinite block interpolation
airmesh/channel_size.py       inter-element channel size field
airmesh/quality.py            signed Jacobian + gates
airmesh/topology.py           quad/tri/structured strategies
airmesh/export_msh.py         MSH 2.2 writer/reader
airmesh/export_fluent.py      native Fluent MSH writer
airmesh/fluent_cli.py         subprocess converter for Fluent export
airmesh/fluent_journal.py     renders the Fluent solver journal for each case
airmesh/gmsh_open.py          Open-in-Gmsh desktop launch
airmesh/script_emit.py        regenerable case script emission
airmesh/preview.py            crop/overview rendering
airmesh/preview_cli.py        preview subprocess entry
airmesh/processes.py          subprocess/headless helpers
static/                       single-page UI (no build step)
tests/                        pytest suite (unit + gmsh integration + hardening)
```