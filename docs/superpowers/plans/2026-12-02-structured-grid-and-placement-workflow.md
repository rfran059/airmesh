# Structured-grid quality and placement workflow

**Goal:** Preserve hard inflation and conformal all-quad blocking while smoothing nose/tail transitions, resolving the inter-element gap, and completing the setup-to-Gmsh workflow.

## Approach

- Measure corner sine, rail direction changes, and across-gap step sizes separately. A positive Jacobian alone does not measure an abrupt directional kink. Keep the imported wall and inflation fixed during core smoothing. At incidence, use station along each foil's own chord and the original surface order, rather than classifying converging or cambered surfaces by height alone.
- Grade a denser across-gap lattice from both inflation interfaces, with a lower growth ratio and a bounded row count. Build its seam before assembling the shared perimeter so the far-field layout stays conformal. No changes to `cgrid` or `cgrid_quad`.
- Reuse the placement and domain calculations for a debounced coordinate-only preview. Render an optional separately placed outline with no influence on the mesh, domain, collision checks, or sweeps.
- Persist the light/dark choice and respect the initial OS theme. Open only a successful job's Gmsh artifact using a local server action without a browser-supplied file path. Button order: Generate mesh, Open in Gmsh, Run sweep.

## Verification

- Reproduce the screenshots with the saved mesh and available settings, then test a fresh BE122/MSHD pair at the reported angles and at varied main/flap and whole-stack incidence. Confirm all quads, positive corners, edge incidence/area, unchanged wall-normal first height, and finer gap spacing. Compare local turn statistics at both noses and tails.
- Exercise the preview, outline uploads, theme persistence, generation and native handoff against the integrated live app, including invalid files/missing mesh cases. Run pytest and JS syntax checks. Do not overwrite the operator's original exports.
