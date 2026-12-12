> **HISTORICAL / SUPERSEDED.** This plan is kept for the design record only.
> It describes modules and behaviours that are **not** in the shipped code
> (it names `cgrid_stack` / `cgrid_channels`, which do not exist in
> `airmesh/`). Do not treat any claim here as current — read the code and the
> README for the actual contract.

# Structured core for multi-element stacks — design and final build

Status: **shipped** as `airmesh/cgrid_stack.py` (five blocks: one slot + four far-field).
Single-element `cgrid_blocks` remains the working baseline (MSHD/BE122/BE153/E174/e423
pass at −18°…+12°); two elements route to the stack module from `mesher._build_cgrid`.
Everything below the next section is the design record that led there — the 14-block and
nine-block topologies described later were abandoned.

## Shipped design

`_element(contour, params)` builds each element's inflation stack and interface ring
independently (unchanged code). Then:

1. `_slot_candidates` proposes `(f, a)` pairs — a chain on the fore ring and one on the aft
   ring — whose chords progress the same way and whose join vectors all point downstream.
2. `_slots` lays an all-quad strip between each pair, graded from both layer stacks, and ranks
   the candidates by `(strip wide enough, min(sj, .55) + .55 * worst shoulder exit cosine)`.
   The width test matters: a slot that passes its own Jacobian check can still leave the
   merged perimeter pinched to a sliver, and then the far-field bands have no room to turn.
3. `_join` merges the two rings and the slot's interior nodes into one periodic contour; the
   slot's two side columns are reused by the exterior grid, so the interface is conforming by
   construction (shared node IDs, never interpolation).
4. `_layouts` assigns ring cuts to the four box corners and optionally redistributes the top
   and bottom sides with a `sin²` shift (rejecting anything that makes the side spacing
   uneven by more than 1.6x).
5. `_exterior` builds the far-field rows with curved Bézier rails, blending the raw ring
   normals toward the box destination near the slot shoulders (raw normals cross neighbouring
   columns there), and stops the search as soon as a layout clears sj 0.30.

Build order is `fore.layers`, `aft.layers`, slot quads, then the four far-field blocks; all
share `ids[-1]` as the box row. Gates: every block above `quality.SJ_FLOOR`, edge incidence
`{1,2}`, boundary edges equal to the zone edges, and area balance, all asserted in
`tests/test_cgrid.py::test_tandem_structured_export_is_conforming`.

### Known limit

A very deep flap overlap (flap leading edge 15 % chord ahead of the main trailing edge with
an 11 % chord vertical offset at 12° relative incidence) leaves the two inflation rings
pinched at the slot; every candidate layout folds in the far field and the build is refused
with `Structured stack cannot fit its far-field blocks around these two elements`. Eleven of
twelve placements in the tandem matrix build, including every non-overlapping one. Closing
this needs a different blocking (the gap as its own block), not a better search.

## Why a stack is not just "the same code twice"

The single-element core is one periodic ring fanned onto the four box sides. A stack breaks
two assumptions:

1. **The fluid region is multiply connected.** Two disjoint aerofoils mean the domain has
   three boundary components (box, body 1, body 2). No single ring can be conformingly
   mapped over it: the gap between the bodies is fluid that connects the slot (front) to the
   wake (rear), so it cannot be collapsed into one closed curve.
2. **The wake of the forward element runs into the aft element's field.** Element 1's fan
   arc and its wake band must terminate on element 2's ring or pass beside it, which means
   the wake block is no longer a fan to the outlet.

## Topology (14 blocks for two elements)

```
                top edge
        +------------------------+
   inlet|  E1-upper  |  E2-upper |outlet
        |            |           |
        |  nose1 (2) | nose2 (2) |
        |  E1-lower  |  E2-lower |
        +------------------------+
                 bottom edge
```

Per element, the existing five blocks are reused verbatim (upper, two nose halves, lower,
wake). What changes is the **outer side** each of them maps to:

| block group | outer side |
|---|---|
| E1 upper / lower (forward blocks) | inlet, top and bottom edges up to the stack split |
| E1 nose halves | inlet, as now |
| E1 wake | **split**: the part of the band upstream of E2 maps to E2's ring; the rest maps to the outlet |
| gap blocks (2) | E1 aft-lower ring ↔ E2 fore-upper ring (and the mirror pair on the lower side) |
| E2 upper / lower / nose | top/bottom and outlet, as now |
| E2 wake | outlet |

The gap blocks are the new machinery. They are plain four-sided blocks whose inner chains are
**ring stretches of different elements**, which the current `_rails` already supports (it
takes any inner chain and any outer polyline); what has to be added is the pairing:

* choose the gap window by chord fraction on both elements (`t1 ∈ [0.55, 1.0]` of the forward
  element's lower surface, `t2 ∈ [0.0, 0.45]` of the aft element's upper surface),
* build the rails along the *bisector* of the two surfaces, not the normal of either, so the
  block does not shear as incidence is added,
* grade the rows from each wall's last inflation height (`_matched`-style) so both ends keep
  their own boundary layer untouched.

## Feasibility checks done so far

* `_rails`, `_matched`, `_graded` and `cgrid_relax.relax` are all chain-agnostic: they take
  two node lists and a grading, so they can map ring₁→ring₂ with no changes.
* The fan (`cgrid._structured`) is already per element; nothing in it assumes one body.
* The exporter (`export_msh`, `export_fluent`) already takes a boundary dict with
  `airfoil_N_wall`, so two walls need no format work.
* The failure mode to expect is the same one the single-element work hit: a rail that starts
  normal to a clustered leading edge and then has to reach a distant far point folds. The
  curved-rail parameterisation with the relaxation fallback is the mitigation, per block.

## Milestones

1. **Gap blocks only** (no wake interaction). Two tandem elements separated by ≥ 0.25 chord,
   gap meshed by two blocks, E1 wake still fanning to the outlet. Success = 0 inverted,
   core sj ≥ 0.2, and the gap cells' first height equal to each wall's last layer.
2. **Wake split.** E1's wake band stops on E2's ring; the remainder of E1's wake continues
   beside E2 to the outlet. Success adds: no sliver at the split, monotone rows across it.
3. **Overlapping stacks** (the real slat/main/flap case) — the slot becomes a gap block pair
   with incidence-dependent bisector rails, and the nose of E2 sits inside E1's wake band.

Milestone 1 is the point where the UI can allow `cgrid_blocks` with two elements; until then
the mode keeps refusing stacks with the message it already gives.

## What was tried (measured, 2026-12-02)

**Vertical split-plane decomposition — rejected.** Build the aft element's C-grid in the
right sub-box, take its inlet nodes as a prescribed outlet for the fore element's C-grid, and
weld the two node-for-node (`_layout(..., prescribed=...)` plus a `cgrid_stack` merger). It is
conforming and needs no interpolation, but it only works when the elements are far apart: at
a 6 mm tandem gap the fore element's wake has 6 mm of box behind its trailing edge, so the
wake block cannot be built at all (`Structured core cannot connect the inflation stack to
this far field without folding`). The gap *is* the wake's room, and the aft element occupies
it.

**Conclusion:** the wake must terminate on the aft element's surface, not on a plane in the
gap. E1's wake block's outer side should be a stretch of E2's inflation ring (a ring-to-ring
block, which `_rails` already supports since it takes any node chain), and E2's nose/upper/
lower blocks fan from the rest of its ring to the box. That is the flap blocking proper, and
it is the next thing to build; the split-plane code was removed rather than left half-wired.

## Ring conventions that cost the most time

`cgrid._structured` returns the interface ring as **TE -> lower surface -> LE -> upper
surface -> TE -> fan arc**, with `ring[0]` and `ring[wall_count-1]` the *same* trailing-edge
node. Measured on BE122: `le = 88`, `wall_count = 179`, `n = 194`, `station[0] = 0.999`,
`station[11] = 0.927`, `station[88] = -0.003`, `station[170] = 0.955`, `station[178] = 1.001`.

So: lower-surface cuts use `idx <= le`, upper-surface cuts use `idx >= le`, and any chain
that wraps the trailing edge must visit the TE **once** — a plain wraparound chain repeats it
and every cell in the band degenerates to sj = -1.

## Flap blocking: state of the build

The nine-block topology was implemented and reached **seven valid blocks** (all four fore
blocks, both aft far-field blocks and the aft wake: sj 0.49-0.75) with the two wake bands
between the fore trailing edge and the aft leading edge still folding. The remaining defect
is index bookkeeping, not geometry: the wake bands must pair *corresponding* stations
(fore TE <-> aft LE, then both walking downstream), and the outer slices must be built with
the same orientation as the inner chains. Work from this block list:

* fore: `u..a -> top`, `u..LE -> inlet`, `LE..l -> inlet`, `l..b -> bottom`
* wake: `a..TE -> aft[LE..LE+n_up]`, `TE..b -> aft[LE..LE-n_lo]`
* aft: `LE+n_up..a2 -> top`, `LE-n_lo..TE -> bottom`, `a2..b2 (through the arc) -> outlet`

with `n_up = TE - a + 1`, `n_lo = b - TE + 1` relative to the aft's LE.
