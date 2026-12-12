> **HISTORICAL / SUPERSEDED.** This plan is kept for the design record only.
> It describes modules and behaviours that are **not** in the shipped code
> (it names `cgrid_stack` / `cgrid_channels`, which do not exist in
> `airmesh/`). Do not treat any claim here as current — read the code and the
> README for the actual contract.

# Channel blocking for overlapping flaps — design (next step)

Status: **superseded** by [shared structured stack](2026-12-02-shared-structured-stack.md).
The remainder is the discarded prototype, not the shipped algorithm.
In that prototype, the channel strip was written and measured locally
(`_pocket_candidates` in `airmesh/cgrid_stack.py`), but it is not wired in because the
far-field layout for the resulting ring is unsolved. Do not enable it until the layout
below exists.

## What is already proven

- Strip with **straight columns** (`bend=0`): sj 0.545 on BE122 + E174 at 15°, gap 0.8c /
  0.2c. Any bend > 0 folds the last row (sj −1.0) because the gap is ~26 mm wide.
- Pair the two chains by **normalised arc length**, not node index — the fore ring
  clusters its stations at the trailing edge (0.03 mm) and an index pairing crosses
  columns there.
- Keep both chains in **ring order**. Reversing them makes `_join` treat the covered arc
  as the forward arc, and the merged ring loses one element entirely (bbox collapsed to
  x ≤ 100 while the flap reaches 152).
- With the strip covering the whole channel, the merged ring is the union outline with
  two chords (mouth and exit) and has **no enclosed bay**: bbox spans the fore nose to the
  flap trailing edge. Verified.

## The blocker

`_extremes` assigns box corners to the outline's silhouette extremes. On an overlapping
pair the **flap trailing edge is the rightmost point of the whole outline**, so the
bottom-right and top-right extremes resolve to the same node and the outlet side of the
box receives zero columns. `_exterior` then refuses before building any rows.

## Design: share the blocking, cut on the elements' own surfaces

This follows the operator's suggestion: one element is divided along its top and bottom
surfaces, so a stack should be divided by the **top surface of the top element and the
bottom surface of the bottom element**, with the inter-element channel as its own block
rather than a bay in the far field. Concretely, the four far-field cuts sit on ring
positions that already exist:

| cut | ring position | why |
|---|---|---|
| mouth, fore side | first node of the strip's mouth column (`fpart[-1] + 1`) | start of the channel block |
| mouth, aft side | last node of the same column (`+ rows - 1`) | start of the upper block |
| exit, aft side | last node of the strip's exit column (`apart[-1] + rows`) | end of the upper block |
| exit, fore side | first node of the exit column (`apart[-1] + 1`) | start of the wake/lower block |

Blocks then are: inlet (fore LE arc), lower (fore lower surface), wake (behind the fore
TE), upper (flap upper surface), and the channel strip itself. All boundaries are whole
columns shared by node ID, so the mesh stays conforming without interpolation.

Implementation notes:

- `_join` already returns `fpart`/`apart`, so both column positions are available without
  new bookkeeping; only the corner sequence (which cut goes to which box corner) is new.
- The outlet side must be fed by the arc between the exit-aft cut and the mouth-aft cut
  *through the flap's trailing edge*, i.e. the upper block owns the top-right corner and
  the wake block owns the bottom-right. Assign by walking the ring and checking which
  arc contains the maximum y (top) and maximum x (outlet).
- Keep `_extremes` as the fallback for rings without chords.

## Acceptance

- Tandem test at BE122 100 mm @5° + E174 80 mm @18°, front→front 0.8 / 0.2: zero
  triangles, zero inverted, `cgrid_slot_rows > 0`, both wall zones present, core sj above
  `quality.SJ_FLOOR`.
- The four existing non-overlapping placements and the 12-case matrix must not change.
