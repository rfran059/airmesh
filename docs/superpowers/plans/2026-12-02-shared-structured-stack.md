> **HISTORICAL / SUPERSEDED.** This plan is kept for the design record only.
> It describes modules and behaviours that are **not** in the shipped code
> (it names `cgrid_stack` / `cgrid_channels`, which do not exist in
> `airmesh/`). Do not treat any claim here as current — read the code and the
> README for the actual contract.

# Shared structured stack implementation plan

**Goal:** Export conforming mapped quads around two to five streamwise-ordered sections, including chordwise-overlapping flaps whose inflation rings are separate.

**Architecture:** Preserve the existing inflation and working tandem mapper. Cover the gaps with contiguous ring-to-ring strips, then follow the exposed top/bottom surfaces and the two ends as one perimeter. Fit four exterior blocks on this perimeter; allow fixed-boundary signed-area optimization of the structured lattice when a straight rail seed folds. Never recombine triangles or change the requested geometry.

- [x] Add and run red coverage for two and three separated, overlapping walls. Check exported edges and area, inversion and a core scaled-Jacobian floor.
- [x] Assemble the channel and exterior grids in `airmesh/cgrid_channels.py`; keep conforming interfaces by using the original node IDs on contiguous arcs.
- [x] Route structured stacks from `airmesh/cgrid_stack.py`, preserving the established two-element path where it already fits.
- [x] Update the UI and README to report scope and clean rejection. Run the full suite and live API with BE122/MSHD at the reported absolute placement, then reread and audit the exported files.

Verified through the live API on two and three overlapping elements. Four elements
also built in a direct builder probe; the five-element stress probe did not finish
within its test budget. The element-count limit is not a guarantee that every
placement has a valid layout.

Review focus: projected overlap versus contact, reversed side of the channel, spanwise ordering, middle ring arc conflicts, and numerical rejection without touching the other meshing modes.
