# Airfoil-first mesh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Resolve quad-dominant gap-interface sizing independently of building the structured replacement.

**Architecture:** A geometry helper picks the bounded gap band and refines its incident stations before inflation. A separate prototype validates a patch graph whose local seams are independent of the far field.

**Tech Stack:** Python 3.12, NumPy, Gmsh 4.15, pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-foil-first-design.md`

## Global Constraints
No Git here: retain pre-edit source copies. No changed inflation heights or growth. Structured core requires <=8:1, positive corners and exact seams; no silent fallback to hybrid.

## Review Focus
No requested channel: no geometry changes. Reversed vertical placement: follow the facing side, not always the bottom in global coordinates. Narrow gap: keep positive geometry and bound subdivision. Requested reach beyond aft TE: stop the target band at the foil. Multiple gaps: validate proximity before refining a different foil.

### 1. Quad-dominant band and stations
- [x] Add failing geometry tests for aft-surface following, finite reach and a shorter shared edge in the built interface.
- [x] In `channel_size.py` follow the closest exposed aft contour intersection and stop nominal channel targeting at aft TE. In `cgrid.py` thread the same band through geometry and field; locally subdivide wall stations before `_structured` without changing layer heights.
- [x] Build the BE122 export; use edge incidence to identify cells sharing the final layer. Check their edge-length distribution, no inversion, conformance and unchanged wall-normal height; exercise channel-off and far-field regressions.
  Measured: p90 longest edge of interface-sharing core cells 0.197 mm (overlap) / 0.201 mm (aft underside) at a 0.20 mm target; 10 channel tests plus 2 sweep-output tests green.

### 2. Airfoil-first structured topology
- [x] Prototype independently of production in scratch with exact shared boundary IDs: gap, local wraps and downstream patches before far field.
  9-block graph, conformity exact (778 boundary edges, every interior edge twice). Channel block 25x13, sj 0.424, aspect 9.79, 2 cells >8:1.
- [ ] Check near-field conformance/coverage/corners and regional aspect before connecting the box. Add count transitions outside the first core cells if needed.
  Blocked on measured facts: two of the four bands still fold at the TE cusp (sj -0.24 / -0.36). The far field is now a single bend-railed block with the box corners anchored on the hull's diagonal extremes; scoring the *exported* cells (not the raw lattice, which reads inverted because of the winding convention) puts the best candidate at 576 folded cells of 14,314 (4 %), down from 13,453. What remains is concentrated where the hull's dense cusp columns (0.09 mm) meet a 760 mm box side, so the fix is the many-to-one column transition (hull ~422 -> box ~120) via the 4->2 template measured earlier (6 quads, sj 0.476), placed outside the first core cells.
- [ ] Validate a full export against 8:1 and minimum angles without relying on the old ring-to-box generator. Only then integrate and run both modes and the full suite.
