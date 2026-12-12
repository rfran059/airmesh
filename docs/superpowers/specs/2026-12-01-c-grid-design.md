# Single-element C-grid

Use an open structured strip around a sharp trailing edge, with separate upper/lower layer directions at the coincident wall endpoints. Continue those layer rows into a radial all-quad fan around the cusp, with an independent sector count. Each leading edge carries a gridline that continues upstream into the core as a constrained edge. Outside the structured blocks, mesh the rectangular far field with triangles (C-grid) or a recombined quad-dominant core (C-grid quad). 1-5 elements are supported, one block each, all stitched to a single core. Keep Quad and Tri modes unchanged; do not expose thickness or the Gmsh fan. A fully structured far field was dropped because it couples wake and domain resolution and an unstructured wake is acceptable.

First checkpoint: one sharp section, including rotation and either contour winding. Boundary-layer count sets the rows on each side of the wake seam; an independent wake-column count sets streamwise subdivisions of the short patch. Reject unsupported geometry or invalid blocks without writing a mesh. Use the existing MSH 2.2 zone contract and both trailing-edge previews. Stacks are outside this checkpoint.

Verify the exported mesh: manifold shared edges, the requested first layer and complete wall coverage, structured tail dimensions, zero inverted cells, wall and far-field zones, and the job/preview path.
