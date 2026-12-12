"""CLI wrapper so preview rendering runs in its own process.

gmsh.initialize() installs a SIGINT handler and is only legal on the main thread of
the main interpreter, so anything that touches a mesh runs here, out-of-process.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="render an airmesh preview PNG")
    ap.add_argument("--msh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=("crop", "overview"), default="crop")
    ap.add_argument("--station", type=float, default=0.25)
    ap.add_argument("--window", type=float, default=0.05)
    ap.add_argument("--chord", type=float, default=240.5)
    ap.add_argument("--le-x", type=float, default=0.0)
    ap.add_argument("--le-y", type=float, default=None)
    ap.add_argument("--dy1", type=float, default=None, help="first-layer height (mm) for the tight panel")
    ap.add_argument("--total", type=float, default=None, help="total inflation thickness (mm)")
    ap.add_argument("--te", type=float, nargs=2, metavar=("X", "Y"), help="exact trailing-edge centre (mm)")
    args = ap.parse_args(argv)

    from . import preview

    if args.kind == "crop":
        preview.crop_png(args.msh, args.out, station=args.station, window_c=args.window,
                         chord_mm=args.chord, le_x=args.le_x, py_center=args.le_y,
                         dy1_mm=args.dy1, total_mm=args.total, te=tuple(args.te) if args.te else None)
    else:
        preview.overview_png(args.msh, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
