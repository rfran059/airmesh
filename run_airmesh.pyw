#!/usr/bin/env pythonw
"""No-console desktop launcher for the airmesh host.

Double-clicking this file starts the detached airmesh host and exits, so the
short-lived launcher process does not leave a terminal window open.
"""

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENTRY = ROOT / "airmesh.py"
os.environ["AIRMESH_DESKTOP_LAUNCHER"] = "1"
sys.argv = [str(ENTRY)]

# The package is named ``airmesh``, so the root entry point has to be loaded
# by path; importing by name would import the package and find no ``main``.
spec = importlib.util.spec_from_file_location("airmesh_entry", str(ENTRY))
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)
raise SystemExit(entry.main())
