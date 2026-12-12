"""Windows Explorer entry point: start airmesh without opening a console."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("airmesh.py")), run_name="__main__")
