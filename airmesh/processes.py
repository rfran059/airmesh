"""Process options for console-free background workers on Windows."""
import os
import subprocess


def headless_kwargs(platform: str = os.name) -> dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if platform == "nt" else {}
