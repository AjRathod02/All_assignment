"""Backward-compatible entry point — use streamlit_app.py for submission."""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "streamlit_app.py"
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
