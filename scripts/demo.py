#!/usr/bin/env python3
"""Open the recorded flight straight from a checkout. Only Python is needed."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from activebench.demo import main

if __name__ == "__main__":
    main(prog="python3 scripts/demo.py")
