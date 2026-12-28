"""Compatibility entry point for activebench.visualization."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from activebench.visualization import main as main

if __name__ == "__main__":
    main()
