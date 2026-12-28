"""Compatibility entry for the packaged collision preparation tool."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from activebench.collision_builder import *  # noqa: F401,F403

if __name__ == '__main__':
    main()
