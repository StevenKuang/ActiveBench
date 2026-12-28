"""Compatibility entry point for activebench.eval.coverage_cli."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from activebench.eval.coverage_cli import main
    main()
else:
    import importlib
    sys.modules[__name__] = importlib.import_module('activebench.eval.coverage_cli')
