"""Compatibility entry point for activebench.campaign_stages."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    from activebench.campaign_stages import main
    main()
else:
    import importlib
    sys.modules[__name__] = importlib.import_module('activebench.campaign_stages')
