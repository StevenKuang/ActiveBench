"""Compatibility entry; implementation belongs to campaign_editor.backends.activebench.evaluation."""
import importlib
import sys

try:
    _module = importlib.import_module('campaign_editor.backends.activebench.evaluation')
except ModuleNotFoundError as exc:
    if exc.name == 'campaign_editor':
        raise ModuleNotFoundError("Campaign Studio moved to campaign_editor; install activebench[editor] or campaign-editor[activebench].") from exc
    raise

if __name__ == '__main__':
    raise SystemExit(_module.main())
else:
    sys.modules[__name__] = _module
