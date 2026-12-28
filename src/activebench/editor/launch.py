"""Lazy optional Campaign Studio command compatibility."""
import importlib


def _launch(argv):
    try:
        main = importlib.import_module('campaign_editor.cli').main
    except ModuleNotFoundError as exc:
        if exc.name == 'campaign_editor':
            raise SystemExit("Campaign Studio is provided by campaign-editor. Install activebench[editor] or campaign-editor[activebench].") from None
        raise
    return main(argv)


def server_main(argv=None):
    import sys
    return _launch(list(sys.argv[1:] if argv is None else argv))


def campaign_main(argv=None):
    import sys
    return _launch(['campaign', *list(sys.argv[1:] if argv is None else argv)])
