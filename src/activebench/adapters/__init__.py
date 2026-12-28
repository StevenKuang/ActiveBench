"""Method adapters: wrap external method repos behind the ActiveAgent interface."""
from pathlib import Path

# The adapters of this directory resolve first. A checkout may add directories of further adapter modules next
# to them, named with one leading underscore; they are searched afterwards, in name order.
__path__.extend(str(path) for path in sorted(Path(__file__).parent.glob('_*'))
                if path.is_dir() and not path.name.startswith('__'))
