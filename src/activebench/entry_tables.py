"""Tables of the platform that hold one row per registered method name.

The released distribution registers the adapters of the published comparison (``activebench.registry``), and
the tables of the platform that are keyed by a registered name hold the rows of those entries: which entries
are independent baselines, which adapter class takes a declared clearance as a native setting, which source
repository a provenance record names. A checkout that carries further registry entries
(``activebench.registry_archive``) also carries ``activebench.entry_tables_archive`` with the complete tables
for all of its entries. ``table`` returns the rows written at the call here, and that module's table there.
"""
import importlib
import importlib.util


def table(key, released):
    """The table ``key``: ``released`` in the released distribution, the complete table where a checkout has one."""
    if importlib.util.find_spec('activebench.entry_tables_archive') is None:
        return released
    return importlib.import_module('activebench.entry_tables_archive').TABLES[key]
