"""Methods that live outside this repository register themselves here.

ActiveBench never names a method package. A method distribution makes itself known by shipping one small module
in the namespace package ``activebenchcontrib``: a directory of that name, without ``__init__.py``, next to its
own package. It is found on ``PYTHONPATH`` and after ``pip install`` alike and needs no environment variable, so
it is seen by the launcher, the simulator's process and every worker the same way. ActiveBench imports each
``activebenchcontrib.<name>`` once and calls its ``register(platform)``.

The module must stay import-light: it runs in the simulator's process too. It declares lazy callables and imports
its method only inside them.

    def register(platform):
        platform.method('my-method', build, default_env='my-env', realtime_factory_inputs=[])

What ``platform`` accepts:

``method(name, factory, *, default_env=None, required_clock_mode=None, native_reconstruction=None,
realtime_factory_inputs=None, provision_options=None)``
    A registry entry (``activebench.registry``), with the same fields as the entries of this repository:
    ``factory(options)`` returns the agent; ``default_env`` names the conda environment of its worker;
    ``realtime_factory_inputs`` is the reviewed list of benchmark-owned constructor inputs the real-time loader
    hands to the factory (``activebench.plugins.FACTORY_RESERVED_KEYS``); ``provision_options(options)`` returns
    the options the legacy loader passes on. A name that exists already is refused.

``agent_record(module, name, adapt)``
    ``adapt(agent)`` returns an agent whose ``info()`` is an ``activebench.api.MethodInfo``, for agents whose own
    record type is the class ``name`` of ``module`` (``activebench.plugins.adapt_agent``).

``source_package(name)``
    A Python package whose sources belong to this method: campaign code digests include it, and the source guard
    of cells that fly only this repository's baselines leaves it out.

``former_name(sha256, name)``
    A name the method ``name`` was registered under before, given by the sha256 of its UTF-8 text. Campaign
    documents frozen before a rename keep naming the method by it; ``campaign.resolve_methods`` reads such a
    roster entry as ``name`` (``current_name``). The digest keeps the old name out of the new code.

``capability(agent, key, value)``
    A method-owned stage that a platform tool calls for cells of ``agent``. Keys in use:
    ``terminal_checkpoint`` (``activebench.terminal_persistence``: ``{'required': options -> bool, 'program':
    text run by the method's interpreter}``) and ``terminal_archive_authenticator``
    (``activebench.eval.native_final``: ``episode path -> audit``).

A new method does not need any of this: ``--agent package.module:factory`` and ``--agent /path/agent.py:factory``
fly an adapter without registration (``activebench.plugins.build_external``).
"""
import hashlib
import importlib
import pkgutil

NAMESPACE = 'activebenchcontrib'
CAPABILITIES = frozenset({'terminal_checkpoint', 'terminal_archive_authenticator'})
METHOD_FIELDS = ('default_env', 'required_clock_mode', 'native_reconstruction')


class Registration:
    """What the method packages of this interpreter declared. One instance per process (``registration()``)."""

    def __init__(self):
        self.methods = {}
        self.realtime_factory_inputs = {}
        self.provision_options = {}
        self.agent_records = {}
        self.source_packages = []
        self.capabilities = {}
        self.former_names = {}
        self.modules = []

    def method(self, name, factory, *, default_env=None, required_clock_mode=None, native_reconstruction=None,
               realtime_factory_inputs=None, provision_options=None):
        if not isinstance(name, str) or not name or ':' in name:
            raise ValueError('a registered method name is a non-empty string without ":"')
        if name in self.methods:
            raise ValueError('method %r is registered twice' % name)
        if not callable(factory):
            raise TypeError('the factory of %r is not callable' % name)
        entry = {'factory': factory, 'default_env': default_env}
        if required_clock_mode is not None:
            entry['required_clock_mode'] = required_clock_mode
        if native_reconstruction is not None:
            entry['native_reconstruction'] = native_reconstruction
        self.methods[name] = entry
        if realtime_factory_inputs is not None:
            self.realtime_factory_inputs[name] = list(realtime_factory_inputs)
        if provision_options is not None:
            if not callable(provision_options):
                raise TypeError('provision_options of %r is not callable' % name)
            self.provision_options[name] = provision_options

    def agent_record(self, module, name, adapt):
        if not callable(adapt):
            raise TypeError('the adapter of %s.%s is not callable' % (module, name))
        if (module, name) in self.agent_records:
            raise ValueError('agent record %s.%s is registered twice' % (module, name))
        self.agent_records[module, name] = adapt

    def source_package(self, name):
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError('a source package is the name of a top-level Python package')
        if name not in self.source_packages:
            self.source_packages.append(name)

    def former_name(self, sha256, name):
        if not isinstance(sha256, str) or len(sha256) != 64 or set(sha256) - set('0123456789abcdef'):
            raise ValueError('a former name is given by the 64 hex digits of its sha256')
        if sha256 in self.former_names and self.former_names[sha256] != name:
            raise ValueError('former name %s... is declared for two methods' % sha256[:12])
        self.former_names[sha256] = name

    def capability(self, agent, key, value):
        if key not in CAPABILITIES:
            raise ValueError('unknown capability %r (known: %s)' % (key, ', '.join(sorted(CAPABILITIES))))
        if (agent, key) in self.capabilities:
            raise ValueError('capability %s of %r is registered twice' % (key, agent))
        self.capabilities[agent, key] = value


_registration = None


def _discover():
    """Import every ``activebenchcontrib.<name>`` and let it register. No such package: nothing to do."""
    result = Registration()
    try:
        namespace = importlib.import_module(NAMESPACE)
    except ModuleNotFoundError as error:
        if error.name != NAMESPACE:
            raise
        return result
    for info in sorted(pkgutil.iter_modules(namespace.__path__), key=lambda item: item.name):
        if info.name.startswith('_'):
            continue
        module = importlib.import_module(NAMESPACE + '.' + info.name)
        register = getattr(module, 'register', None)
        if not callable(register):
            raise TypeError('%s.%s has no register(platform)' % (NAMESPACE, info.name))
        register(result)
        result.modules.append(module.__name__)
    return result


def registration():
    """The declarations of the installed method packages, discovered once per process."""
    global _registration
    if _registration is None:
        _registration = _discover()
    return _registration


def agent_bridge(record_type):
    """The adapter a method package declared for agents whose ``info()`` returns ``record_type``, or None."""
    return registration().agent_records.get((record_type.__module__, record_type.__name__))


def source_packages():
    """Names of the Python packages that method packages declared as their sources, sorted."""
    return tuple(sorted(registration().source_packages))


def current_name(name):
    """The registered name for ``name``: itself, or the method that declared ``name`` (by its sha256) as a name
    it was registered under before."""
    if not isinstance(name, str):
        return name
    return registration().former_names.get(hashlib.sha256(name.encode('utf-8')).hexdigest(), name)


def capability(agent, key):
    """What the method package of ``agent`` declared under ``key``, or None."""
    if key not in CAPABILITIES:
        raise ValueError('unknown capability %r' % key)
    return registration().capabilities.get((agent, key))
