"""Stand-in declarations of the reference method, for the platform's own tests only.

Several platform stages exist for methods that live outside this repository and are switched on by what such a
method declares (``activebench.method_packages``): a registry entry provisioned without benchmark-owned inputs,
the terminal checkpoint after an acquisition, the source guard that leaves a method's sources out for baseline
cells. The platform's tests exercise them under the reference method's registry name, ``raum``.

Where no method package declares that name (this repository alone), ``tests/activebench/conftest.py`` puts this
module's directory on the path, and the ordinary discovery finds it. Where RAUM is installed, its own
declarations are used and this module is never loaded; ``tests/raum/test_activebench_registration.py`` there
compares the two. Nothing here can fly: the factory and the checkpoint program fail when they are run.

The directory ``activebenchcontrib`` is a namespace package and must not get an ``__init__.py``.
"""

CHECKPOINT_PROGRAM = 'raise SystemExit("stand-in of the reference method: there is no checkpoint to run")\n'


def build(options):
    raise RuntimeError('stand-in of the reference method: install RAUM to fly the agent raum')


def withhold_reserved(options):
    from activebench.plugins import FACTORY_RESERVED_KEYS
    return {key: value for key, value in options.items() if key not in FACTORY_RESERVED_KEYS}


def checkpoint_required(options):
    return options.get('persistence_policy') == 'end_of_run'


def register(platform):
    platform.method('raum', build, default_env='active-recon', required_clock_mode='realtime_wall_v1',
                    realtime_factory_inputs=[], provision_options=withhold_reserved)
    platform.source_package('raum')
    platform.former_name('398c8650e1363e5b267345f6b0f5e4fddbe8bf87759bbf9db1de0f8c22db7ab1', 'raum')
    platform.capability('raum', 'terminal_checkpoint',
                        {'required': checkpoint_required, 'program': CHECKPOINT_PROGRAM})
