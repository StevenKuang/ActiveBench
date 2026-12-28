"""Machine-local locations, configurable without editing benchmark code."""
import os
from pathlib import Path


def external_repo(name: str) -> str:
    # Our maintained backends are source-controlled forks in this monorepo.
    # Explicit overrides still support declared historical reproductions.
    local = {'raum-native': Path('native'), 'R3CON': Path('third_party') / 'r3con'}
    default = (Path(__file__).resolve().parents[2] / local[name]
               if name in local else Path.home() / 'Projects' / name)
    override = os.environ.get(name.upper() + '_REPO')
    if override is None:
        override = os.environ.get(name.upper().replace('-', '_') + '_REPO')
    return str(Path(override if override is not None else default).expanduser())


def conda_envs_dir() -> Path:
    return Path(os.environ.get("ACTIVEBENCH_ENVS_DIR", str(Path.home() / "miniconda3/envs"))).expanduser()


def conda_python(name: str) -> str:
    return str(conda_envs_dir() / name / "bin/python")


def relocated_asset_path(value: str) -> Path:
    """Resolve archived simulator paths through explicit local root settings."""
    path = Path(value).expanduser()
    for dirname, variable in (("habitat-sim", "HABITAT_SIM_ROOT"), ("habitat-gs", "HABITAT_GS_ROOT")):
        marker = "/Projects/" + dirname + "/"
        if marker in str(path):
            root = Path(os.environ.get(variable, str(Path.home() / "Projects" / dirname))).expanduser()
            return root / str(path).split(marker, 1)[1]
    return path
