"""Portable YAML inputs and content identities for new benchmark campaigns."""

import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import re
from pathlib import Path



def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


_pass_digests = ContextVar("activebench_pass_digests", default=None)


@contextmanager
def verification_pass():
    """Share reads within one validation pass. Never reuse a previous run's verdict."""
    if _pass_digests.get() is not None:
        yield
        return
    token = _pass_digests.set({})
    try:
        yield
    finally:
        _pass_digests.reset(token)


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def file_digest(path):
    path = Path(path)
    cache = _pass_digests.get()
    if cache is not None:
        key = _identity(path.stat())
        if key in cache:
            return cache[key]
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
        if cache is not None and (key != _identity(os.fstat(stream.fileno())) or key != _identity(path.stat())):
            raise OSError(f"File changed during verification: {path}")
    value = result.hexdigest()
    if cache is not None:
        cache[key] = value
    return value


_VARIABLE = re.compile(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")
_REPO_ROOT = Path(__file__).resolve().parents[2]


def root_defaults():
    """Defaults for the portable path roots of tracked configs (docs/DEPLOYMENT.md), used only when the variable is
    unset: the checkout, its data directory and the sibling simulator checkouts (as runtime.relocated_asset_path).
    env.sh exports the machine's values; an exported value always wins."""
    root = os.environ.get("ACTIVEBENCH_ROOT", str(_REPO_ROOT))
    return {"ACTIVEBENCH_ROOT": root,
            "ACTIVEBENCH_DATA": str(Path(root) / "data"),
            "HABITAT_SIM_ROOT": str(Path.home() / "Projects" / "habitat-sim"),
            "HABITAT_GS_ROOT": str(Path.home() / "Projects" / "habitat-gs")}


def expand_text(value):
    """~ and $VAR / ${VAR} expansion of one string; the four path roots fall back to root_defaults(); any other
    unresolved variable raises."""
    defaults = None

    def substitute(match):
        nonlocal defaults
        name = match.group(1) or match.group(2)
        if name in os.environ:
            return os.environ[name]
        defaults = root_defaults() if defaults is None else defaults
        return defaults.get(name, match.group(0))

    expanded = _VARIABLE.sub(substitute, os.path.expanduser(value))
    if _VARIABLE.search(expanded):
        raise ValueError("unresolved environment variable in %r" % value)
    return expanded


def expand_values(value):
    """Expand paths in a loaded config: string values and string mapping keys (receipts key asset hashes by
    path, e.g. human grounding asset_hashes)."""
    if isinstance(value, dict):
        return {(expand_text(k) if isinstance(k, str) else k): expand_values(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_values(v) for v in value]
    if isinstance(value, str):
        return expand_text(value)
    return value


def load_yaml(path):
    import yaml
    value = expand_values(yaml.safe_load(Path(path).read_text()))
    if not isinstance(value, dict):
        raise ValueError("YAML must contain a mapping: %s" % path)
    return value


def safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("names must contain letters, digits, dots, hyphens or underscores: %r" % value)
    if "__" in value:
        raise ValueError("double underscores are reserved as cell separators: %s" % value)
    return value


def cell_identity(payload):
    from activebench.episode import EpisodeSpec
    EpisodeSpec.from_dict(payload)
    campaign = payload.get("campaign", {})
    scene = safe_name(campaign.get("scene"))
    condition = safe_name(campaign.get("difficulty"))
    if not campaign.get("protocol"):
        raise ValueError("campaign.protocol is required (name your comparison protocol)")
    seed = int(payload.get("seed", 0))
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    return scene, condition, seed


def reference_scene(payload):
    """Surface/camera references depend on the clean scene, never on a policy."""
    return {"habitat": payload["habitat"], "start_pose": payload.get("start_pose")}


def input_file_hashes(payload, cache=None):
    """Hash directly referenced assets and adjacent stage navmeshes.

    Dataset-config handles can reference additional files internally; their
    dataset distribution/version must also be preserved by the experimenter.
    """
    cache = {} if cache is None else cache
    paths = []
    habitat = payload["habitat"]
    for key in ("scene_path", "scene_dataset_config_file", "physics_config_file"):
        value = habitat.get(key)
        if value and value != "default":
            path = Path(value).expanduser()
            if not path.is_file():
                if key == "scene_path" and not path.suffix and habitat.get("scene_dataset_config_file", "default") != "default":
                    continue  # Habitat scene-dataset handle, e.g. apt_0.
                raise FileNotFoundError("missing simulator asset: %s" % path)
            paths.append(path)
            if key == "scene_path":
                candidates = [path.with_suffix(".navmesh")]
                if path.name.endswith(".gs.ply"):
                    candidates.append(path.with_name(path.name.removesuffix(".gs.ply") + ".navmesh"))
                paths.extend(p for p in candidates if p.is_file())
    for obj in payload.get("distractors", []):
        value = obj.get("object_template", "")
        if Path(value).suffix == ".json":
            paths.append(Path(value).expanduser())
    from activebench.humans import HumanSpec
    for value in payload.get("humans", []):
        human = HumanSpec.from_dict(value)
        paths.extend(human.asset_files())
        paths.append(Path(human.trajectory["path"]))
    result = {}
    for path in paths:
        key = str(path.resolve())
        if key not in cache:
            cache[key] = file_digest(path)
        result[key] = cache[key]
    return result


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
