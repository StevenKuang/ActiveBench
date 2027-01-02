"""Host-side shortcuts for the paper methods. Flight execution stays in docker/fly.sh."""
import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
from string import Template
import subprocess
import sys

POSED = "RGB, intrinsics, GT depth + pose, start box"
ALEX = "AlexNet (244 MB)"
# Public spelling, existing agent key, complete input contract, extra resources.
METHODS = {
    "activegs": ("activegs-native-loop-v1", POSED, ALEX),
    "r3con": ("r3con-pano-native-loop-v1", POSED, ALEX),
    "trace": ("trace", POSED, ALEX),
    "fisherrf": ("fisherrf-public-api-v1", POSED, "-"),
    "gavis": ("gavis-public-api-v1", POSED, "-"),
    "activegamer": ("activegamer-adapter-v2", "RGB, intrinsics, GT depth + pose, scene box, GT depth queries", ALEX),
    "magician": ("magician-adapter-v3", "RGB, intrinsics, GT depth + pose, scene box, GT mesh queries", "manual weights + GT surface"),
    "random-walk": ("random-public-v1", "GT depth + pose", "-"),
    "random": ("random", "GT depth + pose", "trial only"),
    "raum": ("raum", "RGB, IMU, calibration", "RAUM checkout, weights, TensorRT"),
}
INLINE = ("random", "random-walk")


def checkout():
    for path in (os.environ.get("ACTIVEBENCH_ROOT"), Path(__file__).resolve().parents[2], Path.cwd()):
        if path and (Path(path) / "docker/activebench.sh").is_file():
            return Path(path).absolute()
    raise SystemExit("Run from an ActiveBench checkout or set ACTIVEBENCH_ROOT to it.")


def directory(key, default):
    return Path(os.environ.get("ACTIVEBENCH_" + key + "_DIR", default)).expanduser().absolute()


def method_name(value):
    for name, (key, _, _) in METHODS.items():
        if value in (name, key):
            return name
    raise argparse.ArgumentTypeError(f"Unknown method {value!r}. Run 'activebench methods'.")


@dataclass(frozen=True)
class ExternalAgent:
    factory: str
    name: str
    folder: bool = False

    def in_container(self, root, env):
        module, func = self.factory.rsplit(":", 1)
        if not module.endswith(".py"):
            return self.factory
        path = Path(module)
        if path.is_relative_to(root.resolve()):
            target = Path("/opt/activebench") / path.relative_to(root.resolve())
        else:
            # Only expose the selected source. Never mount a file's parent by default.
            env["ACTIVEBENCH_AGENT_SOURCE"] = str(path.parent if self.folder else path)
            target = Path("/opt/activebench-agent/agent.py")
        return f"{target}:{func}"


def external_agent(value):
    """Resolve the public plugin spelling without importing the user's module."""
    from activebench.plugins import normalize_factory
    path = Path(value).expanduser()
    folder = ":" not in value and path.is_dir()
    if folder:
        if not (path / "agent.py").is_file():
            raise argparse.ArgumentTypeError(f"Expected {path / 'agent.py'} with a build(options) function")
        # A symlinked entry point must not expose the target's entire parent.
        folder = (path / "agent.py").resolve().parent == path.resolve()
        value = f"{path / 'agent.py'}:build"
    elif value.endswith(".py"):
        value += ":build"
    try:
        factory = normalize_factory(value)
    except (ValueError, OSError) as exc:
        raise argparse.ArgumentTypeError(f"Expected an agent directory, file.py or module:factory ({exc})") from exc
    module = factory.rsplit(":", 1)[0]
    source = Path(module)
    label = module
    if module.endswith(".py"):
        label = source.parent.name if source.name == "agent.py" else source.stem
    label = re.sub(r"[^a-zA-Z0-9_-]+", "-", label).strip("-")[:80] or "agent"
    return ExternalAgent(factory, label, folder)


def run_method(value):
    if ":" in value or value.endswith(".py") or "/" in value:
        return external_agent(value)
    if value not in METHODS and Path(value).is_dir():
        return external_agent(value)
    return method_name(value)


def agent_options(value):
    import yaml
    from activebench.plugins import FACTORY_RESERVED_KEYS
    try:
        options = (yaml.safe_load(Path(value[1:]).expanduser().read_text())
                   if value.startswith("@") else json.loads(value))
        json.dumps(options, allow_nan=False)
    except (ValueError, TypeError, OSError, yaml.YAMLError) as exc:
        raise argparse.ArgumentTypeError(f"Invalid agent options: {exc}") from exc
    if not isinstance(options, dict) or not all(isinstance(key, str) for key in options):
        raise argparse.ArgumentTypeError("--agent-options expects a JSON object or @file.yaml with string keys")
    protected = FACTORY_RESERVED_KEYS | {"seed", "max_captures", "max_sim_time", "input_mode",
                                         "output_dir", "uav_min_translation_m"}
    invalid = sorted(protected.intersection(options))
    if invalid:
        raise argparse.ArgumentTypeError(f"Benchmark-owned options: {', '.join(invalid)}")
    return options


def worker_python(value, *, container=False):
    if container:
        if value and not Path(value).is_absolute():
            raise ValueError("Use an absolute Python path inside the container, for example /work/agent/bin/python")
        return value
    # Resolving the symlink would silently replace a venv by the system interpreter.
    path = Path(value or sys.executable).expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Agent Python is not executable: {path}")
    return str(path)


def weights_ready(root, data, name):
    if name in INLINE:
        return True
    folder = data / "methods" / ("r3con" if name == "trace" else name)
    records = json.loads((root / "docker/methods" / name / "weights.json").read_text())
    for item in records:
        if item.get("kind") == "generated_per_gpu":
            continue
        target = folder / item["target"]
        if item.get("required", True) and (not target.is_file() or target.stat().st_size != item["bytes"]):
            return False
    return True


def run_command(args, env, log=None):
    """Keep long package and driver diagnostics available without a logging process."""
    try:
        if log is None:
            subprocess.run(args, env=env, check=True)
        else:
            log.parent.mkdir(parents=True, exist_ok=True)
            # Ctrl+C belongs to the coordinating CLI. The attached container
            # must finish its current stage and observe the shared pause file.
            managed = bool(env.get("ACTIVEBENCH_BENCH_PAUSE"))
            if not managed and not log.exists():
                print(f"Log: {log}", flush=True)
            with log.open("a") as output:
                options = dict(start_new_session=True, stdin=subprocess.DEVNULL) if managed else {}
                subprocess.run(args, env=env, check=True, stdout=output, stderr=subprocess.STDOUT, **options)
    except FileNotFoundError as e:
        raise SystemExit(f"Could not start {e.filename}. Check the installation prerequisites.") from e
    except subprocess.CalledProcessError as e:
        if log and not (e.returncode == 130 and env.get("ACTIVEBENCH_BENCH_PAUSE")):
            with log.open(errors="replace") as stream:
                sys.stderr.writelines(deque(stream, maxlen=15))
            print(f"See {log} for the full error.", file=sys.stderr)
        raise SystemExit(e.returncode) from e


def paper_options(root, name, scene, level, work):
    """Use the benchmark's option validation and scene-specific family resolver."""
    from activebench.campaign import resolve_methods
    key = METHODS[name][0]
    method = resolve_methods([key], root / "configs/methods.yaml")[key]
    if method["agent"] != key:
        raise ValueError(f"{key} must name its own registered method")
    options = dict(method["options"])
    if name == "activegamer":
        from activebench.adapters.activegamer_adapter_v2 import resolve_cell_options
        import yaml
        episode = root / "scenes" / scene / "episodes" / f"{scene}__{level}__s0.yaml"
        options = resolve_cell_options(key, options, yaml.safe_load(episode.read_text())["habitat"])
    if name == "magician":
        for folder in ("export", "export-ext"):
            path = Path(folder) / "evaluation/prepared/assets/surface" / f"{scene}.npz"
            if (work / path).is_file():
                options["surface_samples_path"] = str(Path("/work") / path)
                break
        else:
            raise ValueError(f"MAGICIAN requires the evaluation surface for {scene}. See docs/REPRODUCE.md.")
    return options


class Installation:
    def __init__(self):
        self.root = checkout()
        self.data = directory("DATA", self.root / "data")
        self.work = directory("WORK", self.root / "work")
        self.out = directory("OUT", self.root / "runs")
        self.wrapper = self.root / "docker/activebench.sh"
        self.engine = os.environ.get("ACTIVEBENCH_ENGINE", "docker")
        if self.engine not in ("docker", "podman"):
            raise SystemExit("ACTIVEBENCH_ENGINE must be docker or podman.")
        self.prefix = os.environ.get("ACTIVEBENCH_IMAGE_PREFIX", "localhost/" if self.engine == "podman" else "")
        self.sim = os.environ.get("ACTIVEBENCH_SIM_PYTHON")
        if (not self.sim and "ACTIVEBENCH_ENGINE" not in os.environ and sys.version_info[:2] == (3, 12)
                and Path("/opt/ros/jazzy/setup.bash").is_file() and find_spec("habitat_sim")):
            self.sim = sys.executable
        if self.sim:
            self.sim = str(Path(self.sim).expanduser().absolute())
        self.base = self.work / "methods" / "activegs"
        self.raum = Path(os.environ.get("RAUM_ROOT", self.root.parent / "RAUM")).expanduser().absolute()
        self.raum_launcher = self.raum / "docker/raum.sh"

    def image(self, name):
        if name == "raum":
            return os.environ.get("RAUM_IMAGE", self.prefix + "raum")
        return self.prefix + "activebench-" + ("core" if name in INLINE else name)

    def needs_scene_install(self, scene):
        """Only decide if a download is needed. fly.sh always verifies the input bytes."""
        import yaml
        assets = yaml.safe_load((self.root / "scenes" / scene / "scene.yaml").read_text())["external_assets"]
        roots = {"ACTIVEBENCH_DATA": self.data / "data", "HABITAT_SIM_ROOT": self.data / "habitat-sim",
                 "HABITAT_GS_ROOT": self.data / "habitat-gs"}
        for item in assets:
            path = Path(Template(item["path"]).substitute(roots))
            if not path.is_file() or path.stat().st_size != item["bytes"]:
                return True
        return False

    def images(self):
        try:
            result = subprocess.run([self.engine, "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"],
                                    text=True, capture_output=True, timeout=5, check=True)
            return set(result.stdout.splitlines())
        except (OSError, subprocess.SubprocessError):
            return None

    def native(self, name):
        return bool(self.sim) and (name in INLINE or name in ("activegs", "core"))

    def status(self, name, images):
        if name == "raum":
            if not self.raum_launcher.is_file():
                return "clone RAUM"
            if not (self.raum / "docker/methods/raum/weights.json").is_file():
                return "check RAUM"
        if self.native(name):
            if not os.access(self.sim, os.X_OK):
                return "no simulator"
            if name == "activegs":
                package = self.base / "envs/activegs/lib/python3.9/site-packages/diff_gaussian_rasterization_2d"
                if not (os.access(self.base / "envs/activegs/bin/python", os.X_OK)
                        and (self.base / "active-gs/config/planner/confidence.yaml").is_file()
                        and (self.base / "wheels/SOURCES.txt").is_file()
                        and any(package.glob("_C*.so"))):
                    return "not installed"
        elif images is None:
            return "engine offline"
        elif name == "raum":
            tag = self.image(name)
            tagged = tag if ":" in tag.split("/")[-1] else tag + ":latest"
            if tagged not in images:
                return "not installed"
            try:
                image_id = subprocess.check_output(
                    [self.engine, "image", "inspect", "--format", "{{.Id}}", tag],
                    text=True, timeout=5, stderr=subprocess.DEVNULL).strip().removeprefix("sha256:")
            except (OSError, subprocess.SubprocessError):
                return "engine offline"
            record = self.work / "raum" / image_id
            if not re.fullmatch("[0-9a-f]{64}", image_id) or not all(
                    (record / f).is_file() for f in ("manifest.json", "native_terminal_worker.py", "cached_worker.py")):
                return "needs setup"
            if not weights_ready(self.raum, self.data, name):
                return "needs weights"
            for path in (self.data / "methods/raum").glob("engines-sm*/receipt.json"):
                try:
                    plans = json.loads(path.read_text())["engines"]
                    if plans and all(Path(key).name == key and (path.parent / key).is_file() for key in plans):
                        return "installed"
                except (KeyError, OSError, TypeError, ValueError):
                    continue
            return "needs engines"
        elif self.image(name) + ":latest" not in images:
            return "not installed"
        if not weights_ready(self.root, self.data, name):
            return "needs weights"
        return "installed"

    def environment(self, name):
        env = dict(os.environ, ACTIVEBENCH_ROOT=str(self.root), ACTIVEBENCH_SRC=str(self.root),
                   ACTIVEBENCH_DATA_DIR=str(self.data), ACTIVEBENCH_WORK_DIR=str(self.work),
                   ACTIVEBENCH_OUT_DIR=str(self.out), ACTIVEBENCH_IMAGE=self.image(name))
        if self.native(name):
            env.update(ACTIVEBENCH_SIM_PYTHON=self.sim, ACTIVEBENCH_DATA=str(self.data / "data"),
                       HABITAT_SIM_ROOT=str(self.data / "habitat-sim"),
                       HABITAT_GS_ROOT=str(self.data / "habitat-gs"), PYTHONPATH=str(self.root / "src"),
                       PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
            if name == "activegs":
                env.update(ACTIVEBENCH_ENVS_DIR=str(self.base / "envs"),
                           ACTIVEGS_REPO=str(self.base / "active-gs"),
                           TORCH_HOME=str(self.data / "methods/activegs/torch"))
        else:
            env.pop("ACTIVEBENCH_SIM_PYTHON", None)
        return env

    def require_raum(self):
        if not self.raum_launcher.is_file():
            raise SystemExit(
                "RAUM ships separately. Clone https://github.com/StevenKuang/RAUM.git beside "
                f"ActiveBench or set RAUM_ROOT. Expected {self.raum_launcher}.")
        if not os.access(self.raum_launcher, os.X_OK):
            raise SystemExit(f"Make the launcher executable: chmod +x {self.raum_launcher}")

    def preview(self, names):
        """Read the actual build graph and catalogs without opening a container or downloading."""
        targets = []
        for name in names:
            if self.native(name):
                print(f"{name} · existing simulator ({self.sim})")
            else:
                targets.append("bench" if name == "raum" else "core" if name in INLINE else name)
        if targets:
            graph = subprocess.check_output([self.wrapper, "plan", *targets], text=True)
            labels = {"core": "mesh simulator", "gs": "Gaussian simulator", "bench": "evaluator"}
            parts = [labels.get(t, t) for t in graph.splitlines()]
            if "raum" in names:
                parts.append("RAUM + GPU-specific engines")
            print("Build order if missing  " + " → ".join(parts))
        seen = set()
        for name in names:
            print(f"{name} · {METHODS[name][1]}")
            if name in INLINE:
                continue
            root = self.raum if name == "raum" else self.root
            catalog = root / "docker/methods" / name / "weights.json"
            if name == "raum" and not catalog.is_file():
                print("  Clone https://github.com/StevenKuang/RAUM.git beside ActiveBench or set RAUM_ROOT.")
                continue
            for item in json.loads(catalog.read_text()):
                if item.get("kind") == "generated_per_gpu" or item["sha256"] in seen:
                    continue
                seen.add(item["sha256"])
                label = "Manual" if name == "magician" else "Model"
                print(f"  {label} · {item['id']} ({item['bytes'] / 1e6:.1f} MB)")
                if name == "magician":
                    print(f"  {item['public_url']} → {self.data / 'methods' / name / item['target']}")
            if name == "magician":
                print("  Also install the evaluation surface for this scene. See docs/REPRODUCE.md.")
        print("Preview only. No installs, downloads or GPU checks.")

    def fly_raum(self, args):
        self.require_raum()
        name = args.out or f"raum-{args.scene}-{args.level}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        out = self.out / name
        if out.exists() or out.is_symlink():
            raise SystemExit(f"{out} exists. Choose a new --out name.")
        command = [self.raum_launcher, "run", args.scene, args.level, "--out", name]
        if args.config:
            path = args.config.expanduser().absolute()
            if not path.is_file():
                raise SystemExit(f"Missing RAUM configuration: {path}")
            command.extend(["--config", path])
        if args.recipe == "paper":
            print("RAUM · paper sensor delivery (local files, ROS control)", flush=True)
        else:
            command.append("--ros-sensor-payloads")
            print("RAUM · benchmark sensor delivery (ROS messages)", flush=True)
        if args.prepare_only:
            command.append("--prepare-only")
        print(f"Output: {out}", flush=True)
        env = self.environment("raum")
        env.pop("HF_TOKEN", None)
        env.pop("ACTIVEBENCH_AGENT_SOURCE", None)
        run_command(command, env)
        if args.prepare_only:
            print(f"Prepared {out / 'recipe.yaml'}. No flight started.")
        elif args.view:
            from activebench.demo import view
            view([str(out)])
        else:
            print("Replay with: activebench view")

    def install(self, name):
        env = self.environment(name)
        if name == "raum":
            self.require_raum()
            env.pop("HF_TOKEN", None)
            run_command([self.raum_launcher, "setup"], env)
            return
        log = self.work / "logs" / f"install-{name}-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
        print(f"Preparing {name} and its dependencies…", flush=True)
        if self.native(name):
            if not os.access(self.sim, os.X_OK):
                raise SystemExit("ACTIVEBENCH_SIM_PYTHON must point to the existing simulator's Python.")
            if name == "activegs" and self.status(name, None) == "not installed":
                self.base.mkdir(parents=True, exist_ok=True)
                run_command(["bash", self.root / "docker/methods/activegs/install.sh",
                             self.base / "envs/activegs", self.base / "active-gs", self.base / "wheels"], env, log)
        else:
            if self.images() is None:
                raise SystemExit(f"Cannot reach {self.engine}. Start the engine and check GPU access (docs/DEPLOYMENT.md).")
            run_command([self.wrapper, "ensure", "core" if name in INLINE else name], env, log)
        if name not in INLINE:
            run_command([sys.executable, self.root / "docker/fetch_weights.py", "--data", self.data, name], env)
        print(f"Installed {name}.")

    def fly(self, args):
        external = isinstance(args.method, ExternalAgent)
        name = args.method.name if external else args.method
        target = "core" if external else name
        native = self.native(target)
        episode = self.root / "scenes" / args.scene / "episodes" / f"{args.scene}__{args.level}__s0.yaml"
        if not episode.is_file():
            raise SystemExit("No packaged episode for this scene and level.")
        if not external and name == "raum":
            return self.fly_raum(args)
        env = self.environment(target)
        env.pop("ACTIVEBENCH_AGENT_SOURCE", None)
        if external:
            if native and not os.access(self.sim, os.X_OK):
                raise SystemExit(f"Simulator Python is not executable: {self.sim}")
            if not native:
                if self.images() is None:
                    raise SystemExit(f"Cannot reach {self.engine}. See docs/DEPLOYMENT.md or try 'activebench check'.")
                run_command([self.wrapper, "ensure", "core"], env)
        else:
            state = self.status(name, None if native else self.images())
            if state != "installed":
                raise SystemExit(f"{name}: {state}. Run 'activebench install {name}' first.")
        try:
            options = (args.agent_options or {}) if external else paper_options(
                self.root, name, args.scene, args.level, self.work)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if native and args.scene.startswith("interior_") and not os.access(
                env.get("ACTIVEBENCH_GS_PYTHON", "/opt/conda/envs/habitat-gs/bin/python"), os.X_OK):
            raise SystemExit("This scene needs the Gaussian simulator. See docs/DEPLOYMENT.md.")
        if not external and name not in INLINE:
            run_command([sys.executable, self.root / "docker/fetch_weights.py", "--data", self.data,
                         "--check", name], env)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        leaf = f"{name}-{args.scene}-{args.level}-{stamp}"
        out = self.out / leaf
        log = self.work / "logs" / f"{leaf}.log"
        print(f"Preparing {args.scene} {args.level.upper()}…", flush=True)
        factory = args.method.factory if external else METHODS[name][0]
        install = self.needs_scene_install(args.scene)
        if native:
            if install:
                fetch = [self.sim, self.root / "scripts/install_scenes.py", "install", "--fetch", "--scenes"]
                run_command(fetch + [args.scene], env, log)
            launch = ["bash", self.root / "docker/entrypoint.sh", "bash", self.root / "docker/fly.sh"]
            output = out
        else:
            if (external or name in INLINE) and args.scene.startswith("interior_"):
                run_command([self.wrapper, "ensure", "gs"], env)
                env["ACTIVEBENCH_IMAGE"] = self.image("gs")
            if install:
                run_command([self.wrapper, "fetch", "--scenes", args.scene], env, log)
            if external:
                factory = args.method.in_container(self.root, env)
            launch = [self.wrapper, "fly"]
            output = "/out/" + leaf
        launch.extend([args.scene, args.level, factory, "--out", output])
        if external and args.agent_python:
            launch.extend(["--agent-python", args.agent_python])
        if args.seconds is not None:
            launch.extend(["--seconds", str(args.seconds)])
        if options:
            launch.extend(["--agent-options", json.dumps(options)])
        env.pop("HF_TOKEN", None)
        print(f"Flying {name} for {args.seconds or 300:g} seconds (headless)…", flush=True)
        run_command(launch, env, log)
        with log.open(errors="replace") as stream:
            for line in stream:
                if line.startswith("episode complete:"):
                    print(line.rstrip())
        print(f"Saved {out}")
        if args.view:
            from activebench.demo import view
            view([str(out)])
        else:
            print("Replay with: activebench view")


def main(argv):
    action = argv[0]
    parser = argparse.ArgumentParser(prog=f"activebench {action}")
    if action == "methods":
        parser.add_argument("--names", action="store_true", help="Print exact agent keys for scripts")
    elif action == "install":
        parser.add_argument("methods", type=method_name, nargs="+", metavar="METHOD")
        parser.add_argument("--dry-run", action="store_true", help="Preview build order and resources offline")
    elif action == "doctor":
        parser.description = "Check the container engine, driver and storage for a new flight."
        parser.add_argument("method", type=method_name, nargs="?")
    elif action == "scenes":
        parser.description = "List scene IDs, supported levels and the simulator from the packaged scene definitions."
    elif action == "check":
        parser.description = "Check one synthetic observation in a separate Python process. No scene needed."
        parser.add_argument("method", type=external_agent, help="Agent directory, file.py or module:factory")
    else:
        parser.add_argument("--method", type=run_method, required=True,
                            help="Installed name, agent directory, file.py or module:factory")
        parser.add_argument("--scene", required=True, choices=sorted(p.name for p in (checkout() / "scenes").iterdir()
                                                                    if (p / "episodes").is_dir()))
        parser.add_argument("--level", required=True, type=str.lower, choices=["d0", "d1", "d2", "d3"])
        parser.add_argument("--seconds", type=float, help="Short installation trial only (up to 300 seconds)")
        companion = parser.add_argument_group("RAUM")
        companion.add_argument("--config", type=Path, help="Local RAUM recipe")
        companion.add_argument("--out", help="New RAUM flight name under the runs directory")
        companion.add_argument("--recipe", choices=("benchmark", "paper"),
                               help="ROS sensor messages (default) or the paper's local file references")
        companion.add_argument("--prepare-only", action="store_true", help="Prepare RAUM inputs and stop before flight")
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--headless", dest="view", action="store_false", help="Run without a viewer (default)")
        mode.add_argument("--view", action="store_true", help="Open the recording after the flight ends")
        parser.set_defaults(view=False)
    if action in ("run", "check"):
        parser.add_argument("--agent-python", help="Python executable for an external worker")
        parser.add_argument("--agent-options", type=agent_options,
                            help="External agent settings as a JSON object or @file.yaml")
    args = parser.parse_args(argv[1:])
    if action == "check":
        from activebench.check_agent import check
        try:
            check(args.method.factory, worker_python(args.agent_python), args.agent_options or {})
        except (ValueError, OSError, RuntimeError) as error:
            parser.error(str(error))
        return
    if action == "methods" and args.names:
        from activebench.registry import available_agents
        print("\n".join(available_agents()))
        return
    local = Installation()
    if action == "methods":
        images = local.images()
        rows = [("Method", "Status", "Inputs", "Resources")]
        rows.extend((name, local.status(name, images), sensors, extra)
                    for name, (_, sensors, extra) in METHODS.items())
        widths = [max(map(len, values)) for values in zip(*rows)]
        for row in rows:
            print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())
        print("\nTry your own method with: activebench check examples/minimal_agent")
    elif action == "scenes":
        import yaml
        for path in sorted((local.root / "scenes").glob("*/scene.yaml")):
            data = yaml.safe_load(path.read_text())
            levels = " ".join(entry["difficulty"].upper() for entry in data["episodes"])
            kind = "Gaussian" if data["simulator"].startswith("habitat-gs") else "Mesh"
            print(f"{data['id']:<23} {kind:<10} {levels}")
    elif action == "doctor":
        if args.method:
            native = local.native(args.method)
            status = local.status(args.method, None if native else local.images())
            print(f"{args.method} · {status} · {METHODS[args.method][1]}", flush=True)
            if native:
                print(f"Simulator: {local.sim}")
            else:
                run_command([local.wrapper, "check"], os.environ)
            if status != "installed":
                raise SystemExit(f"Run 'activebench install {args.method}' or use --dry-run to inspect prerequisites.")
        else:
            run_command([local.wrapper, "check"], os.environ)
    elif action == "install":
        names = list(dict.fromkeys(args.methods))
        if args.dry_run:
            return local.preview(names)
        if "raum" in names:
            local.require_raum()
        for name in names:
            local.install(name)
    else:
        if args.method != "raum" and (args.config or args.recipe or args.prepare_only or args.out):
            parser.error("--recipe, --config, --out and --prepare-only require --method raum")
        if args.out is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.out):
            parser.error("--out must be a simple flight name under the runs directory")
        if args.method == "raum" and args.seconds is not None:
            parser.error("The RAUM recipe uses a 300 s timing contract. Try --prepare-only for a setup check.")
        if args.prepare_only and args.view:
            parser.error("--prepare-only does not produce a recording for --view")
        if isinstance(args.method, ExternalAgent):
            try:
                args.agent_python = worker_python(args.agent_python, container=not local.native("core"))
            except ValueError as error:
                parser.error(str(error))
        elif args.agent_python is not None or args.agent_options is not None:
            parser.error("--agent-python and --agent-options are for external agents only")
        if args.seconds is not None and not 0 < args.seconds <= 300:
            parser.error("--seconds must be positive and at most 300")
        local.fly(args)
