"""Run one external agent on the paper roster using the existing campaign launcher."""
import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import signal

import yaml

from activebench import methods
from activebench.bench_progress import PAUSE, Terminal
from activebench.bench_report import report
from activebench.campaign_output import campaign_lock, validate_manifest
from activebench.configuration import digest, file_digest, safe_name

SCENES = ("apartment_1", "mp3d_17DRP5sb8fy", "skokloster-castle",
          "interior_0007", "interior_0044", "interior_0637")
LEVELS = ("d0", "d1", "d2", "d3")
PASSES = 3
SECONDS = 300
WORKER = "/opt/venvs/habitat-ros312/bin/python"


def schedule(scenes, levels, passes):
    """The pass number selects the output root, never the episode seed."""
    return [dict(pass_number=p, scene=scene, level=level, seed=0, seconds=SECONDS)
            for p in range(1, passes + 1) for scene in scenes for level in levels]


def groups(plan):
    """Keep the four levels of a scene together, within one reference export."""
    level = plan["levels"][0] if len(plan["levels"]) == 1 else "all"
    for p in range(1, plan["passes"] + 1):
        for scene in plan["scenes"]:
            yield p, scene, level, Path(f"pass-{p}") / f"{scene}__{level}"


def make_plan(args, local):
    alias = safe_name(re.sub(r"_{2,}", "_", args.method.name).lstrip("_-") or "agent")
    if alias == "raum":
        # The paper wrapper reserves the literal name for the companion checkout.
        alias = "external-raum"
    mount = {}
    factory = args.method.in_container(local.root, mount)
    python = methods.worker_python(args.agent_python, container=True) or WORKER
    entry = dict(agent=factory, python=python, options=args.agent_options or {})
    scenes = [args.scene] if args.scene else list(SCENES)
    levels = [args.level] if args.level else list(LEVELS)
    for scene in scenes:
        for level in levels:
            episode = local.root / "scenes" / scene / "episodes" / f"{scene}__{level}__s0.yaml"
            if not episode.is_file():
                raise ValueError(f"Missing packaged episode {episode}")
    source = args.method.factory.rsplit(":", 1)[0]
    # The plan is also the method catalog consumed by paper.sh. It contains
    # no credentials, machine environment, GT data or source snapshots.
    return dict(schema_version=1, methods={alias: entry}, scenes=scenes, levels=levels,
                passes=args.passes, slots=schedule(scenes, levels, args.passes),
                source=args.method.factory, directory=args.method.folder,
                source_sha256=file_digest(source) if source.endswith(".py") else None), mount


def _quantity(n, word):
    return f"{n} {word}" + ("" if n == 1 else "es" if word == "pass" else "s")


def describe(plan):
    count = len(plan["slots"])
    full = (plan["scenes"] == list(SCENES) and plan["levels"] == list(LEVELS)
            and plan["passes"] == PASSES)
    print(f"{next(iter(plan['methods']))} · {'Full benchmark' if full else 'Custom selection'}")
    shape = " × ".join((_quantity(len(plan["scenes"]), "scene"), _quantity(len(plan["levels"]), "level"),
                        _quantity(plan["passes"], "pass")))
    print(f"{shape} = {_quantity(count, 'flight')} · seed 0 · {SECONDS} s per flight")
    minutes = count * SECONDS // 60
    budget = f"{minutes // 60} h" if minutes % 60 == 0 else f"{minutes} min"
    print(f"Acquisition budget: {budget}, plus setup and scoring.")
    print("Scenes: " + ", ".join(plan["scenes"]))
    print("Levels: " + ", ".join(plan["levels"]), flush=True)


def installed_scenes(work):
    receipt = work / "activebench-eval-install.json"
    if not receipt.is_file():
        return set()
    catalogs = json.loads(receipt.read_text()).get("installed_scenes", {})
    return {scene for scenes in catalogs.values() for scene in scenes}


def prepare_inputs(local, scenes, env):
    """Reuse the standard installer. Pass a gated token only to paper install."""
    existing = installed_scenes(local.work)
    missing = set(scenes) - existing
    if missing and not os.environ.get("HF_TOKEN"):
        raise ValueError("Missing evaluation data for " + ", ".join(sorted(missing)) +
                         ". Set HF_TOKEN after requesting access (docs/REPRODUCE.md#evaluation-data).")
    if local.images() is None:
        raise ValueError(f"Cannot reach {local.engine}. See docs/DEPLOYMENT.md#what-you-need.")
    if not os.environ.get("ACTIVEBENCH_IMAGE"):
        methods.run_command([local.wrapper, "ensure", "bench"], env)
    methods.run_command([local.wrapper, "fetch", "--scenes", *scenes, "--weights", "evaluator"], env)
    if missing:
        # Installation rewrites the restricted scene catalog. Keep earlier scenes.
        methods.run_command([local.wrapper, "paper", "install", *sorted(existing | missing)],
                            dict(env, HF_TOKEN=os.environ["HF_TOKEN"]))


def check_group(folder, plan, scene):
    """Verify the public campaign's identity, method and exact Cartesian product."""
    frozen = json.loads((folder / "campaign.json").read_text())
    validate_manifest(folder, frozen)
    name, spec = next(iter(plan["methods"].items()))
    expected = {f"{scene}__{level}__s0__{name}" for level in plan["levels"]}
    if ({cell["key"] for cell in frozen["cells"]} != expected
            or frozen["denominator"] != len(expected)):
        raise ValueError(f"Unexpected roster in {folder}")
    for cell in frozen["cells"]:
        data = cell["identity_data"]
        method = data["method"]
        config = cell["config"]
        if (digest({key: method.get(key) for key in spec}) != digest(spec)
                or method.get("source_sha256") != plan["source_sha256"]
                or data.get("input_policy") != "per_method_minimal_required_gt_v1"
                or data.get("workspace_box_policy") != "start_box_40x40x10_v1"
                or data.get("transport") != "ros2_v1" or data.get("ros_sensor_payloads") is not True
                or config.get("seed") != 0 or config["episode"].get("clock_mode") != "realtime_wall_v1"
                or config["episode"]["max_sim_time"] != SECONDS):
            raise ValueError(f"Frozen method or protocol mismatch in {folder}")
    return frozen["identity"]


@contextmanager
def pause_control(root, target, env):
    """Keep terminal SIGINT out of the running simulator. Pause between jobs."""
    request = root / PAUSE
    request.unlink(missing_ok=True)
    env["ACTIVEBENCH_BENCH_PAUSE"] = str(target / PAUSE)
    requested = False

    def interrupt(*_):
        nonlocal requested
        if not requested:
            requested = True
            try:
                request.touch(exist_ok=False)
            except FileExistsError:
                return
            except OSError:
                # If the shared file is unavailable, stop after this group.
                message = b"Pausing after this group. Could not write the pause request."
            else:
                message = b"Pause requested. Finishing the current job."
            # Do not scroll the active tqdm display or call buffered IO from a signal handler.
            if os.isatty(2):
                os.write(2, b"\r\x1b[2K" + message + b"\r")
            else:
                os.write(2, message + b"\n")

    def checkpoint():
        if requested or request.is_file():
            raise SystemExit(130)

    previous = signal.signal(signal.SIGINT, interrupt)
    try:
        yield checkpoint
    except SystemExit as exc:
        if exc.code == 130 and (requested or request.is_file()):
            print(f"\nPaused. To continue, run\n  activebench bench --resume {root.name}", flush=True)
        raise
    finally:
        signal.signal(signal.SIGINT, previous)


def freeze_groups(local, root, target, env, plan, checkpoint):
    from tqdm import tqdm
    alias = next(iter(plan["methods"]))
    frozen = {}
    # Check every scene and every pass before spending GPU time.
    checks = tqdm(list(groups(plan)), dynamic_ncols=True, disable=None,
                  bar_format="Plans {n_fmt}/{total_fmt} |{bar}| {elapsed}{postfix}")
    for p, scene, level, path in checks:
        checkpoint()
        checks.set_postfix_str(f"P{p} · {scene}", refresh=False)
        env["ACTIVEBENCH_PAPER_ROOTS"] = str(target / path.parent)
        folder = root / path
        log = root / "logs" / f"{p}-{scene}.log"
        if folder.is_symlink() or folder.parent.is_symlink():
            raise ValueError(f"Campaign path must not be a symlink: {folder}")
        if folder.exists():
            # Freeze writes campaign.json before check-plan returns. A stopped
            # or previously rejected check must never count as a successful one.
            command = ["python", "scripts/install_evaluation.py", "check-plan",
                       str(target / path / "campaign.json"), "--dest", "/work"]
        else:
            command = ["paper", "freeze", scene, level, alias]
        methods.run_command([local.wrapper, *command], dict(env, ACTIVEBENCH_GPU="0"), log)
        frozen[p, scene] = path, check_group(folder, plan, scene)
        if checks.disable:
            print(f"Ready: pass {p} · {scene} · {level}", flush=True)
    checkpoint()
    return frozen


def execute_groups(local, root, target, env, plan, frozen, checkpoint):
    # Validate existing reports up front, before resuming another group.
    summary = report(root, plan, frozen)
    failed = False
    with Terminal(root, plan) as progress:
        for p, scene, level, path in groups(plan):
            checkpoint()
            env["ACTIVEBENCH_PAPER_ROOTS"] = str(target / path.parent)
            result = root / path / "report/results.json"
            if result.is_file() and result.with_suffix(".csv").is_file():
                continue
            command = [local.wrapper, "paper", "execute", scene, level]
            log = root / "logs" / f"{p}-{scene}.log"
            try:
                progress.follow((p, scene), lambda: methods.run_command(command, env, log))
            except SystemExit as exc:
                if not result.is_file() or exc.code != 1:
                    raise
                failed = True
            finally:
                summary = report(root, plan, frozen)
                progress.refresh()
            if not result.is_file() or not result.with_suffix(".csv").is_file():
                raise ValueError(f"Missing campaign report: {result}")
    print(f"Scored {summary['valid']}/{summary['total']} flights. See {root / 'summary.json'}")
    for key, metric in summary["metrics"].items():
        if metric["mean"] is not None:
            spread = f" ± {metric['sd']:.3f}" if metric["sd"] is not None else ""
            print(f"{key}: {metric['mean']:.3f}{spread}")
    if failed or summary["valid"] != summary["total"] or summary["evaluation_errors"]:
        raise SystemExit(1)


def run(local, args, plan, mount):
    alias = next(iter(plan["methods"]))
    name = args.out or f"{alias}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root = local.work / "benchmarks" / name
    target = Path("/work/benchmarks") / name
    catalog = root / "plan.yaml"
    if args.resume:
        if (root.is_symlink() or catalog.is_symlink() or not catalog.is_file()
                or digest(yaml.safe_load(catalog.read_text())) != digest(plan)):
            raise ValueError("No matching plan. Resume with the original method, options and selection.")
    elif root.exists() or root.is_symlink():
        raise ValueError(f"{root} already exists. Use --resume with the same arguments or choose a new --out.")
    env = dict(os.environ, ACTIVEBENCH_SRC=str(local.root), ACTIVEBENCH_WORK_DIR=str(local.work),
               ACTIVEBENCH_DATA_DIR=str(local.data), ACTIVEBENCH_OUT_DIR=str(local.out),
               ACTIVEBENCH_IMAGE=os.environ.get("ACTIVEBENCH_IMAGE") or local.prefix + "activebench")
    # Use the image's Python and paper_env.sh defaults even after a local
    # simulator session. A custom agent's interpreter is set in the catalog.
    for key in ("HF_TOKEN", "ACTIVEBENCH_AGENT_SOURCE", "ACTIVEBENCH_PAPER_METHOD_CONFIG",
                "ACTIVEBENCH_PAPER_ROOTS", "ACTIVEBENCH_BENCH_PAUSE",
                "ACTIVEBENCH_SIM_PYTHON", "ACTIVEBENCH_ROOT_OVERRIDE",
                "ACTIVEBENCH_WORKSPACE_BOX_POLICY", "ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS",
                "ACTIVEBENCH_OWNER_GC_POLICY"):
        env.pop(key, None)
    if env.get("ACTIVEBENCH_DRY_RUN") == "1":
        raise ValueError("Use activebench bench --dry-run instead of ACTIVEBENCH_DRY_RUN=1.")
    with ExitStack() as stack:
        # A second resume must not touch the live owner's data or pause flag.
        if args.resume:
            stack.enter_context(campaign_lock(root))
        prepare_inputs(local, plan["scenes"], env)
        env.update(mount, ACTIVEBENCH_PAPER_METHOD_CONFIG=str(target / catalog.name))
        worker = plan["methods"][alias]["python"]
        if worker != WORKER:
            # A missing custom interpreter would otherwise fail once per flight.
            check = ("import os, sys; p = sys.argv[1]; "
                     "sys.exit(0 if os.path.isfile(p) and os.access(p, os.X_OK) else "
                     "f'Agent Python is not executable inside the container: {p}')")
            methods.run_command([local.wrapper, "python", "-c", check, worker], dict(env, ACTIVEBENCH_GPU="0"))
        print(f"Benchmark directory: {root}", flush=True)
        if not args.resume:
            root.mkdir(parents=True)
            stack.enter_context(campaign_lock(root))
        checkpoint = stack.enter_context(pause_control(root, target, env))
        if not args.resume:
            # Use the campaign loader's YAML scalar rules, including small
            # floating-point parameters such as a learning rate of 1e-5.
            with catalog.open("x", encoding="utf-8") as f:
                yaml.safe_dump(plan, f, sort_keys=False)
        try:
            view_root = root.relative_to(Path.cwd())
        except ValueError:
            view_root = root
        print(f"Monitor  activebench view {shlex.quote(str(view_root))} --live", flush=True)
        print(f"Resume   activebench bench --resume {name}", flush=True)
        print("Ctrl+C finishes the current job, then pauses.", flush=True)
        frozen = freeze_groups(local, root, target, env, plan, checkpoint)
        if args.prepare_only:
            print(f"Plan checked for {_quantity(len(plan['slots']), 'flight')}. No flight started.")
            return
        execute_groups(local, root, target, env, plan, frozen, checkpoint)


def restore_settings(args, local):
    """Rebuild the request from its saved inputs, then run all normal plan checks."""
    catalog = local.work / "benchmarks" / args.out / "plan.yaml"
    if catalog.parent.is_symlink() or catalog.is_symlink() or not catalog.is_file():
        raise ValueError(f"No saved benchmark at {catalog.parent}")
    try:
        saved = yaml.safe_load(catalog.read_text())
        spec, = saved["methods"].values()
        source = saved["source"]
        if saved["directory"]:
            source = str(Path(source.rsplit(":", 1)[0]).parent)
        args.method = methods.external_agent(source)
        args.agent_python = spec["python"]
        args.agent_options = methods.agent_options(json.dumps(spec["options"]))
        scenes, levels = saved["scenes"], saved["levels"]
        if len(scenes) == 1 and scenes[0] in SCENES:
            args.scene = scenes[0]
        if len(levels) == 1 and levels[0] in LEVELS:
            args.level = levels[0]
        args.passes = saved["passes"]
        if type(args.passes) is not int or not 1 <= args.passes <= len(saved["slots"]):
            raise ValueError("Invalid pass count")
    except (KeyError, AttributeError, IndexError, TypeError, argparse.ArgumentTypeError) as exc:
        raise ValueError(f"Cannot restore {catalog}: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(prog="activebench bench",
        description="Fly and score one external method. Default: 6 scenes × 4 levels × 3 passes at 300 s.")
    parser.add_argument("--method", type=methods.external_agent,
                        help="External agent directory, file.py or module:factory")
    parser.add_argument("--agent-python", help="Absolute path of the worker Python inside the container")
    parser.add_argument("--agent-options", type=methods.agent_options, help="JSON object or @file.yaml")
    parser.add_argument("--scene", choices=SCENES, help="Restrict to one scene")
    parser.add_argument("--level", type=str.lower, choices=LEVELS, help="Restrict to one level")
    parser.add_argument("--passes", type=int, help="Repeated passes at seed 0 (default: 3)")
    parser.add_argument("--out", help="New directory name under work/benchmarks")
    parser.add_argument("--resume", nargs="?", const=True, metavar="NAME",
                        help="Continue a saved benchmark using its method and settings")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview the schedule offline, without writes")
    mode.add_argument("--prepare-only", action="store_true", help="Prepare and check all plans without flying")
    args = parser.parse_args(argv)
    if args.passes is not None and args.passes < 1:
        parser.error("--passes must be positive")
    if isinstance(args.resume, str):
        if args.out:
            parser.error("Pass a single benchmark name with --resume NAME")
        args.out = args.resume
    if not args.method and not args.resume:
        parser.error("Specify --method or --resume NAME")
    if not args.method and any(x is not None for x in
            (args.scene, args.level, args.passes, args.agent_python, args.agent_options)):
        parser.error("--resume NAME uses the saved settings. Use a new --out to change the benchmark.")
    if args.resume and (not args.out or args.dry_run):
        parser.error("Use --resume NAME without --dry-run")
    if args.out is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.out):
        parser.error("--out must be a simple directory name under work/benchmarks")
    try:
        local = methods.Installation()
        if not args.method:
            restore_settings(args, local)
        if args.passes is None:
            args.passes = PASSES
        plan, mount = make_plan(args, local)
        describe(plan)
        if args.dry_run:
            print("Preview only. No builds, downloads, flights or scoring.")
            return
        run(local, args, plan, mount)
    except KeyboardInterrupt:
        parser.exit(130, "\nStopped during setup. Re-run the same command to continue.\n")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
