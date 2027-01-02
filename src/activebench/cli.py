"""ActiveBench episode runner and preserved method catalog.

Examples:
  python -m activebench methods
  python -m activebench run --config episode.yaml --agent random --out /new/run
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from activebench.__main__ import main
from activebench import registry, workspace_box
from activebench.entry_tables import table as entry_table
from activebench.episode import EpisodeSpec
from activebench.rpc import AgentProcessProxy
from activebench.runner import run_episode
from activebench.sim import DynamicSceneSim

from activebench.runtime import conda_envs_dir

CONDA_ENVS_DIR = conda_envs_dir()
# The R3CON entries, whose source directory is checked before a flight starts.
R3CON_BASELINES = entry_table('cli.r3con_baselines', ("r3con-pano-native-loop-v1",))
# The source repository that a flight's provenance record names, by registered name.
SOURCE_REPOSITORIES = entry_table('cli.source_repositories', {
    'activegamer-adapter-v2': 'ActiveGAMER', 'magician-adapter-v3': 'MAGICIAN',
    'trace': 'trace-active-reconstruction',
    'activegs-native-loop-v1': 'ActiveGS', 'r3con-pano-native-loop-v1': 'R3CON',
    'gavis-public-api-v1': 'gavis', 'fisherrf-public-api-v1': 'FisherRF'})
ACTIVEGS_ENTRIES = entry_table('cli.activegs_entries', ('activegs-native-loop-v1',))

OVERVIEW = """\
usage: activebench COMMAND [options]        (the same: python -m activebench COMMAND [options])

ActiveBench: active 3D reconstruction under time constraints, in scenes with moving people and objects.

commands:
  demo             replay Apartment D3 in a browser, offline
  methods          list methods, inputs, resources and installation status
  install          install named methods or preview dependencies with --dry-run
  scenes           list packaged scenes and levels
  doctor           check the flight environment and optionally one method
  results          summarize recorded paper scores without running a flight
  check            test an external agent locally: activebench check examples/minimal_agent
  bench            benchmark your agent: --method ../my_agent [--dry-run] (6 scenes × 4 levels × 3 passes)
                   Ctrl+C pauses between jobs. Continue with activebench bench --resume NAME
  run --method     fly a packaged scene headlessly: --method activegs --scene apartment_1 --level d1
  run              fly one episode: --config EPISODE.yaml --agent NAME --out NEW_DIRECTORY
  campaign-ros     a real-time campaign: freeze a plan, fly it, reconstruct and score, report
  coverage         observation coverage of recorded episodes
  evaluate         common reconstruction and scores of recorded episodes
  eval-shared      scores of saved reconstructions on shared evaluation views
  browse           web viewer of a campaign root
  view             replay a flight or monitor a flight or benchmark with --live (--rviz for the ROS viewer)
  editor           the campaign editor, a browser application
  editor-campaign  verify, prepare and run a campaign exported by the editor
  campaign         historical synchronous campaign

Every command has its own --help. Without a command the arguments are those of `run`.
--version prints the installed version. A first flight, step by step: docs/DEPLOYMENT.md
"""


def installed_version() -> str:
    try:
        from importlib.metadata import version
        return version("activebench")
    except Exception:  # not installed as a distribution: a source tree on PYTHONPATH
        return "unknown (running from a source tree that is not installed)"


def run_main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="activebench run", description=__doc__)
    parser.add_argument("--config", required=True, help="episode spec YAML")
    parser.add_argument("--agent", default="random",
                        help="registered name or module:factory or /path/agent.py:factory")
    parser.add_argument("--out", required=True, help="episode output directory")
    parser.add_argument('--realtime-transport', choices=('pipe', 'ros2_v1'), default='pipe',
                        help='actual-wall process transport; ros2_v1 requires Jazzy Python 3.12')
    parser.add_argument('--ros-python', help='Python 3.12 ROS sidecar; preserves the original method interpreter')
    parser.add_argument('--ros-sensor-payloads', action='store_true',
                        help='send actual standard ROS sensor messages and materialize old method inputs at the receiver')
    parser.add_argument('--native-deadline-policy',
                        choices=('none', 'completed_operation_v1', 'final_gaussian_v1'), default='none',
                        help='native export: disabled, charged per-operation snapshots, or one terminal Gaussian model')
    parser.add_argument("--input-mode", choices=("minimal", "all_gt"),
                        help="override episode input provisioning (default: minimal)")
    parser.add_argument(
        "--agent-python", help="explicit Python executable for an isolated external agent",
    )
    parser.add_argument(
        "--agent-env",
        default=None,
        help="conda env for the agent subprocess (default: the agent's "
        "registered env; 'inline' forces in-process execution)",
    )
    parser.add_argument(
        "--agent-options",
        default=None,
        help="JSON dict merged into the agent factory options "
        '(e.g. \'{"train_iterations": 400}\')',
    )
    args = parser.parse_args(argv)

    if args.agent_python and args.agent_env:
        parser.error("choose exactly one of --agent-python and --agent-env")
    agent_name = args.agent  # as given: the name the workspace box exception list is compared with
    if ":" in args.agent:
        from activebench.plugins import normalize_factory
        args.agent = normalize_factory(args.agent)
    if (Path(args.out) / "manifest.json").exists():
        parser.error("completed output already exists; choose a new --out (campaign CLI supports resume)")
    if args.agent in R3CON_BASELINES:
        # The default source of this baseline is a directory of the combined development checkout. Elsewhere
        # the method images name the source in R3CON_REPO; say so before a simulator is started.
        from activebench.runtime import external_repo
        declared = json.loads(args.agent_options).get("repo_root") if args.agent_options else None
        source = Path(declared or external_repo("R3CON")).expanduser()
        if not source.is_dir():
            parser.error(
                "the source of the R3CON baseline is expected at %s, which does not exist. Set R3CON_REPO to a "
                "checkout of the released R3CON at the commit that docker/methods/r3con/Dockerfile pins (the "
                "r3con and campaign images set it), or give repo_root in --agent-options." % source)

    spec = EpisodeSpec.from_yaml(Path(args.config))
    if args.input_mode is not None:
        spec.input_mode = args.input_mode
    required_clock = registry.required_clock_mode(args.agent)
    if required_clock is not None and spec.clock_mode != required_clock:
        parser.error("%s requires clock_mode=%s" % (args.agent, required_clock))
    out_dir = Path(args.out)
    realtime = spec.clock_mode == "realtime_wall_v1"
    if not realtime and args.realtime_transport != 'pipe':
        parser.error('ROS transport requires realtime_wall_v1')
    if args.ros_python and (not realtime or args.realtime_transport != 'ros2_v1'):
        parser.error('--ros-python requires realtime_wall_v1 with ros2_v1 transport')
    if args.ros_sensor_payloads and (not realtime or args.realtime_transport != 'ros2_v1'):
        parser.error('--ros-sensor-payloads requires realtime_wall_v1 with ros2_v1 transport')
    if args.native_deadline_policy != 'none' and not realtime:
        parser.error('native export policies require realtime_wall_v1')
    if realtime and out_dir.exists():
        parser.error("realtime output must be a new directory; preserve partial runs with a new --out")
    if realtime and args.agent_env == "inline":
        parser.error("realtime_wall_v1 requires an isolated method process; --agent-env inline is unsupported")

    env_name = args.agent_env or registry.default_env(args.agent)
    inline = not realtime and not args.agent_python and env_name in (None, "inline")
    if inline and registry.default_env(args.agent) is not None:
        # In-process CUDA agents need the CUDA context created before
        # Habitat's GL context, or custom CUDA kernels can crash.
        import torch

        if torch.cuda.is_available():
            torch.zeros(1, device="cuda")

    launcher_started = time.monotonic()
    sim = DynamicSceneSim(spec.scene)
    simulator_ready = time.monotonic()
    proxy = None
    try:
        # ACTIVEBENCH_WORKSPACE_BOX_POLICY (activebench.workspace_box) selects the box a method declaring
        # workspace_bounds receives; scene_v1 (default) is the scene's own box and label, unchanged.
        scene_workspace, scene_workspace_receipt = sim.workspace_aabb()
        workspace, workspace_receipt = workspace_box.resolve(
            scene_workspace, scene_workspace_receipt,
            lambda: spec.resolved_start_pose(sim.start_pose()).position, agent_name)
        options = {
            "seed": spec.seed,
            "start_pose": spec.start_pose,
            "max_captures": spec.max_captures,
            "scene_bbox": workspace.tolist(),
            "width": spec.scene.habitat.width,
            "height": spec.scene.habitat.height,
            "hfov": spec.scene.habitat.hfov,
            "max_sim_time": spec.max_sim_time,
            "uav_min_translation_m": spec.uav_min_translation_m,
        }
        factory_option_sources = {key: "episode_config" for key in options}
        factory_option_sources["scene_bbox"] = workspace_receipt["source"]
        for key in ("width", "height", "hfov"):
            factory_option_sources[key] = "simulator_camera_calibration"
        factory_option_sources["start_pose"] = "configured_initial_camera_pose"
        if args.agent_options:
            overrides = json.loads(args.agent_options)
            options.update(overrides)
            factory_option_sources.update({key: "explicit_agent_option" for key in overrides})
        # The episode owns provisioning; a factory option cannot silently
        # disagree with the data actually delivered by the runner.
        options["input_mode"] = spec.input_mode
        options["output_dir"] = str(out_dir.resolve() / "method")
        factory_option_sources["input_mode"] = "episode_input_contract"
        factory_option_sources["output_dir"] = "host_owned_method_directory"
        if spec.collision == "navmesh" and registry.needs_global_candidate_pool(args.agent, options):
            # Benchmark-owned candidate pools must be physically valid: the
            # launcher (which owns the navmesh) samples seeded floor points
            # and ships them in options; RPC workers have no habitat, so
            # they only add yaw/pitch on top.
            pool_size = int(options.get("pool_size", 3 * spec.max_captures))
            start = spec.resolved_start_pose(sim.start_pose())
            floor = sim.sample_navigable_points(
                pool_size, seed=spec.seed, anchor_xyz=start.position)
            if floor is not None:
                anchor = sim.snap_navigable(start.position)
                height = float(start.position[1] - anchor[1]) if anchor is not None else 1.5
                options["candidate_positions"] = [
                    [float(p[0]), float(p[1] + height), float(p[2])] for p in floor
                ]
                factory_option_sources["candidate_positions"] = "benchmark_navmesh_candidate_pool_gt"
        options = registry.provision_factory_options(args.agent, options)
        if realtime and args.ros_python:
            from activebench.configuration import write_json
            from activebench.environment_snapshot import capture_environment, capture_repository
            from activebench.runtime import external_repo
            method_entry = (str(Path(args.agent_python).expanduser().absolute()) if args.agent_python
                else str(CONDA_ENVS_DIR / env_name / 'bin/python') if env_name not in (None, 'inline')
                else sys.executable)
            entries = list(dict.fromkeys((sys.executable, args.ros_python, method_entry)))
            provenance = dict(schema='activebench_runtime_provenance_v1',
                acquisition_budget_excluded=True,
                environments=[capture_environment(entry) for entry in entries],
                external_sources={})
            repositories = SOURCE_REPOSITORIES
            if args.agent in repositories:
                backend_root = options.get('repo_root') or external_repo(repositories[args.agent])
                if args.agent in ACTIVEGS_ENTRIES:
                    backend_root = options.get('repo_root') or os.environ.get('ACTIVEGS_REPO',
                        str(Path.home() / 'Projects/active-gs'))
                if repositories[args.agent] == 'trace-active-reconstruction':
                    # the TRACE adapter's own resolution (adapters/trace.py): the image declares TRACE_REPO
                    backend_root = options.get('repo_root') or os.environ.get('TRACE_REPO',
                        str(Path.home() / 'Projects/trace-active-reconstruction'))
                provenance['external_sources'][args.agent] = capture_repository(backend_root)
            write_json(out_dir / 'runtime-provenance.json', provenance)
        options_ready = time.monotonic()
        if inline:
            agent = registry.build_agent(args.agent, options)
        else:
            # Resolving a venv's interpreter symlink selects system Python and
            # loses pyvenv.cfg/site packages. Preserve its absolute entry path.
            python_exe = (Path(args.agent_python).expanduser().absolute() if args.agent_python
                          else CONDA_ENVS_DIR / env_name / "bin" / "python" if env_name
                          else Path(sys.executable))
            if not python_exe.exists():
                raise SystemExit("conda env %r not found at %s" % (env_name, python_exe))
            if realtime:
                from activebench.realtime_protocol import RealtimeConfig
                from activebench.realtime_rpc import RealtimeProcessProxy
                realtime_config = RealtimeConfig.from_dict(spec.realtime or {})
                proxy = RealtimeProcessProxy(
                    agent_name=args.agent, options=options, python_exe=str(python_exe),
                    output_dir=out_dir / "runtime_worker",
                    state_root=out_dir / "method",
                    factory_option_sources={key: factory_option_sources[key] for key in options},
                    max_pending_messages=realtime_config.max_pending_messages,
                    max_pending_bytes=realtime_config.max_pending_bytes,
                    transport=args.realtime_transport,
                    setup_timeout_s=realtime_config.setup_timeout_s,
                    legacy_drain_timeout_s=realtime_config.legacy_drain_timeout_s,
                    legacy_cleanup_grace_s=realtime_config.cleanup_grace_s,
                    streaming_cleanup_grace_s=realtime_config.cleanup_grace_s,
                    ros_python=args.ros_python,
                    native_deadline_policy=args.native_deadline_policy,
                    ros_sensor_payloads=args.ros_sensor_payloads,
                )
            else:
                proxy = AgentProcessProxy(
                    agent_name=args.agent,
                    options=options,
                    python_exe=str(python_exe),
                    stderr_log=out_dir / "agent_worker.log",
                )
            agent = proxy
        if realtime:
            out_dir.mkdir(parents=True, exist_ok=True)
            with (out_dir / "launcher-setup.json").open("x") as receipt:
                json.dump({
                    "schema": "activebench_launcher_setup_v1",
                    "simulator_setup_wall_s": simulator_ready - launcher_started,
                    "factory_options_wall_s": options_ready - simulator_ready,
                    "transport_construction_wall_s": time.monotonic() - options_ready,
                    'transport': args.realtime_transport,
                    "before_runtime_entry_wall_s": time.monotonic() - launcher_started,
                    "scope": "CLI setup before runtime entry; excluded from acquisition budget",
                    "runtime_setup_is_additional": True,
                }, receipt, indent=2, allow_nan=False)
                receipt.write("\n")
        manifest = run_episode(spec, agent, out_dir, sim=sim, workspace_box=workspace_receipt)
    finally:
        try:
            if proxy is not None:
                proxy.close()
        finally:
            sim.close()

    reconstruction = manifest.get("reconstruction") or {}
    frames = reconstruction.get("frames", manifest["captures"])
    print(
        "episode complete: %d reconstruction frames, %d agent observations, "
        "%.1fs sim time, %.1fm path, mean distractor fraction %.4f"
        % (
            reconstruction.get("num_frames", manifest["num_captures"]),
            manifest["num_captures"],
            manifest["clock"]["final_sim_time"],
            manifest["clock"]["path_length_m"],
            sum(frame["distractor_pixel_fraction"] for frame in frames)
            / max(1, len(frames)),
        )
    )
    print("output: %s" % args.out)


def platform_main(argv):
    commands = {
        'editor': ('activebench.editor.launch', 'server_main'),
        'editor-campaign': ('activebench.editor.launch', 'campaign_main'),
        'campaign': ('activebench.campaign', 'main'),
        'campaign-ros': ('activebench.realtime_campaign', 'main'),
        'evaluate': ('activebench.eval.retrain_cli', 'main'),
        'coverage': ('activebench.eval.coverage_cli', 'main'),
        'eval-shared': ('activebench.eval.shared_cli', 'main'),
        'browse': ('activebench.browse', 'main'),
    }
    if not argv:
        sys.stderr.write(OVERVIEW)
        raise SystemExit(2)
    if argv[0] in ('-h', '--help', 'help'):
        print(OVERVIEW, end='')
        return
    if argv[0] in ('-V', '--version'):
        print('activebench %s' % installed_version())
        return
    if argv and argv[0] in commands:
        import importlib
        command = argv.pop(0)
        module, name = commands[command]
        result = getattr(importlib.import_module(module), name)(argv)
        if command in ('campaign-ros', 'browse'):
            raise SystemExit(result)
        return result
    if argv and argv[0] == 'run':
        argv.pop(0)
    return run_main(argv)


if __name__ == '__main__':
    main()
