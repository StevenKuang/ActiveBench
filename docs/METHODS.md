# Method inputs and API

[Choose a method](#registered-methods) · [Implement an agent](#add-your-own-method) ·
[Streaming](#process-sensors-while-flying) · [Map output](#map-output-and-evaluation) · [Code map](#code-map)

## Registered methods

Run `activebench methods` to see installation status and resources on this
machine. Use short names with `activebench install` and `activebench run --method`.
Use the registry keys for a [frozen campaign](REPRODUCE.md#freeze-a-plan).
The name links below lead to the source revisions and build notes.

Here **posed RGB-D** means RGB, camera intrinsics, ground-truth (GT) depth
and GT camera pose. The start box is a [fixed workspace around the start](BENCHMARK.md#workspace-box-policy).
The scene box exposes the actual scene bounds.

| CLI name | Method inputs and navigation privileges | Campaign key |
| --- | --- | --- |
| `random-walk` | GT depth and GT pose | `random-public-v1` |
| [`activegs`](../docker/methods/activegs/README.md) | Posed RGB-D and start box | `activegs-native-loop-v1` |
| [`r3con`](../docker/methods/r3con/README.md) | Posed RGB-D and start box | `r3con-pano-native-loop-v1` |
| [`trace`](../docker/methods/trace/README.md) | Posed RGB-D and start box | `trace` |
| [`fisherrf`](../docker/methods/fisherrf/README.md) | Posed RGB-D, start box and local view candidates | `fisherrf-public-api-v1` |
| [`gavis`](../docker/methods/gavis/README.md) | Posed RGB-D, start box and local view candidates | `gavis-public-api-v1` |
| [`activegamer`](../docker/methods/activegamer/README.md) | Posed RGB-D, scene box and GT depth queries for candidate views | `activegamer-adapter-v2` |
| [`magician`](../docker/methods/magician/README.md) | Posed RGB-D, scene box, GT surface samples and static mesh queries | `magician-adapter-v3` |
| [`raum`](https://github.com/StevenKuang/RAUM) | RGB, IMU and calibration. Pose and depth are estimated. | `raum` |

The separate `random` agent is a trial helper. The label `random` in the
saved score CSV refers to the paper's random walk. For scripts,
`activebench methods --names` prints the keys registered in the current
Python environment. The RAUM image loads its registration from the
[companion checkout](https://github.com/StevenKuang/RAUM/blob/main/docs/INSTALL.md).

### Adapter details

- **Random walk** turns and steps forward when the depth ahead is clear.
  This is the benchmark's own baseline.
- **FisherRF** uses its released trainer and Hessian view selector. The
  adapter samples 50 local candidate poses within 2 m of the vehicle from
  tracked free space.
- **GAVIS** uses the same candidate interface with its own training and
  uncertainty. A patch provides a fallback scale when every camera shares
  one position.
- **ActiveGS** runs its released loop. A new plan starts from the measured
  endpoint. The adapter supplies the benchmark's depth without the original
  simulator's extra noise.
- **R3CON** uses the panorama planner and the measured endpoint. Its patch
  raises an error on an unreachable view so the worker can exit cleanly.
- **TRACE** starts each horizon from the executed pose. Planning, mapping
  and motion all use the 300 s budget. Depth follows ActiveBench's sensor model.
- **ActiveGAMER** uses its released open-loop path follower with the MP3D
  configuration for MP3D and Replica office0 elsewhere. The scene box
  replaces configured bounds. Two fixes handle identical orientations and
  limit the memory footprint of nearest-voxel queries. The `candidate_depth`
  service returns the same depth values on the GPU. This saved about 7.7 ms
  per candidate in the adapter check, in ActiveGAMER's favor.
- **MAGICIAN** places one camera lattice node at the start and updates the
  camera from the executed pose. Its `static_mesh_segment` service checks
  the stage mesh or the Gaussian scene's collision proxy. GT surface samples
  are used for coverage reporting. An upstream test-configuration patch
  does not affect the adapter.

The drone's declared clearance is 0.155 m. ActiveGS and R3CON use it as
a lower bound on voxel margins. ActiveGAMER uses it for planner collisions
and TRACE for voxel safety. Released margins are preserved when larger.

## Add your own method

Start with the [runnable walkthrough](../examples/README.md).
The external factory `build(options)` returns an object that implements
[ActiveAgent](../src/activebench/api.py). The worker imports your method
in its own process. Install any planner and reconstruction dependencies
in that worker's environment.

### What the adapter declares

Return a [MethodInfo](../src/activebench/api.py) from `info()`. Declare everything the
whole method uses, including navigation, candidate generation and mapping.

| Field | Provisioned in the default minimal mode |
| --- | --- |
| `needs_rgb`, `needs_intrinsics` | Color and camera calibration. Both default to true. |
| `needs_depth` | GT depth in metres. Defaults to false. |
| `pose_access` | **Defaults to `"gt"`.** Set `"none"` explicitly for a method without GT poses. |
| `needs_imu` | Causal IMU samples and sensor calibration. Defaults to false. |
| `required_priors` | Explicit priors such as `workspace_bounds` |
| `required_services` | Explicit simulator services such as `candidate_depth` or `static_mesh_segment` |

Constructor inputs have a separate declaration. For example, [rgbd_agent](../examples/rgbd_agent/agent.py)
requests the box from its factory and declares how the method uses it.

```python
build.activebench_factory_inputs = {
    "schema": "activebench_factory_inputs_v1",
    "requires": ["scene_bbox"],
}
# In info(), include required_priors=["workspace_bounds"].
```

The paper policy supplies a start-centered workspace to external agents. The factory can
also request `start_pose` with GT pose access, or `width`, `height` and `hfov` together
with intrinsics enabled. A supplied candidate pool or a GT surface prior needs its own
declaration and provisioning. The loader rejects contradictory requests. The short
`--method` command reserves benchmark inputs and output paths. Use `--agent-options`
for your own hyperparameters. The lower-level `run --config ... --agent ...` API retains explicit `all_gt`
for diagnostics. Keep those runs separate from minimal-input comparisons.

### Read an observation and return a command

Blocking agents implement `reset(seed, task=None)` and `act(observation)`. Construction
and reset precede the clock. The default external agent receives an initial view and
decision views at completed command endpoints. The scene keeps advancing during computation.
The evaluator records its own stream independently of how often the agent sees an image.

- `observation.rgb` is an H × W × 3 array. `depth` is an H × W array. Undeclared
  images, paths, poses and calibration are withheld.
- `time` is the measurement time in seconds. IMU rows are
  `[t, gx, gy, gz, ax, ay, az]` in seconds, rad/s and m/s². Successive packets can
  overlap. Deduplicate by timestamp before integrating.
- Habitat uses Y up. For RGB-D backprojection, use the calibrated pinhole intrinsics
  and `pose_to_c2w_cv(observation.pose)`. Camera axes are right, down and forward.

| Return value | Effect |
| --- | --- |
| `AgentAction.move_rel([x, y, z], dyaw, dpitch)` | Camera-relative offset in metres and angular changes in radians |
| `AgentAction.move_to(pose)` | Absolute world target |
| `AgentAction.trajectory(waypoints, frame=..., times=...)` | Optional arrival times in seconds. Camera-relative waypoints share one decision origin. |
| `AgentAction.hover(duration_s)` | Wait while the clock and scene advance |
| `AgentAction.keep()` | Streaming only. Continue the active command without extending its validity. |
| `AgentAction.done()` | End acquisition early |

### Process sensors while flying

[streaming_agent](../examples/streaming_agent/agent.py) uses the existing streaming contract.
It declares `execution="streaming"`, `streaming_api="activebench_streaming_v1"`,
`action_feedback=True`, `compute_control=True` and `plan_without_state=False`.

1. `start_streaming` receives callbacks. `begin_episode` supplies the clock and calibration.
2. `enqueue_sensor` queues a packet. The perception thread decodes its observation and
   publishes an immutable revision with the original sensor sequence, anchor and time.
   Publishing returns input capacity. Merely accepting packets can exhaust the queue.
3. `plan` reads the exact requested revision. `on_action_feedback` tracks executed commands.
   The planner never takes a newer camera pose from a background worker.
4. `set_compute_enabled` requests pause or resume. The perception thread acknowledges
   the change. `end_input` marks the final sensor and `close_streaming` joins the worker
   within the cleanup deadline.

Keep the lifecycle when replacing `perceive` and `plan`. Use `configure_embodiment(limits)`
for optional motion limits and `set_scene_query(callback)` for declared simulator services.

### Map output and evaluation

The [RGB-D example](../examples/rgbd_agent/agent.py) writes colored world points under
`options["output_dir"]`. Replace `integrate` to connect your reconstruction backend.
For a scored native map, declare the matching `native_reconstruction` type and implement
the [export contract](../src/activebench/native_deadline.py) for the chosen policy.
A file produced during cleanup alone cannot establish that the map was ready at the deadline.

For an **offline reconstruction study**, the existing
[`ReconstructionBackend`](../src/activebench/eval/reconstruction.py) accepts
`reconstruct(dataset, *, iterations, seed, options)` and returns a fitted
scene with metadata, rendering and Gaussian export methods. Pass the object
as `backend_impl` to [`run_retrain_eval`](../src/activebench/eval/retrain.py).
Give the output a separate name. This changes the reconstruction recipe.
The paper's common reconstruction always uses the same gsplat configuration.

Use the [worker environment and scoring instructions](../examples/README.md) and the
[example campaign catalog](../examples/methods.yaml). The campaign loader accepts an
external file or importable factory and an independent Python executable. Built-in
methods and their registration remain unchanged.

A method in its own distribution can also provide a named entry via the
[`activebenchcontrib` namespace](../src/activebench/method_packages.py).

## Code map

| Path | What it holds |
| --- | --- |
| [`methods.py`](../src/activebench/methods.py) | CLI names, installation and the first flight |
| [`live_view.py`](../src/activebench/live_view.py) and [`flight_view.py`](../src/activebench/flight_view.py) | Read-only observation and offline playback |
| `src/activebench/cli.py`, `registry.py`, `api.py`, `plugins.py` | entry point, registered methods, the adapter interface, external factories |
| `src/activebench/realtime_runner.py`, `realtime_rpc.py`, `ros_bridge.py` | the live clock: one owner thread runs the scene, drone, sensors and collision checks; methods run in their own processes |
| `src/activebench/sim.py`, `episode.py`, `imu.py`, `collision*.py` | simulation, episode files, synthetic IMU, collision proxy and checks |
| `src/activebench/realtime_campaign.py`, `campaign_output.py` | `campaign-ros`: freeze a plan, fly it, score it, write the report |
| `src/activebench/eval/` | common reconstruction (gsplat), native maps, coverage, metrics |
| `src/activebench/adapters/` | the baseline adapters |
| `src/campaign_editor/` | the campaign editor ([CAMPAIGN_EDITOR.md](CAMPAIGN_EDITOR.md)) |
| `scenes/`, `configs/` | packaged scenes and episodes; campaign documents and the method catalog |
| `docker/` | container images and launch scripts ([docker/README.md](../docker/README.md)) |
