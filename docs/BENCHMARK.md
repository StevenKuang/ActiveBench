# What ActiveBench measures

ActiveBench asks one question: how well can a drone map an indoor scene in a fixed amount of real time, while
people and objects move through it? This page explains the clock, the drone, the scenes, what each method is
given, and how every score is computed. [DEPLOYMENT.md](DEPLOYMENT.md) shows how to run it,
[METHODS.md](METHODS.md) lists the methods, and [REPRODUCE.md](REPRODUCE.md) reproduces the paper.

## The live clock

Every flight lasts **300 s of wall time**. The scene, the sensors and the drone run on one monotonic clock that
never stops for the method. A method runs in its own process and works while the clock runs.

- **What is charged.** Everything between the start and the deadline: perception, mapping, planning, the
  exchange of messages with the platform, and the time the drone spends waiting for a command. The time is
  charged once, whether the method computes while flying or while hovering.
- **What is not charged.** The setup before the clock starts (loading the simulator, starting and constructing
  the method; the method's setup may take at most 120 s), the closing after the deadline (at most 60 s, with no
  new frames and no credit), and the common reconstruction and scoring after the flight.
- **Hover is not done.** When a method has no valid command, the drone hovers and the clock keeps running; the
  flight goes on. A method ends its flight early only by sending `done`.
- **Decisions.** A blocking method (all baselines) is asked for its next command on a 2 Hz grid, once its
  previous command has ended. While it computes, the drone hovers and the actors keep moving. A streaming method
  receives sensor data continuously and may send commands while the drone flies.
- **Command age.** A command keeps the frame it was decided on as its anchor. A camera-frame command is resolved
  against the pose at which that frame was taken, not against where the drone is when the command arrives. In
  the packaged episodes a command stays valid until the deadline.

Because time is real, results depend on the hardware. The paper flew every cell on an RTX 5090 with eight CPU
cores, one flight per GPU at a time. Compare methods on one GPU type, with nothing else on the GPU.

## How sensor data travels

All reported flights used the live clock and same-host ROS 2. Two launchers
delivered the declared inputs in different ways.

| Paper rows | What crosses the process boundary |
| --- | --- |
| Eight baselines, 576 slots | The campaign sets `--ros-sensor-payloads`. Standard ROS messages carry sensor values. The receiver can reuse a local file only after checking the received pixels. |
| RAUM, 72 slots | The standalone launcher sends sensor packets over ROS 2 with local file references. It leaves the separate sensor message codec off. |

Each route consumes time within the same 300 s budget. The
[input contract](#declared-inputs) determines what each method can see.
Changing the transport can change latency and motion. The paper does
not isolate that effect or measure a physical radio link.

For a new RAUM run, `activebench run --method raum` defaults to standard ROS
sensor messages. Add `--recipe paper` to repeat the file-reference delivery.
Campaigns use ROS sensor messages. Report the route for each comparison.

Check `ros_sensor_payloads` in a new RAUM `submitted.json` and the final
`closed` entry in `host-ros-wire.jsonl`. There, `sensor_payloads` is `null`
when the separate sensor codec was off. A dictionary contains its counters
when enabled. Use the final record for older runs whose discovery message
could report `typed_dds_messages` even when the codec was off.

## The drone

The drone is a camera on a spherical body. The platform executes every command within these limits:

| Property | Value |
| --- | --- |
| Body | sphere of radius 0.15 m centered at the camera, plus a 0.005 m contact margin (clearance 0.155 m) |
| Speed | 0.5 m/s translation at constant speed |
| Turning | yaw and pitch at 60 °/s each; no roll |
| Camera pitch | −90° to +25°; a commanded pitch outside this range is executed at the bound |
| Camera | RGB 640 × 480, horizontal field of view 75.2°, 10 Hz |
| IMU | 100 Hz, synthesized from the executed motion (hovering included), with the noise parameters of the episode file |
| Control | 100 Hz |

A command is a `move_to` target, a `trajectory` of waypoints (optionally with arrival times), a `hover` of a
given duration, or `done`. Targets are given in world coordinates or relative to the camera. A leg that is
faster than the limits is slowed to them. At setup, every method receives these limits
(`activebench_embodiment_limits_v1`: speed, yaw and pitch rate, body radius, contact margin, pitch range) and
may plan with them.

**Collisions.** Before a command starts, the platform checks the whole command against the scene's collision
proxy (a voxel grid of the static scene, packaged with each scene) and against the actors' scripted motion.
Unknown space and space outside the proxy count as blocked. If any part of the command would bring the body
into contact, the whole command is refused; the drone keeps its previous valid command or hovers. The method
learns only that the command was refused, never what blocked it. The check is the same for every method. The
proxy is conservative: in places it blocks the body before the rendered surface (median clearance about
0.23 m in `apartment_1` and 0.17 m in `mp3d_17DRP5sb8fy`, against the declared 0.155 m).

## Scenes

Six indoor scenes: three meshes and three 3D Gaussian Splatting (3DGS) scenes. Each scene has one start pose,
four packaged episodes (levels D0 to D3, seed 0), a collision proxy and the routes of its actors, all under
`scenes/<scene>/`. The scene assets themselves are fetched from their sources by `scripts/install_scenes.py`,
each file checked by sha256 ([DEPLOYMENT.md](DEPLOYMENT.md#first-flight)).

| Scene | Kind | Source | People D1 / D2 / D3 | Objects D1 / D2 / D3 |
| --- | --- | --- | --- | --- |
| `apartment_1` | mesh | Habitat test scenes, with sealed holes in the mesh | 1 / 2 / 4 | 1 / 2 / 3 |
| `mp3d_17DRP5sb8fy` | mesh | Matterport3D example scene | 1 / 2 / 3 | 1 / 2 / 3 |
| `skokloster-castle` | mesh | Habitat test scenes, scaled to meters (0.6278 m per unit) | 1 / 2 / 3 | 1 / 2 / 4 |
| `interior_0007` | 3DGS | InteriorGS | 1 / 3 / 5 | 1 / 2 / 3 |
| `interior_0044` | 3DGS | InteriorGS | 1 / 2 / 6 | 1 / 3 / 5 |
| `interior_0637` | 3DGS | InteriorGS, entrance door closed and floaters in two sliding doors removed | 1 / 2 / 4 | 1 / 3 / 5 |

The sealed `apartment_1` stage and the edited `interior_0637` stage are built byte for byte from the upstream
files at installation. The 3DGS scenes declare a reviewed workspace box: their collision proxies are closed
outside it, and evaluation cameras are sampled inside it. Scene terms: [THIRD_PARTY.md](../THIRD_PARTY.md).

## Dynamic levels

- **D0** is static: no actors.
- **D1** adds one person and one object. **D2** keeps D1 unchanged and adds more; **D3** keeps D2 unchanged and
  adds more (table above).
- People are Habitat humanoids with their walking animation; objects are ReplicaCAD objects. Each actor follows
  a fixed route (a loop, or back and forth) at its own speed for the whole 300 s.
- The motion is scripted, so every method meets the same actors at the same times. Flights of different methods
  in one cell are paired.

More actors do not always mean more occlusion in a given flight. The dynamic exposure metric
([below](#dynamic-exposure)) reports how much of each flight's view the actors actually covered.

## Declared inputs

Each method declares what it needs in its `MethodInfo` ([METHODS.md](METHODS.md#what-the-adapter-declares)),
and the platform delivers exactly that and nothing else:

- **Observations:** RGB, depth (ground truth), camera pose (ground truth), IMU, camera intrinsics.
- **Priors:** `workspace_bounds` (a box, see below), `gt_surface_coverage_prior` (ground-truth surface samples).
- **Simulator services:** `candidate_depth` (ground-truth depth at a candidate view) and `static_mesh_segment`
  (does a straight segment hit the static scene?). A service answers on the live clock: the scene keeps moving
  while it computes.

In minimal mode a method receives depth and pose only when declared.
Clean reference renders and evaluator masks stay out of the agent's input.
The [input table](METHODS.md#registered-methods) includes the priors and
services used by each complete method, including navigation. The low-level
`--input-mode all_gt` setting is for separate diagnostics. Keep its results
out of the minimal-input comparison.

### Workspace box policy

In the paper's protocol no method is given the scene's bounds, with two declared exceptions. A method that
declares `workspace_bounds` receives one axis-aligned box, `[[min x, y, z], [max x, y, z]]` in meters (Habitat world,
Y up), chosen by the environment variable `ACTIVEBENCH_WORKSPACE_BOX_POLICY`:

| Policy | Box the method receives |
| --- | --- |
| `scene_v1` (the default when the variable is unset) | the scene's own box |
| `start_box_40x40x10_v1` (the paper) | a box that carries no scene information: the start position −20.1 / +19.9 m in x and z, −2.1 / +7.9 m in y |

`ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS` is a comma-separated list of method names that keep the scene's box
under another policy. The paper lists `activegamer-adapter-v2,magician-adapter-v3`, the two methods that cannot
work in the start-centered box; they are marked † in the paper's tables. Every flight records the policy, the
box and the scene's box in `runtime.workspace_box` of its manifest. The policy changes only what the method
receives: collision checking and evaluation are the same under every policy.

## Metrics

Scores are computed after the flight from the recorded data, by the same code for every method. A campaign
writes them to `report/results.csv` (one row per cell, failed cells included with empty scores) and to
`report/results.md` ([REPRODUCE.md](REPRODUCE.md#output-layout)).

### Evaluation views

Each scene has two fixed camera catalogs, shared by its four levels. Every target image is a clean render of
the static scene, without actors.

- **Cube views:** 24 spread, reachable centers, each with six square 90° faces: 144 views.
- **Regional views:** cameras near the actors' routes and across the scene, classified per level. A view is
  **severe** when the union of the actors' occlusion masks over the episode covers at least 40 % of the image.
  A view is **clean** when no actor ever occludes it. Occlusion is measured with depth: a pixel is occluded when
  the dynamic render is more than 5 mm in front of the clean one. A catalog holds up to 20 severe views per
  dynamic level and up to 20 clean views.

### Reconstruction quality (common backend)

Every method is scored with the same reconstruction, so that the score measures what the flight recorded, not
the method's own mapper:

1. Take the recorded RGB frames of the flight, at least 1 s apart, with their ground-truth poses.
2. Train vanilla 3DGS with gsplat (the paper: 3,000 iterations at 640 × 480), initialized from the recorded
   RGB-D point cloud and supervised with RGB only. Actor masks are not applied: actors that the flight recorded
   become artifacts in the map.
3. Render the evaluation views and compare them with the clean targets.

| Column | Meaning |
| --- | --- |
| `psnr`, `ssim`, `lpips` | on the cube views. PSNR is per-pixel error and penalizes misregistration and color offsets; SSIM compares local structure in 11-pixel windows; LPIPS compares deep features and penalizes blur, floaters and holes |
| `regional_severe_psnr`, `regional_clean_psnr` | PSNR on the severe and clean regional views: how well the static scene behind moving actors was recovered |
| `completeness_up_0_05`, `_side_`, `_down_` | share of reference surface points within 5 cm of a Gaussian center (opacity-filtered), by surface orientation |
| `accuracy_median` | median distance from Gaussian centers to the reference surface |

### Native maps

A method that builds its own Gaussian map exports it at the deadline. The exported map is rendered at the same
views with the method's own renderer: `native_cube_psnr`, `native_regional_severe_psnr`,
`native_regional_clean_psnr`. A map refined after the deadline never counts as the online result. For methods
that estimate their own geometry and poses, the report adds depth error at the evaluation views
(`native_depth_mae_fixed`) and trajectory error (`trajectory_ate_rmse_m`, `trajectory_rotation_rmse_deg`, RPE),
aligned on the first camera with scale fixed to 1. These columns are empty for methods given ground-truth depth
or poses.

### Coverage

`coverage_observed_frac` is the share of the scene's surface that the flight saw. The reference is a set of
surface points that a drone in this scene could see:

- Cameras on a 1 m lattice in the free space reachable from the start (with the body's clearance), at the start
  height and 1 m above, each with 4 yaws × 4 pitches, render the clean scene.
- A point is kept only if a camera at a second position also sees it. In the 3DGS scenes, points outside the
  scene's walls, floor and ceiling (reflections in glossy surfaces) are removed.

A reference point counts as observed when some recorded frame (all frames, 10 Hz) sees it: it projects into the
image, lies 0.2 to 6 m away, matches the recorded depth within max(3 cm, 2 % of the depth), and faces the camera
(incidence cosine above 0.1). An actor in front of a surface therefore hides it. `coverage_well_observed_frac`
requires an incidence cosine above 0.5. Coverage is also reported by surface orientation (up, side, down).

### Collisions and refusals

`collision_tested_actions` counts the commands the platform checked, `collision_rejected_actions` those it
refused. `collision_static_actions`, `collision_dynamic_actions` and `collision_unknown_actions` give the cause
(static scene, actors, unknown space; `collision_both_actions` counts commands blocked by both). The refusal
rate is refused over checked commands.

### Dynamic exposure

`dynamic_primary_fraction` is the share of recorded frames in which actors cover strictly more than 10 % of the
image. The report also gives the shares above 5 % and 20 % (`dynamic_frame_fraction_gt_05`, `_10`, `_20`).

### Timing

`actual_acquisition_wall_s` is the measured flight time and `path_length_m` the distance flown. Each flight's
`runtime-events.jsonl` records every command with its anchor and age, missed sensor ticks and missed decision
opportunities; setup and closing are recorded apart from the 300 s.

## Comparing results

- Compare methods on one GPU type, one flight per GPU at a time.
- Compare means over repeated flights: single flights spread widely ([REPRODUCE.md](REPRODUCE.md#spread-of-single-flights)).
- Keep the common-backend and the native scores in separate tables, and keep failed cells in the denominator.
- Runs with a different collision response, workspace box policy, clock mode or reconstruction recipe are
  different protocols; do not rank them together.
