# TRACE method image

The image `activebench-trace` runs the TRACE baseline, registry entry `trace`. The adapter
(`src/activebench/adapters/trace.py`) keeps TRACE's released horizon loop and replaces only its simulator.

## Contents

| Component | Pin |
| --- | --- |
| TRACE | [spikelab-jhu/trace-active-reconstruction](https://github.com/spikelab-jhu/trace-active-reconstruction) `17364d42`, unmodified, at `/opt/methods/trace-active-reconstruction` (`TRACE_REPO`) |
| `diff_gaussian_rasterization_2d` | the wheel of the `activegs` image, reused byte for byte |
| Environment | `/opt/conda/envs/trace`: CPython 3.9.19, torch 2.8.0+cu128; the ActiveGS locks plus `requirements-delta.txt` (39 exact versions measured from the reference environment, among them torchmetrics 1.6.1, trimesh 4.4.1, opencv-python 4.6.0.66, seaborn 0.13.2) |

## Build and run

```bash
docker/activebench.sh build trace                    # needs the gs and activegs images
docker/activebench.sh fetch --weights trace          # AlexNet weights, staged in R3CON's directory
ACTIVEBENCH_IMAGE=activebench-trace docker/activebench.sh run bash docker/methods/trace/smoke.sh --output /out/trace-smoke.json
ACTIVEBENCH_IMAGE=activebench-trace docker/activebench.sh fly apartment_1 d1 trace
```

The smoke test needs a GPU (`--cpu-only --output NEW.json` runs the weaker CPU check). The AlexNet file is read
from `/data/methods/r3con/torch`.

## Declared inputs

RGB, intrinsics, ground-truth depth, ground-truth pose, and a workspace box (the start-centered box in the
paper's protocol). No simulator services.

## Deviations from upstream

- **Executed pose.** The released planner sets its pose to the planned endpoint, because its simulator
  teleports. Before each plan the adapter sets it to the measured endpoint pose, so a refused motion starts the
  next horizon where the drone is.
- **Depth.** Ground-truth depth with the released coding (−1 outside the depth range, −2 for missing surface),
  without the released simulator's multiplicative depth noise.
- **Clock.** Planning, mapping and flight share the platform's 300 s; the released modeled flight time is not
  used.
- The voxel safety margin is set to the drone's declared clearance (0.155 m).
- The frames recorded while a horizon is flown (10 Hz) and its endpoint frame form the horizon's frame list.
- habitat-sim and the unrelated `diff_gauss` of the reference environment are not installed.
- OpenCV 4.6.0.66 is installed last so that it takes precedence over the base's headless 4.9.0.80, as in the
  reference environment.

**Licenses:** TRACE is MIT; the rasterizer is under the Inria Gaussian-Splatting license (non-commercial research).
