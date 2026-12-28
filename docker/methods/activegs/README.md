# ActiveGS method image

The image `activebench-activegs` runs the ActiveGS baseline, registry entry `activegs-native-loop-v1`. The adapter
(`src/activebench/adapters/native_loop_blackbox.py`) runs ActiveGS's own loop (`mapper.run` with its Gaussian map,
voxel map and confidence planner) unchanged and supplies only its simulator and recorder interfaces.

## Contents

| Component | Pin |
| --- | --- |
| ActiveGS | [dmar-bonn/active-gs](https://github.com/dmar-bonn/active-gs) `558121a0`, unmodified, at `/opt/methods/active-gs` (`ACTIVEGS_REPO`) |
| `diff_gaussian_rasterization_2d` | liren-jin/diff-gaussian-rasterization_2d `53be5e91`: the wheel built in the `r3con` image |
| Environment | `/opt/conda/envs/activegs`: CPython 3.9.19, torch 2.8.0+cu128; `locks/` (218 conda packages with md5, 122 hash-checked pip pins; the same set as `r3con`) |

## Build and run

```bash
activebench install activegs
activebench run --method activegs --scene apartment_1 --level d1 --headless
activebench view
```

The [shared installer](install.sh) creates the environment, checks out ActiveGS
and installs the CUDA extension. Inside a container build it verifies the
wheel supplied by R3CON. On [a native simulator workstation](../../../docs/DEPLOYMENT.md#install-one-method)
it compiles the same source with the locked CUDA 12.8 compiler. The installer
discards the binary shipped in that upstream source tree before compiling.

The AlexNet file is read from `/data/methods/activegs/torch` (`TORCH_HOME`); ActiveGS builds an LPIPS model at
import and cannot start without it.

## Declared inputs

RGB, intrinsics, ground-truth depth, ground-truth pose, and a workspace box (the start-centered box in the
paper's protocol). With the adapter option `has_missing_surface` (not set in `configs/methods.yaml`), candidate
masks would come from the declared `candidate_depth` service.

## Deviations from upstream

- No source patch.
- The adapter replaces ActiveGS's simulator: the platform delivers the posed RGB-D frames (ground-truth depth,
  without the released simulator's depth noise) and the shared deadline, and the next plan starts from the
  executed endpoint pose.
- The voxel safety margin is raised to at least the drone's declared clearance (0.155 m); the released margin is
  never lowered.
- habitat-sim (with magnum and its bundled pillow) is not installed; the method process never imports it.
- R3CON's `diff_gauss`, left over in the reference environment, is not installed.
- ActiveBench is not installed into the environment; it comes from `PYTHONPATH=/opt/activebench/src`.
- The rasterizer is a new binary (gcc 13 instead of 14.3; SASS sm_75 to sm_120 plus PTX 120 instead of sm_50 and
  up). The native install uses the locked conda compiler and headers.
- When upstream `PlanBase.plan` meets a path of infinite length it calls `pdb.set_trace()`; with stdin closed
  this raises an error, which the adapter reports as a native failure.

**Licenses:** ActiveGS is MIT; the rasterizer is under the Inria Gaussian-Splatting license (non-commercial
research); 27 conda packages come from `repo.anaconda.com/pkgs/main` (Anaconda's terms).
