# R3CON method image

The image `activebench-r3con` runs the R3CON baseline, registry entry `r3con-pano-native-loop-v1`. The adapter
(`src/activebench/adapters/native_loop_blackbox.py`) runs R3CON's own loop (`mapper.run`) with its panorama
planner (`confidence_pano`) and supplies only its simulator interface.

## Contents

| Component | Pin |
| --- | --- |
| R3CON | [jkff00/R3CON](https://github.com/jkff00/R3CON) `d980adcb` + one patch = commit `a1b38bd1` (tree `e9f2897f`), at `/opt/methods/R3CON` (`R3CON_REPO`) |
| glm (headers of `diff_gauss`) | g-truc/glm `6f14f479` |
| `diff_gaussian_rasterization_2d` | liren-jin/diff-gaussian-rasterization_2d `53be5e91` |
| Environment | `/opt/conda/envs/r3con`: CPython 3.9.19, torch 2.8.0+cu128; `locks/` (218 conda packages with md5, 122 hash-checked pip pins) |

## Build and run

```bash
docker/activebench.sh build r3con                    # needs the gs image
docker/activebench.sh fetch --weights r3con          # AlexNet weights for LPIPS (244 MB)
ACTIVEBENCH_IMAGE=activebench-r3con docker/activebench.sh run bash docker/methods/r3con/smoke.sh
ACTIVEBENCH_IMAGE=activebench-r3con docker/activebench.sh fly apartment_1 d1 r3con-pano-native-loop-v1
```

`R3CON_SMOKE_CPU_ONLY=1` runs the smoke test without a GPU. R3CON has no learned checkpoint; the AlexNet file is
read from `/data/methods/r3con/torch` (`TORCH_HOME`).

## Declared inputs

RGB, intrinsics, ground-truth depth, ground-truth pose, and a workspace box (the start-centered box in the
paper's protocol). No simulator services.

## Deviations from upstream

- One patch (`patches/0001-Raise-unreachable-NBV-failure-in-headless-planner.patch`): `planning/plan_base.py`
  raises a `RuntimeError` instead of calling `pdb.set_trace()` when no next view is reachable, so a headless run
  ends instead of waiting for a debugger.
- The adapter replaces R3CON's simulator: the platform delivers the posed RGB-D frames and the shared deadline,
  and the next plan starts from the executed endpoint pose.
- The voxel safety margin is raised to at least the drone's declared clearance (0.155 m); the released margin is
  never lowered.
- habitat-sim (with its bundled pillow) is not installed; the method process never imports it.
- ActiveBench is not installed into the environment; it comes from `PYTHONPATH=/opt/activebench/src`.
- Both CUDA extensions are rebuilt from source (nvcc 12.8.93, gcc 13, SASS sm_75 to sm_120 plus PTX 120). They
  are new binaries, so planner numerics may differ slightly from the reference machine.
- The locked conda compiler packages are installed but not used.

**Licenses:** R3CON is MIT; the rasterizers are under the Inria Gaussian-Splatting license (non-commercial
research); 27 conda packages come from `repo.anaconda.com/pkgs/main` (Anaconda's terms).
