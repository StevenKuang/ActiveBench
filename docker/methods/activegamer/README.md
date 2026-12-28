# ActiveGAMER method image

The image `activebench-activegamer` runs the ActiveGAMER baseline, registry entry `activegamer-adapter-v2`
(`src/activebench/adapters/activegamer_adapter_v2.py`). The released loop and its open-loop path following run
unchanged; the adapter loads the released configuration of the scene's dataset.

## Contents

| Component | Pin |
| --- | --- |
| ActiveGAMER | [oppo-us-research/ActiveGAMER](https://github.com/oppo-us-research/ActiveGAMER) `2b6dfebc` + `patches/0001-activebench_fix1.patch`, at `/opt/methods/ActiveGAMER` (`ACTIVEGAMER_REPO`) |
| SplaTAM (submodule) | `da6bbcd2`, with the upstream step `scripts/activegamer/update_splatam.sh` applied |
| diff-gaussian-rasterization-w-depth (nested submodule) | `cb65e4b8` |
| Environment | `/opt/conda/envs/activegamer`: CPython 3.9.19, torch 2.8.0+cu128; `locks/` (218 conda packages, 136 pip pins) |

## Build and run

```bash
docker/activebench.sh build activegamer              # needs the gs image
docker/activebench.sh fetch --weights activegamer    # AlexNet weights for LPIPS
ACTIVEBENCH_IMAGE=activebench-activegamer docker/activebench.sh run bash docker/methods/activegamer/smoke.sh
ACTIVEBENCH_IMAGE=activebench-activegamer docker/activebench.sh fly apartment_1 d1 activegamer-adapter-v2
```

The AlexNet file is read from `/data/methods/activegamer/torch` (`TORCH_HOME`).

## Declared inputs

RGB, intrinsics, ground-truth depth, ground-truth pose, the scene's own workspace box (a declared exception to
the paper's box policy: ActiveGAMER cannot work in the start-centered box), and the `candidate_depth` service:
ground-truth depth rendered at candidate views, answered on the live clock.

## Deviations from upstream

- The patch `0001-activebench_fix1.patch` changes two places: `lerp_quaternions` handles two identical
  orientations (upstream divides by zero), and the nearest-occupied-voxel search runs in bounded batches (a
  fixed batch asked for 6.3 GiB more on a 3DGS scene), with the same result and order.
- Configuration: the released configuration of the scene's dataset, MP3D (`GdvgFV5R1Z5`) for MP3D scenes and
  Replica office0 otherwise. The scene box replaces `bbox_bound`; the first observation is the start.
- Candidate depth comes from the platform's `candidate_depth` service instead of upstream's simulator; poses
  are the platform's ground-truth poses.
- The adapter hands each candidate depth to the planner as a GPU tensor; upstream's simulator returns a CPU
  tensor. The computed values are the same; the planner saves about 7.7 ms per candidate on the live clock
  (about 26 s per flight in `skokloster-castle`), in the method's favor.
- The planner's collision threshold is set to the drone's declared clearance (0.155 m).
- The environment is ActiveBench's port of upstream (upstream: Python 3.8, torch 1.12.1 cu116, mmcv 2.0 and a
  habitat-sim fork). habitat-sim and its metapackages, `diff_gauss`, `diff_gaussian_rasterization_2d` and the
  editable install of ActiveBench are left out; the method process never imports habitat-sim.
- Two quirks of the reference environment are kept: pip's numpy 2.0.2 shadows conda's 1.26.4 (`pip check`
  reports `numpy-quaternion`), and opencv-python 5.0.0.93 is installed over the headless 4.9.0.80.
- The rasterizer is rebuilt (nvcc 12.8.93, gcc 13, SASS sm_75 to sm_120 plus PTX 120; the reference was sm_120
  only), so renders are not bit-identical to the reference machine's. sm_100 GPUs are not covered.

**Licenses:** ActiveGAMER is MIT (OPPO), SplaTAM BSD-3; the rasterizer is under the Inria Gaussian-Splatting
license (non-commercial research); 27 conda packages come from `repo.anaconda.com/pkgs/main` (Anaconda's terms).
