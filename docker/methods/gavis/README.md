# GAVIS method image

The image `activebench-gavis` runs the GAVIS baseline, registry entry `gavis-public-api-v1` (options
`single_center_extent_fallback: true, train_iterations: 3500`). The adapter (`src/activebench/adapters/blackbox_trial.py`,
`GavisPublicSelector` in `component_blackbox.py`) proposes candidate views, trains with GAVIS's released
`train_gaussian_model` and scores the candidates with its released uncertainty.

## Contents

| Component | Pin |
| --- | --- |
| GAVIS | [xsj01/gavis](https://github.com/xsj01/gavis) `85a7197c` + `patches/gavis-activebench_fix1.patch`, at `/opt/methods/gavis` (`GAVIS_REPO`) |
| `diff_gaussian_rasterization` | graphdeco-inria diff-gaussian-rasterization, branch `dr_aa`, `9c5c2028`, glm `5c46b9c0` |
| `gavis_rasterization` | xsj01/gavis_rasterizer `9fe5f62d`, with the shim `gavis_rasterizer.py` (upstream imports `gavis_rasterizer`; the package installs as `gavis_rasterization`) |
| `simple_knn` | YixunLiang/simple-knn `a019aef2` |
| Environment | `/opt/conda/envs/gavis`: CPython 3.10.20, torch 2.8.0+cu128, numpy 2.2.6; `locks/` (59 conda packages, version-exact pip pins) |

## Build and run

```bash
docker/activebench.sh build gavis                    # needs the gs image
ACTIVEBENCH_IMAGE=activebench-gavis docker/activebench.sh run bash docker/methods/gavis/smoke.sh --gpu-e2e
ACTIVEBENCH_IMAGE=activebench-gavis docker/activebench.sh fly apartment_1 d1 gavis-public-api-v1
```

Without a flag the smoke test checks the CPU side only; `--gpu` adds the CUDA kernels, `--gpu-e2e` one selection
round. GAVIS has no pretrained weights.

## Declared inputs

RGB, intrinsics, ground-truth depth, ground-truth pose, and a workspace box (the start-centered box in the
paper's protocol). No simulator services.

## Deviations from upstream

- The patch adds an opt-in parameter `single_center_extent_fallback` to `train_gaussian_model`: when all camera
  centers coincide (zero extent, so every Gaussian would be pruned), it uses half the longest box side as the
  scene scale. Real camera baselines are unchanged. The campaign enables it.
- The candidate views come from a benchmark-owned local pool: 50 poses within 2 m of the drone, in space the
  depth images have shown free. The released uncertainty picks among them.
- The environment is an existing port to torch 2.8 / CUDA 12.8 (upstream pins torch 2.0.1+cu117). Mixed cu12 and
  cu13 NVIDIA wheels of the reference environment are reproduced, so torch loads cuDNN 9.20.0.
- The three CUDA extensions are rebuilt (nvcc 12.8, gcc 13, SASS sm_75 to sm_120 plus PTX 120; the reference
  had sm_50 to sm_120). Numerics are not assumed bit-identical. sm_100 GPUs are not covered.
- nerfacc is installed but not pre-built: GAVIS never calls its CUDA operations.
- The environment never contained habitat-sim; the method process imports neither it nor ROS.

**Licenses:** see the upstream repositories; the graphdeco-inria rasterizer is under the Inria Gaussian-Splatting
license (non-commercial research).
