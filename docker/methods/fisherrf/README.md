# FisherRF method image

The image `activebench-fisherrf` runs the FisherRF baseline, registry entry `fisherrf-public-api-v1`. The adapter
(`src/activebench/adapters/blackbox_trial.py`, `FisherRFPublicSelector` in `component_blackbox.py`) proposes
candidate views and, each round, runs FisherRF's released trainer `train.py` on the observed frames and its
released Hessian acquisition `active.H_reg.HRegSelector` on the candidates, unchanged.

## Contents

| Component | Pin |
| --- | --- |
| FisherRF | [JiangWenPL/FisherRF](https://github.com/JiangWenPL/FisherRF) `b7473281`, unmodified, at `/opt/methods/FisherRF` (`FISHERRF_REPO`) |
| `diff_gaussian_rasterization` | graphdeco-inria/diff-gaussian-rasterization `59f5f77e`, glm `5c46b9c0` |
| `simple_knn` | gitlab.inria.fr/bkerbl/simple-knn `44f76429` |
| `modified_diff_gaussian_rasterization` | in-tree `diff/` of the FisherRF commit, glm `4eb3fe1d` |
| Environment | `/opt/conda/envs/fisherrf`: CPython 3.10.20, torch 2.8.0+cu128; `locks/` (59 conda-forge packages, pip lock) |

## Build and run

```bash
docker/activebench.sh build fisherrf                 # needs the gs image
ACTIVEBENCH_IMAGE=activebench-fisherrf docker/activebench.sh run bash docker/methods/fisherrf/smoke.sh
ACTIVEBENCH_IMAGE=activebench-fisherrf docker/activebench.sh fly apartment_1 d1 fisherrf-public-api-v1
```

`FISHERRF_SMOKE_GPU=0` skips the smoke test's GPU round. FisherRF needs no weights: its trainer starts each round
from random points in the workspace box.

## Declared inputs

RGB, intrinsics, ground-truth depth (used by the candidate pool), ground-truth pose, and a workspace box (the
start-centered box in the paper's protocol). No simulator services.

## Deviations from upstream

- No source patch.
- The candidate views come from a benchmark-owned local pool: 50 poses within 2 m of the drone, in space the
  depth images have shown free. The released selector picks among them.
- The three CUDA extensions are rebuilt from source (nvcc 12.8.93, gcc 13, SASS sm_75 to sm_120 plus PTX 120;
  the reference also had sm_50 to sm_70 and sm_100). Numerics should match but are not verified bit for bit.
  sm_100 GPUs are not covered.
- The locked conda build tool chain is installed but not used.
- The environment never contained habitat-sim; nothing was removed from the locks.

**License:** FisherRF, its `diff/` fork and both submodules are under the Inria/MPII Gaussian-Splatting license
(non-commercial research and evaluation only).
