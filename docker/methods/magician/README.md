# MAGICIAN method image

The image `activebench-magician` runs the MAGICIAN baseline, registry entry `magician-adapter-v3` (options
`beam_width: 10, beam_steps: 10`). The adapter (`src/activebench/adapters/magician_adapter_v3.py`) runs the
released beam-search planner over imagined Gaussians.

## Contents

| Component | Pin |
| --- | --- |
| MAGICIAN | [shiyao-li/MAGICIAN](https://github.com/shiyao-li/MAGICIAN) `1aad1787` + `patches/MAGICIAN.patch`, at `/opt/methods/MAGICIAN` (`MAGICIAN_REPO`) |
| RaDe-GS (submodule) | HKUST-SAIL/RaDe-GS `5f5cd3b0`, with simple-knn `44f76429` and glm `5c46b9c0` |
| pytorch3d, fused-ssim | facebookresearch/pytorch3d `7f8a8a14` (0.7.9), rahul-goel/fused-ssim `a7c48d6d` |
| Environment | `/opt/conda/envs/magician`: CPython 3.10.20, torch 2.11.0+cu130, numpy 2.2.5; `locks/` (52 conda packages, 128 pip pins); needs NVIDIA driver 580 or newer |

## Build and run

```bash
docker/activebench.sh build magician                 # needs the gs image
docker/activebench.sh fetch --weights magician       # checks the three files you staged; prints where they belong
ACTIVEBENCH_IMAGE=activebench-magician docker/activebench.sh run bash docker/methods/magician/smoke.sh
ACTIVEBENCH_IMAGE=activebench-magician docker/activebench.sh fly apartment_1 d1 magician-adapter-v3
```

The authors distribute the weights through a Google Drive folder, without a license: download them yourself,
do not redistribute them, and stage them under `/data/methods/magician/weights/` (`macarons/trained_macarons.pth`,
`macarons/pretrained_macarons.pth`, `resnet/depth_with_resnet_imagenet_weights.pth`). The adapter writes frames
into the checkout: run one MAGICIAN flight per container.

## Declared inputs

RGB, intrinsics, ground-truth depth (its published protocol), ground-truth pose, the scene's own workspace box
(a declared exception to the paper's box policy), ground-truth surface samples (`surface_samples_path`, used only
for MAGICIAN's own coverage printout), and the `static_mesh_segment` service: does a straight segment hit the
static scene? In mesh scenes it is answered from the stage's collision mesh, in 3DGS scenes from the collision
proxy (entries into occupied or unknown cells, or leaving the box, without the body radius). The two scene groups
therefore rest on different service geometries.

## Deviations from upstream

- **Start-anchored lattice.** The pose lattice keeps its counts and spacing but is shifted so that one node is
  the episode start (the released settings start at a lattice node).
- **Executed pose.** The camera state, its history and the visited flags are updated when the endpoint
  observation arrives, from the measured pose, so a refused motion leaves them where the drone is.
- `patches/MAGICIAN.patch` edits only the upstream test configuration (`numGPU`, scene list), which is not on the
  adapter path; it keeps the upstream CRLF line endings.
- tetra-nerf is not built: it serves only RaDe-GS mesh extraction, which the adapter does not use.
- The four CUDA extensions are rebuilt with nvcc 13.0.3 and gcc 13 for sm_75 to sm_120 (the reference: nvcc 13.1,
  gcc 11.5, sm_120 only). GPU results are not assumed bit-identical.
- The environment imports conda's numpy 2.2.5; a stale pip record of numpy 2.2.6 is not reproduced.

**Licenses:** MAGICIAN has no license file; the diff-gaussian-rasterization and simple-knn sources are under the
Inria Gaussian-Splatting license (non-commercial research); 50 of the 52 conda packages come from
`repo.anaconda.com/pkgs/main` (Anaconda's terms).
