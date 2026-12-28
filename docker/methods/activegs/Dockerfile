# ActiveGS baseline image (registry entry `activegs-native-loop-v1`, environment `activegs`).
#
#   podman build -f docker/methods/activegs/Dockerfile --target method \
#       --build-arg BASE_IMAGE=localhost/activebench-gs:latest -t activebench-activegs .
#
# Build context: the repository root (like docker/Dockerfile.gs).
# Method env:    /opt/conda/envs/activegs (Python 3.9.19, torch 2.8.0 cu128) from the
#                locks in docker/methods/activegs/locks/ (the reference env is a clone of
#                the r3con env; see README.md for the declared lock deviations).
# Method source: upstream dmar-bonn/active-gs @558121a, unmodified (no patches), with .git
#                kept so runtime provenance (capture_repository) records the commit.
# Rebuilt:       diff_gaussian_rasterization_2d (liren-jin @53be5e91) for
#                sm_75/80/86/89/90/120 + PTX(120) with nvcc 12.8 (CUDA major = torch's cu12).
# Weights:       not baked. torchvision AlexNet (LPIPS backbone, built at import by
#                active-gs mapping/utils.py) is read from TORCH_HOME=/data/methods/activegs/torch.

ARG BASE_IMAGE=localhost/activebench-gs:latest
ARG CUDA_IMAGE=docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/2.3.3
# The r3con image built diff_gaussian_rasterization_2d from the same commit and toolchain. On
# the reference machine both envs load the byte-identical extension, so this image installs
# that same wheel instead of compiling a second, different binary.
ARG R3CON_IMAGE=localhost/activebench-r3con:latest

FROM ${CUDA_IMAGE} AS cuda
FROM ${R3CON_IMAGE} AS r3con

# ---------------------------------------------------------------------- build stage
FROM ${BASE_IMAGE} AS build
ARG MICROMAMBA_URL
ARG ACTIVEGS_URL=https://github.com/dmar-bonn/active-gs.git
ARG BUILD_JOBS=16
ENV DEBIAN_FRONTEND=noninteractive
# CUDA 12.8 toolkit (nvcc 12.8.93) only in this stage; torch 2.8.0 is a cu128 wheel.
COPY --from=cuda /usr/local/cuda /usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc-13 g++-13 git bzip2 ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "${MICROMAMBA_URL}" | tar -xj -C /usr/local bin/micromamba \
 && /usr/local/bin/micromamba --version

# One installation recipe for the method. The preceding image already
# built the CUDA extension, so verify and reuse that wheel.
COPY docker/methods/activegs/locks /recipe/locks
COPY docker/methods/activegs/install.sh /recipe/install.sh
COPY --from=r3con /opt/wheels/r3con /deps/r3con-wheels
RUN bash /recipe/install.sh /opt/conda/envs/activegs /opt/methods/active-gs /wheels /deps/r3con-wheels \
 && test -z "$(git -C /opt/methods/active-gs status --porcelain)" \
 && micromamba clean -afy

# Every CUDA binary built here must carry sm_90 (H200) SASS.
RUN set -e; found=0; \
    for f in $(find /opt/conda/envs/activegs/lib/python3.9/site-packages/diff_gaussian_rasterization_2d -name '*.so'); do \
      found=1; \
      elf=$(/usr/local/cuda/bin/cuobjdump --list-elf "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      ptx=$(/usr/local/cuda/bin/cuobjdump --list-ptx "$f" | grep -oE '(sm|compute)_[0-9]+' | sort -u | tr '\n' ' '); \
      echo "$f: elf=[$elf] ptx=[$ptx]" | tee -a /wheels/cuda-archs.txt; \
      for a in sm_75 sm_80 sm_86 sm_89 sm_90 sm_120; do echo "$elf" | grep -qw "$a" || { echo "missing $a in $f"; exit 1; }; done; \
      echo "$ptx" | grep -qE '(sm|compute)_120' || { echo "missing PTX 120 in $f"; exit 1; }; \
    done; [ "$found" = 1 ]
# Record the resulting env (for the image receipt / README comparison).
RUN /opt/conda/envs/activegs/bin/python -m pip list --format=freeze > /wheels/pip-freeze.txt \
 && ls /opt/conda/envs/activegs/conda-meta | grep '\.json$' | sort > /wheels/conda-meta.txt \
 && sha256sum /wheels/pip-freeze.txt /wheels/conda-meta.txt

# ------------------------------------------------------------------------ runtime
FROM ${BASE_IMAGE} AS method
# Runtime libraries resolved outside the env by open3d 0.17 / opencv / torch (inventory ldd).
RUN apt-get update && apt-get install -y --no-install-recommends \
      git libgomp1 libgl1 libglx0 libopengl0 libglvnd0 libegl1 libx11-6 libxcb1 libxau6 \
      libxdmcp6 libudev1 libbsd0 libmd0 libcap2 zlib1g libstdc++6 libgcc-s1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/conda/envs/activegs /opt/conda/envs/activegs
COPY --from=build /opt/methods/active-gs /opt/methods/active-gs
COPY --from=build /wheels /opt/wheels/activegs
# The method directory (smoke.sh, locks, weights.json) may postdate the core image's COPY.
COPY docker/methods/activegs /opt/activebench/docker/methods/activegs
# Containers run as the submitting user, not the image owner: allow git provenance reads.
RUN git config --system --add safe.directory /opt/methods/active-gs \
 && chmod 0755 /opt/activebench/docker/methods/activegs/smoke.sh
ENV ACTIVEBENCH_ENVS_DIR=/opt/conda/envs \
    ACTIVEGS_REPO=/opt/methods/active-gs \
    ACTIVEGS_WEIGHTS_DIR=/data/methods/activegs \
    TORCH_HOME=/data/methods/activegs/torch
# Build-time import check without a GPU (CUDA kernels and LPIPS on cuda run in smoke.sh).
RUN CUDA_VISIBLE_DEVICES= /opt/conda/envs/activegs/bin/python -c "import torch, torchvision, torchmetrics, diff_gaussian_rasterization_2d, open3d, cv2, omegaconf, einops, jaxtyping, imgviz, trimesh, scipy, PIL; import diff_gaussian_rasterization_2d._C; print('activegs env ok', torch.__version__, open3d.__version__, cv2.__version__)" \
 && cd /tmp && CUDA_VISIBLE_DEVICES= PYTHONPATH=/opt/activebench/src /opt/conda/envs/activegs/bin/python -c "import sys, activebench.realtime_rpc, activebench.embodiment_receivers; from activebench.registry import build_agent; a = build_agent('activegs-native-loop-v1', {'scene_bbox': [[-3.0, 0.0, -3.0], [3.0, 2.5, 3.0]]}, allow_streaming=True, factory_input_policy='realtime_factory_inputs_v1'); assert str(a.repo_root) == '/opt/methods/active-gs', a.repo_root; assert a.info().conda_env == 'activegs' and a.planner_config == 'confidence', a.info(); assert 'habitat_sim' not in sys.modules; print('activebench worker construction ok', a.repo_root)"
