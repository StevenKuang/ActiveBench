# ActiveGAMER baseline image (registry entry `activegamer-adapter-v2`, environment `activegamer`).
#
#   podman build -f docker/methods/activegamer/Dockerfile --target method \
#       --build-arg BASE_IMAGE=localhost/activebench-gs:latest -t activebench-activegamer .
#
# Build context: the repository root. Pins (docker/methods/activegamer/README.md):
#   oppo-us-research/ActiveGAMER 2b6dfebc + submodule spla-tam/SplaTAM da6bbcd2 +
#   JonathonLuiten/diff-gaussian-rasterization-w-depth cb65e4b8 (nested, glm vendored),
#   upstream scripts/activegamer/update_splatam.sh, then patches/0001-activebench_fix1.patch.
#   Env: Python 3.9.19, torch 2.8.0 (PyPI, CUDA 12.8), numpy 2.0.2, from locks/.
# The w-depth rasterizer is rebuilt here for TORCH_CUDA_ARCH_LIST below with nvcc 12.8
# (the reference build was sm_120 only). That is a new binary, not the reference one.

ARG BASE_IMAGE=localhost/activebench-gs:latest
ARG CUDA_IMAGE=docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/2.3.3

FROM ${CUDA_IMAGE} AS cuda

# --------------------------------------------------------------------------- build
FROM ${BASE_IMAGE} AS build
ARG MICROMAMBA_URL
ARG ACTIVEGAMER_COMMIT=2b6dfebc1048cc25961823e9a6ca441fe2d03db3
ARG SPLATAM_COMMIT=da6bbcd24c248dc884ac7f49d62e91b841b26ccc
ARG DGR_COMMIT=cb65e4b86bc3bd8ed42174b72a62e8d3a3a71110
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0+PTX"
ARG BUILD_JOBS=16
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc-13 g++-13 ninja-build git curl ca-certificates bzip2 \
      libglib2.0-0t64 libx11-6 libxcb1 libxau6 libxdmcp6 libbsd0 libgomp1 libudev1 libxext6 \
 && rm -rf /var/lib/apt/lists/*
# nvcc 12.8.93: the same CUDA major/minor as torch 2.8.0's cu128 wheels (and as the conda
# cuda-nvcc 12.8.93 the reference rasterizer was built with).
COPY --from=cuda /usr/local/cuda-12.8 /usr/local/cuda
RUN curl -fsSL "${MICROMAMBA_URL}" | tar -xj -C /usr/local bin/micromamba

COPY docker/methods/activegamer/locks /deps/locks
COPY docker/methods/activegamer/patches /deps/patches
COPY docker/methods/activegamer/check_env.py /deps/check_env.py
RUN cd /deps && sha256sum locks/*.txt patches/*.patch | tee /deps/inputs.sha256

# Conda layer: the measured explicit list minus the 3 aihabitat habitat-sim packages.
RUN micromamba create -y -p /opt/conda/envs/activegamer \
      --file /deps/locks/activegamer-conda-explicit.txt \
 && micromamba clean -afy
# Pip layer: every pip-installed distribution of the measured env (numpy 2.0.2 replaces the
# conda numpy 1.26.4 exactly as in the reference env). opencv is installed last in the
# measured order: headless 4.9.0.80, then opencv-python 5.0.0.93, which owns cv2/.
RUN /opt/conda/envs/activegamer/bin/python -m pip install --no-cache-dir --no-deps \
      --no-build-isolation -r /deps/locks/activegamer-pip.txt \
 && while read -r spec; do \
      /opt/conda/envs/activegamer/bin/python -m pip install --no-cache-dir --no-deps "$spec" || exit 1; \
    done < /deps/locks/activegamer-opencv-order.txt \
 && /opt/conda/envs/activegamer/bin/python -c \
      "import cv2, numpy, torch; assert cv2.__version__ == '5.0.0', cv2.__version__; \
       assert numpy.__version__ == '2.0.2'; assert torch.version.cuda == '12.8', torch.version.cuda; \
       print(cv2.__version__, numpy.__version__, torch.__version__)"

# Method source: upstream + SplaTAM submodule (ssh URLs rewritten to https), upstream's own
# update_splatam.sh, then the ActiveBench fix1 patch.
WORKDIR /opt/methods
RUN git clone https://github.com/oppo-us-research/ActiveGAMER.git \
 && git -C ActiveGAMER checkout --detach ${ACTIVEGAMER_COMMIT} \
 && git -C ActiveGAMER -c url.https://github.com/.insteadOf=git@github.com: \
      submodule update --init --recursive \
 && test "$(git -C ActiveGAMER/third_party/splatam rev-parse HEAD)" = "${SPLATAM_COMMIT}" \
 && test "$(git -C ActiveGAMER/third_party/splatam/diff-gaussian-rasterization-w-depth.git rev-parse HEAD)" = "${DGR_COMMIT}" \
 && cd ActiveGAMER && bash scripts/activegamer/update_splatam.sh \
 && git apply --verbose /deps/patches/*.patch \
 && grep -q ACTIVEBENCH_FIX1 src/planner/rotation_planner_v2.py \
 && grep -q ACTIVEBENCH_FIX1 src/slam/splatam/exploration_map.py \
 && for f in $(cd src/slam/splatam/modified_ver && find . -type f); do \
      cmp "src/slam/splatam/modified_ver/$f" "third_party/splatam/$f" || exit 1; done \
 && git status --porcelain && git -C third_party/splatam status --porcelain

# Rasterizer: build from a copy so the source tree keeps no build/ or egg-info outputs.
ENV CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:${PATH}
RUN cp -a /opt/methods/ActiveGAMER/third_party/splatam/diff-gaussian-rasterization-w-depth.git /build-dgr \
 && rm -rf /build-dgr/.git \
 && cd /build-dgr \
 && CC=gcc-13 CXX=g++-13 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS=${BUILD_JOBS} \
    NVCC_PREPEND_FLAGS="--pre-include cstdint --pre-include cfloat" CXXFLAGS="-include cstdint -include cfloat" \
    /opt/conda/envs/activegamer/bin/python -m pip wheel --no-cache-dir --no-build-isolation --no-deps \
      . -w /opt/wheels/activegamer \
 && /opt/conda/envs/activegamer/bin/python -m pip install --no-cache-dir --no-deps \
      /opt/wheels/activegamer/diff_gaussian_rasterization-*.whl \
 && rm -rf /build-dgr
# Every compiled CUDA binary must carry SASS for each requested architecture (sm_90 = H200).
RUN set -e; out=/opt/wheels/activegamer/cuda-archs.txt; : > $out; \
    for f in $(find /opt/conda/envs/activegamer/lib/python3.9/site-packages/diff_gaussian_rasterization -name '*.so'); do \
      elf=$(/usr/local/cuda/bin/cuobjdump --list-elf "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      ptx=$(/usr/local/cuda/bin/cuobjdump --list-ptx "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      echo "$f: elf=[$elf] ptx=[$ptx]" | tee -a $out; \
      for a in sm_75 sm_80 sm_86 sm_89 sm_90 sm_120; do echo "$elf" | grep -qw $a || { echo "missing $a in $f"; exit 1; }; done; \
      echo "$ptx" | grep -qw sm_120 || { echo "missing PTX 120 in $f"; exit 1; }; \
    done; grep -q sm_90 $out
# Environment gate: check installed packages against the install and native locks.
RUN /opt/conda/envs/activegamer/bin/python /deps/check_env.py \
      /deps/locks /opt/wheels/activegamer/env-check.json
RUN cd /opt/methods/ActiveGAMER && { \
      echo "{\"activegamer\": \"$(git rev-parse HEAD)\","; \
      echo " \"splatam\": \"$(git -C third_party/splatam rev-parse HEAD)\","; \
      echo " \"diff_gaussian_rasterization_w_depth\": \"$(git -C third_party/splatam/diff-gaussian-rasterization-w-depth.git rev-parse HEAD)\","; \
      echo " \"local_steps\": [\"scripts/activegamer/update_splatam.sh\", \"patches/0001-activebench_fix1.patch\"],"; \
      echo " \"torch_cuda_arch_list\": \"${TORCH_CUDA_ARCH_LIST}\","; \
      echo " \"nvcc\": \"$(/usr/local/cuda/bin/nvcc --version | grep -o 'V[0-9.]*')\","; \
      echo " \"cxx\": \"$(g++-13 -dumpfullversion)\"}"; \
    } > /opt/wheels/activegamer/provenance.json \
 && git diff > /opt/wheels/activegamer/activegamer-tree.diff \
 && git -C third_party/splatam diff > /opt/wheels/activegamer/splatam-tree.diff \
 && cp /deps/inputs.sha256 /opt/wheels/activegamer/ \
 && cd /opt/wheels/activegamer && sha256sum *.whl > SHA256SUMS && cat provenance.json SHA256SUMS

# ------------------------------------------------------------------------- runtime
FROM ${BASE_IMAGE} AS method
ENV DEBIAN_FRONTEND=noninteractive
# cv2 (opencv-python 5.0.0.93, non-headless, owns cv2/) and open3d 0.17 load these system
# libraries; libGL/libEGL/libOpenGL already come from the core image.
RUN apt-get update && apt-get install -y --no-install-recommends \
      libglib2.0-0t64 libx11-6 libxcb1 libxau6 libxdmcp6 libbsd0 libgomp1 libudev1 libxext6 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/conda/envs/activegamer /opt/conda/envs/activegamer
COPY --from=build /opt/methods/ActiveGAMER /opt/methods/ActiveGAMER
COPY --from=build /opt/wheels/activegamer /opt/wheels/activegamer
COPY docker/methods/activegamer /opt/activebench/docker/methods/activegamer
# external_repo("ActiveGAMER") reads ACTIVEGAMER_REPO. Weights are not baked in: torchvision's
# AlexNet (torchmetrics LPIPS, instantiated at import of upstream eval_helper.py) is read
# from TORCH_HOME/hub/checkpoints on the read-only /data mount (weights.json); a missing
# file then fails loudly instead of being downloaded into the image.
ENV ACTIVEGAMER_REPO=/opt/methods/ActiveGAMER \
    TORCH_HOME=/data/methods/activegamer/torch \
    ACTIVEBENCH_ENVS_DIR=/opt/conda/envs
# Provenance probes run git as the job user, who does not own the image files.
RUN git config --system --add safe.directory '*'
# CPU part of the smoke test as a build gate (no GPU, no /data during the build): versions,
# pinned tree, method-process imports without habitat_sim/rclpy, fix1 behavior, construction
# of the registry entry activegamer-adapter-v2.
RUN ACTIVEGAMER_SMOKE_BUILD=1 \
    bash /opt/activebench/docker/methods/activegamer/smoke.sh > /opt/wheels/activegamer/smoke-build.json \
 || { cat /opt/wheels/activegamer/smoke-build.json; exit 1; }
