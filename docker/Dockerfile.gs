# ActiveBench Gaussian-splat simulator layer: adds the habitat-gs environment (zju3dv/habitat-gs
# adbc83eb + scripts/dependencies/habitat-gs.patch, CUDA rasterizer, torch 2.12.1 cu130) to
# the core image, so InteriorGS stages (.gs.ply) can be simulated.
#
#   podman build -f docker/Dockerfile.gs --build-arg CORE_IMAGE=localhost/activebench-core-<rev> \
#       -t activebench-gs .
#
# The reference build was sm_120 only (the local patch hard-codes "120"); this image builds
# CUDA_ARCHS for every GPU generation torch 2.12 cu130 supports. That is a new binary: GS
# render outputs are not assumed bit-identical to the reference machine's.
# Python-RVO2 (ORCA crowd preparation only) is not installed: its source pin was lost and the
# packaged campaign uses recorded human tracks.

ARG CORE_IMAGE=localhost/activebench-core:latest
ARG CUDA_IMAGE=docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/2.3.3

FROM ${CUDA_IMAGE} AS cuda

# ------------------------------------------------------------------ habitat-gs build
FROM ${CORE_IMAGE} AS gs-build
ARG MICROMAMBA_URL
ARG HABITAT_GS_COMMIT=adbc83eba0a4993083d84c705476858477e92da6
ARG CUDA_ARCHS="75;80;86;89;90;120"
ARG BUILD_JOBS=16
COPY --from=cuda /usr/local/cuda /usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc-13 g++-13 git git-lfs bzip2 \
      libegl-dev libopengl-dev libgl-dev libglvnd-dev libjpeg-dev xorg-dev \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "${MICROMAMBA_URL}" | tar -xj -C /usr/local bin/micromamba
COPY scripts/dependencies/habitat-gs-conda-explicit.txt scripts/dependencies/habitat-gs-pip.txt \
     scripts/dependencies/habitat-gs.patch /deps/
RUN micromamba create -y -p /opt/conda/envs/habitat-gs --file /deps/habitat-gs-conda-explicit.txt \
 && micromamba clean -afy
# Without build isolation the sdists in the lock (chumpy) build against the env itself, so the
# build backend and numpy from the same lock must be present before the rest is resolved.
RUN P=/opt/conda/envs/habitat-gs/bin/python \
 && $P -m pip install --no-cache-dir --no-deps \
      $(grep -iE '^(setuptools|numpy)==' /deps/habitat-gs-pip.txt) \
 && $P -m pip install --no-cache-dir --no-deps --no-build-isolation -r /deps/habitat-gs-pip.txt
WORKDIR /src
RUN git clone https://github.com/zju3dv/habitat-gs.git \
 && git -C habitat-gs checkout --detach ${HABITAT_GS_COMMIT} \
 && git -C habitat-gs submodule update --init --recursive \
 && git -C habitat-gs apply /deps/habitat-gs.patch \
 && sed -i "s/CMAKE_CUDA_ARCHITECTURES \"120\"/CMAKE_CUDA_ARCHITECTURES \"${CUDA_ARCHS}\"/" habitat-gs/src/CMakeLists.txt \
 && sed -i "s/CUDA_ARCHITECTURES \"120\"/CUDA_ARCHITECTURES \"${CUDA_ARCHS}\"/" habitat-gs/src/esp/CMakeLists.txt \
 && ! grep -rn '"120"' habitat-gs/src/CMakeLists.txt habitat-gs/src/esp/CMakeLists.txt \
 && git -C habitat-gs diff --stat
ENV PATH=/usr/local/cuda/bin:${PATH}
RUN cd habitat-gs \
 && HABITAT_WITH_CUDA=ON HABITAT_WITH_BULLET=ON HABITAT_BUILD_GUI_VIEWERS=OFF HABITAT_WITH_AUDIO=OFF \
    CUDACXX=/usr/local/cuda/bin/nvcc CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13 \
    CUDAFLAGS="-I/opt/conda/envs/habitat-gs/include" \
    CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}" CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS} \
    /opt/conda/envs/habitat-gs/bin/python -m pip wheel --no-build-isolation --no-deps . -w /wheels \
 && /opt/conda/envs/habitat-gs/bin/python -m pip install --no-cache-dir --no-deps /wheels/*.whl \
 && sha256sum /wheels/*.whl > /wheels/SHA256SUMS && cat /wheels/SHA256SUMS
# Every compiled CUDA binary must carry the requested architectures.
RUN for f in $(find /opt/conda/envs/habitat-gs/lib/python3.12/site-packages/habitat_sim -name '*.so'); do \
      archs=$(/usr/local/cuda/bin/cuobjdump --list-elf "$f" 2>/dev/null | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      [ -n "$archs" ] && echo "$f: $archs"; \
    done | tee /wheels/cuda-archs.txt && grep -q sm_90 /wheels/cuda-archs.txt

# ------------------------------------------------------------------------ runtime
FROM ${CORE_IMAGE} AS core-gs
# CUDA 13 runtime for the habitat-gs bindings (libcudart.so.13); the driver comes from the host.
COPY --from=cuda /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.13* /usr/local/cuda-13/lib/
RUN echo /usr/local/cuda-13/lib > /etc/ld.so.conf.d/cuda-13.conf && ldconfig
COPY --from=gs-build /opt/conda/envs/habitat-gs /opt/conda/envs/habitat-gs
COPY --from=gs-build /wheels /opt/wheels/habitat-gs
ENV ACTIVEBENCH_ENVS_DIR=/opt/conda/envs \
    ACTIVEBENCH_GS_PYTHON=/opt/conda/envs/habitat-gs/bin/python
