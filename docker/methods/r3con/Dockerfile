# R3CON baseline image: the released R3CON with its panorama planner (registry entry
# `r3con-pano-native-loop-v1`, environment `r3con`).
#
#   podman build -f docker/methods/r3con/Dockerfile --target method \
#       --build-arg BASE_IMAGE=localhost/activebench-gs:latest -t activebench-r3con .
#
# Build context: the repository root (like docker/Dockerfile.gs).
# Method env:    /opt/conda/envs/r3con (CPython 3.9.19, torch 2.8.0+cu128) from the locks in
#                docker/methods/r3con/locks/ (repo locks + two declared exclusions, README.md).
# Method source: upstream jkff00/R3CON d980adc + patches/0001 (== scripts/dependencies/R3CON.patch),
#                committed with git am under a neutral identity: HEAD is a1b38bd1, and its tree
#                e9f2897f is the tree of the reference checkout's commit c3f5778 (the build tests
#                both). .git is kept so runtime provenance (capture_repository) records the commit.
#                R3CON_REPO points activebench at this checkout.
# Rebuilt:       diff_gauss (R3CON envs/360-dn-diff-gaussian-rasterization + glm 6f14f479) and
#                diff_gaussian_rasterization_2d (liren-jin 53be5e91) for sm_75/80/86/89/90/120 +
#                PTX(120) with nvcc 12.8.93 (CUDA major = torch's cu12). New binaries: their
#                sha256 differs from the reference env's builds.
# Weights:       not baked. torchvision AlexNet (LPIPS backbone, constructed on CUDA at import of
#                R3CON mapping/utils.py) is read from TORCH_HOME=/data/methods/r3con/torch.

ARG BASE_IMAGE=localhost/activebench-gs:latest
ARG CUDA_IMAGE=docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/2.3.3

FROM ${CUDA_IMAGE} AS cuda

# ---------------------------------------------------------------------- build stage
FROM ${BASE_IMAGE} AS build
ARG MICROMAMBA_URL
ARG R3CON_URL=https://github.com/jkff00/R3CON.git
ARG R3CON_BASE_COMMIT=d980adcbd4a00c32942e4e1fbfa3c0a1857435a7
ARG R3CON_PATCHED_COMMIT=a1b38bd18fe44c594ce12e933330d02dd0d5fe05
ARG R3CON_PATCHED_TREE=e9f2897faff6c24842892b561656c9ca4b295996
ARG GLM_URL=https://github.com/g-truc/glm.git
ARG GLM_COMMIT=6f14f4792a0cde5d0cf2c910506724d61cb95834
ARG DGR2D_URL=https://github.com/liren-jin/diff-gaussian-rasterization_2d.git
ARG DGR2D_COMMIT=53be5e91b2d81081ae0829d5b5c16d47b98293fb
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0+PTX"
ARG BUILD_JOBS=16
ENV DEBIAN_FRONTEND=noninteractive
# CUDA 12.8 toolkit (nvcc 12.8.93, the reference build's nvcc version) only in this stage.
COPY --from=cuda /usr/local/cuda-12.8 /usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc-13 g++-13 ninja-build git bzip2 ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "${MICROMAMBA_URL}" | tar -xj -C /usr/local bin/micromamba \
 && /usr/local/bin/micromamba --version \
 && /usr/local/cuda/bin/nvcc --version | grep -q 'release 12.8'

COPY docker/methods/r3con/locks /deps
COPY docker/methods/r3con/patches /patches
RUN cd /deps && sha256sum -c SHA256SUMS

# Conda layer: the reference explicit list (md5-checked) minus the 3 aihabitat packages
# (habitat-sim and its two metapackages); the method process never imports habitat_sim
# (the adapter supplies the simulator interface of R3CON's loop itself).
RUN micromamba create -y -p /opt/conda/envs/r3con --file /deps/r3con-conda-explicit.container.txt \
 && micromamba clean -afy \
 && /opt/conda/envs/r3con/bin/python -c "import sys; assert sys.version.startswith('3.9.19'), sys.version" \
 && test ! -e /opt/conda/envs/r3con/lib/python3.9/site-packages/habitat_sim

# Pip layer: exactly the pip-installed distributions of the reference env, minus the two
# local rasterizer builds and the editable install of this repository (activebench is on PYTHONPATH),
# hash-checked from PyPI. --no-build-isolation: the single sdist (antlr4-python3-runtime,
# pure Python) builds with the env's locked setuptools/wheel, not unpinned build deps.
RUN /opt/conda/envs/r3con/bin/python -m pip install --no-cache-dir --no-deps \
      --no-build-isolation --require-hashes --index-url https://pypi.org/simple \
      -r /deps/r3con-pip.hashes.txt \
 && /opt/conda/envs/r3con/bin/python -c "import torch, PIL; assert torch.__version__ == '2.8.0+cu128', torch.__version__; assert torch.version.cuda == '12.8'; assert PIL.__version__ == '11.3.0', PIL.__version__"

# R3CON upstream source + the one patch, committed under a fixed neutral identity and date so that
# every build gets the same commit; the tree test shows the code is that of the reference checkout.
RUN git clone "${R3CON_URL}" /opt/methods/R3CON \
 && git -C /opt/methods/R3CON checkout --detach "${R3CON_BASE_COMMIT}" \
 && GIT_COMMITTER_NAME=ActiveBench GIT_COMMITTER_EMAIL=build@localhost \
    GIT_COMMITTER_DATE="1791628480 +0200" \
    git -C /opt/methods/R3CON -c user.name=ActiveBench -c user.email=build@localhost \
      am --committer-date-is-author-date --keep-cr /patches/*.patch \
 && test "$(git -C /opt/methods/R3CON rev-parse HEAD)" = "${R3CON_PATCHED_COMMIT}" \
 && test "$(git -C /opt/methods/R3CON rev-parse 'HEAD^{tree}')" = "${R3CON_PATCHED_TREE}" \
 && test "$(git -C /opt/methods/R3CON rev-parse HEAD~1)" = "${R3CON_BASE_COMMIT}" \
 && test -z "$(git -C /opt/methods/R3CON status --porcelain)" \
 && test -f /opt/methods/R3CON/config/mapper/incremental.yaml \
 && test -f /opt/methods/R3CON/config/planner/confidence_pano.yaml \
 && grep -q 'selected NBV candidate is unreachable' /opt/methods/R3CON/planning/plan_base.py

# Rasterizer sources. diff_gauss is built from a COPY of the R3CON subtree so the method
# tree stays a clean checkout; upstream tracks a prebuilt build/ (cp39 _C.so, .o, ninja
# logs) and diff_gauss.egg-info, which are removed so nothing stale is reused.
RUN git init -q /src/glm \
 && git -C /src/glm fetch -q --depth 1 "${GLM_URL}" "${GLM_COMMIT}" \
 && git -C /src/glm checkout -q --detach FETCH_HEAD \
 && test "$(git -C /src/glm rev-parse HEAD)" = "${GLM_COMMIT}" \
 && cp -a /opt/methods/R3CON/envs/360-dn-diff-gaussian-rasterization /src/diff_gauss \
 && rm -rf /src/diff_gauss/build /src/diff_gauss/diff_gauss.egg-info \
 && mkdir -p /src/diff_gauss/third_party/glm \
 && cp -a /src/glm/glm /src/glm/copying.txt /src/diff_gauss/third_party/glm/ \
 && test -f /src/diff_gauss/third_party/glm/glm/glm.hpp \
 && git clone "${DGR2D_URL}" /src/dgr2d \
 && git -C /src/dgr2d checkout --detach "${DGR2D_COMMIT}" \
 && test "$(git -C /src/dgr2d rev-parse HEAD)" = "${DGR2D_COMMIT}" \
 && test -f /src/dgr2d/third_party/glm/glm/glm.hpp \
 && rm -rf /src/dgr2d/diff_gaussian_rasterization_2d/_C.cpython-39-x86_64-linux-gnu.so \
           /src/dgr2d/diff_gaussian_rasterization_2d/__pycache__ \
 && ! find /src/diff_gauss /src/dgr2d -name '*.so' -o -name '*.o' | grep -q .
# (53be5e91 tracks a prebuilt cp39 _C.so inside the package directory; the reference env's
#  build differs from it, so it is deleted rather than risk packaging it.)
# Build both extensions. The sources use uint32_t/FLT_MAX without <cstdint>/<cfloat>;
# GCC 13 needs the same pre-includes the reference build used. cicc sporadically emits bad
# PTX on the reference machine, hence up to 3 attempts (scripts/envs/common.sh build_ext).
RUN export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:${PATH} \
           CC=gcc-13 CXX=g++-13 \
           TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS="${BUILD_JOBS}" \
           NVCC_PREPEND_FLAGS="--pre-include cstdint --pre-include cfloat" \
           CXXFLAGS="-include cstdint -include cfloat" \
 && for src in /src/diff_gauss /src/dgr2d; do \
      ok=0; for i in 1 2 3; do \
        /opt/conda/envs/r3con/bin/python -m pip wheel --no-cache-dir --no-build-isolation --no-deps \
          "$src" -w /wheels && { ok=1; break; }; \
        echo "build attempt $i for $src failed; retrying"; rm -rf "$src/build"; \
      done; [ "$ok" = 1 ] || { echo "FAILED to build $src" >&2; exit 1; }; \
    done \
 && /opt/conda/envs/r3con/bin/python -m pip install --no-cache-dir --no-deps \
      /wheels/diff_gauss-1.0.10.0-*.whl /wheels/diff_gaussian_rasterization_2d-0.0.0-*.whl \
 && sha256sum /wheels/*.whl > /wheels/SHA256SUMS && cat /wheels/SHA256SUMS

# Every CUDA binary built here must carry SASS for all requested archs (sm_90 = H200)
# and PTX for compute_120.
RUN set -e; n=0; SP=/opt/conda/envs/r3con/lib/python3.9/site-packages; \
    for f in $(find $SP/diff_gauss $SP/diff_gaussian_rasterization_2d -name '*.so'); do \
      n=$((n+1)); \
      elf=$(/usr/local/cuda/bin/cuobjdump --list-elf "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      ptx=$(/usr/local/cuda/bin/cuobjdump --list-ptx "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      echo "$f: elf=[$elf] ptx=[$ptx]" | tee -a /wheels/cuda-archs.txt; \
      for a in sm_75 sm_80 sm_86 sm_89 sm_90 sm_120; do echo " $elf " | grep -q " $a " || { echo "missing $a in $f"; exit 1; }; done; \
      echo " $ptx " | grep -q " sm_120 " || { echo "missing PTX sm_120 in $f"; exit 1; }; \
    done; [ "$n" = 2 ] || { echo "expected 2 extension .so files, found $n"; exit 1; }
# Record the resulting env and source pins (image receipt / README comparison).
RUN /opt/conda/envs/r3con/bin/python -m pip list --format=freeze > /wheels/pip-freeze.txt \
 && /opt/conda/envs/r3con/bin/python -c "import glob, json; recs = [json.load(open(p)) for p in glob.glob('/opt/conda/envs/r3con/conda-meta/*.json')]; print('@EXPLICIT'); [print(r['url'] + '#' + r['md5']) for r in sorted(recs, key=lambda r: r['name'])]" > /wheels/conda-explicit.txt \
 && printf 'R3CON %s (base %s)\nglm %s\ndiff-gaussian-rasterization_2d %s\nTORCH_CUDA_ARCH_LIST %s\n' \
      "$(git -C /opt/methods/R3CON rev-parse HEAD)" "${R3CON_BASE_COMMIT}" "${GLM_COMMIT}" \
      "${DGR2D_COMMIT}" "${TORCH_CUDA_ARCH_LIST}" > /wheels/SOURCES.txt \
 && /usr/local/cuda/bin/nvcc --version | tail -2 >> /wheels/SOURCES.txt \
 && gcc-13 --version | head -1 >> /wheels/SOURCES.txt \
 && sha256sum /wheels/pip-freeze.txt /wheels/conda-explicit.txt /wheels/SOURCES.txt

# ------------------------------------------------------------------------ runtime
FROM ${BASE_IMAGE} AS method
# Runtime libraries resolved outside the env by open3d 0.17 (and its bundled libGL),
# opencv-headless and torch (reference-env ldd, inventory NOTES.md). git: provenance.
RUN apt-get update && apt-get install -y --no-install-recommends \
      git libgomp1 libgl1 libglx0 libopengl0 libglvnd0 libegl1 libx11-6 libxcb1 libxau6 \
      libxdmcp6 libxext6 libxfixes3 libxxf86vm1 libx11-xcb1 libxcb-glx0 libxcb-dri2-0 \
      libxcb-shm0 libdrm2 libexpat1 libudev1 libbsd0 libmd0 libcap2 zlib1g libstdc++6 libgcc-s1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/conda/envs/r3con /opt/conda/envs/r3con
COPY --from=build /opt/methods/R3CON /opt/methods/R3CON
COPY --from=build /wheels /opt/wheels/r3con
# The method directory (smoke.sh, locks, weights.json) may postdate the core image's COPY.
COPY docker/methods/r3con /opt/activebench/docker/methods/r3con
# Containers run as the submitting user, not the image owner: allow git provenance reads.
RUN git config --system --add safe.directory /opt/methods/R3CON \
 && chmod 0755 /opt/activebench/docker/methods/r3con/smoke.sh
ENV ACTIVEBENCH_ENVS_DIR=/opt/conda/envs \
    R3CON_REPO=/opt/methods/R3CON \
    TORCH_HOME=/data/methods/r3con/torch
# Build-time import check without a GPU (CUDA kernels and LPIPS-on-cuda run in smoke.sh).
RUN CUDA_VISIBLE_DEVICES= /opt/conda/envs/r3con/bin/python -B -c "import torch, torchvision, torchmetrics, diff_gauss, diff_gaussian_rasterization_2d, open3d, cv2, omegaconf, einops, jaxtyping, imgviz, trimesh, scipy, PIL; import diff_gauss._C, diff_gaussian_rasterization_2d._C; print('r3con env ok', torch.__version__, open3d.__version__, cv2.__version__)" \
 && cd /tmp && CUDA_VISIBLE_DEVICES= PYTHONPATH=/opt/activebench/src /opt/conda/envs/r3con/bin/python -B -c "import sys, activebench.realtime_rpc, activebench.embodiment_receivers; from activebench.registry import build_agent; a = build_agent('r3con-pano-native-loop-v1', {'scene_bbox': [[-3.0, -1.0, -3.0], [3.0, 2.0, 3.0]]}, allow_streaming=True, factory_input_policy='realtime_factory_inputs_v1'); assert str(a.repo_root) == '/opt/methods/R3CON', a.repo_root; assert a.info().conda_env == 'r3con' and a.planner_config == 'confidence_pano', a.info(); assert 'habitat_sim' not in sys.modules; print('activebench worker construction ok', a.repo_root)"
