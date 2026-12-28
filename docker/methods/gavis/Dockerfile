# ActiveBench method image: GAVIS baseline, registry entry `gavis-public-api-v1` (environment
# `gavis`; the campaign passes single_center_extent_fallback: true, which needs the FIX1 patch).
# Adds the `gavis` conda env and the upstream GAVIS source to the ActiveBench GS platform image.
# Build from the repository root:
#
#   podman build -f docker/methods/gavis/Dockerfile \
#       --build-arg BASE_IMAGE=localhost/activebench-gs-<rev> -t activebench-gavis .
#
# Reference machine env: the conda env `gavis` (Python 3.10.20, torch 2.8.0+cu128).
# The env is recreated from the locked conda explicit list and pip freeze in locks/
# (byte copies of scripts/dependencies/gavis-*.txt). The three CUDA extensions
# (diff_gaussian_rasterization dr_aa, gavis_rasterization, simple_knn) are rebuilt
# from their pinned commits with nvcc 12.8 (same CUDA major as torch cu128). They are new
# binaries, not the reference machine's .so files. See README.md.

ARG BASE_IMAGE=localhost/activebench-gs:latest
ARG CUDA_IMAGE=docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/2.3.3

FROM ${CUDA_IMAGE} AS cuda

# --------------------------------------------------------------------------- build
FROM ${BASE_IMAGE} AS build
ARG MICROMAMBA_URL
ARG GAVIS_COMMIT=85a7197ccc6dafd48feb6655706eb8dd9bef3eff
ARG DGR_COMMIT=9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0
ARG DGR_GLM_COMMIT=5c46b9c07008ae65cb81ab79cd677ecc1934b903
ARG GAVIS_RASTERIZER_COMMIT=9fe5f62ddc8fd9b26e206da0bbb2a912d2d2a329
ARG SIMPLE_KNN_COMMIT=a019aef2d544fb8739f977ce09e6e22a90f58e39
# torch 2.8 cu128 + nvcc 12.8 compile every listed arch (nothing dropped). sm_100 (B200) is
# not in the list and compute_120 PTX cannot JIT to it: for B200 nodes build with
# --build-arg TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX" (a new binary).
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0+PTX"
ARG BUILD_JOBS=16
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY --from=cuda /usr/local/cuda /usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ninja-build bzip2 git ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "${MICROMAMBA_URL}" | tar -xj -C /usr/local bin/micromamba
COPY docker/methods/gavis/locks /deps/locks
COPY docker/methods/gavis/patches /deps/patches
COPY docker/methods/gavis/gavis_rasterizer.py /deps/gavis_rasterizer.py

# 1. Conda layer: Python 3.10.20 plus the conda CUDA 12.8 runtime/toolchain packages the
#    reference env carries (kept for lock exactness; the extensions below use /usr/local/cuda).
RUN micromamba create -y -p /opt/conda/envs/gavis --file /deps/locks/gavis-conda-explicit.txt \
 && micromamba clean -afy \
 && /opt/conda/envs/gavis/bin/python --version

# 2. Pip layer, --no-deps from the freeze. The reference env also holds cu13 nvidia-* wheels
#    (transitive leftovers of cuda-toolkit 13.0.3). Three of them share files with their cu12
#    twins (nvidia/cudnn, nvidia/nccl, nvidia/cusparselt). On the reference machine the cu13
#    files are the ones on disk (installed later; torch loads cuDNN 9.20.0 = 92000). Install
#    them in a second pass so the image has the same bytes regardless of pip's install order.
RUN set -e; PY=/opt/conda/envs/gavis/bin/python; \
    COLLIDE='^(nvidia-cudnn-cu13|nvidia-nccl-cu13|nvidia-cusparselt-cu13)=='; \
    grep -v -E "$COLLIDE" /deps/locks/gavis-pip.txt > /tmp/pip-pass1.txt; \
    grep -E "$COLLIDE" /deps/locks/gavis-pip.txt > /tmp/pip-pass2.txt; \
    test "$(wc -l < /tmp/pip-pass2.txt)" -eq 3; \
    $PY -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu128 \
        -r /tmp/pip-pass1.txt; \
    $PY -m pip install --no-deps -r /tmp/pip-pass2.txt; \
    $PY -c "import torch; v = torch.backends.cudnn.version(); print(torch.__version__, torch.version.cuda, v); \
assert torch.__version__ == '2.8.0+cu128' and torch.version.cuda == '12.8' and v == 92000, v"

# 3. Sources at the pinned commits.
WORKDIR /src
RUN set -e; \
    git clone -b dr_aa https://github.com/graphdeco-inria/diff-gaussian-rasterization.git dgr; \
    git -C dgr checkout --detach ${DGR_COMMIT}; \
    git -C dgr submodule update --init --recursive; \
    test "$(git -C dgr rev-parse HEAD:third_party/glm)" = "${DGR_GLM_COMMIT}"; \
    test "$(git -C dgr/third_party/glm rev-parse HEAD)" = "${DGR_GLM_COMMIT}"; \
    git clone https://github.com/xsj01/gavis_rasterizer.git gavis_rasterizer; \
    git -C gavis_rasterizer checkout --detach ${GAVIS_RASTERIZER_COMMIT}; \
    test -f gavis_rasterizer/third_party/glm/glm/glm.hpp; \
    git clone https://github.com/YixunLiang/simple-knn.git simple-knn; \
    git -C simple-knn checkout --detach ${SIMPLE_KNN_COMMIT}; \
    mkdir -p /opt/methods; \
    git clone https://github.com/xsj01/gavis.git /opt/methods/gavis; \
    git -C /opt/methods/gavis checkout --detach ${GAVIS_COMMIT}; \
    for p in /deps/patches/*.patch; do git -C /opt/methods/gavis apply --whitespace=nowarn "$p"; done; \
    test "$(git -C /opt/methods/gavis status --porcelain=v1 --untracked-files=normal)" = " M gavis/train_utils.py"; \
    grep -q ACTIVEBENCH_FIX1 /opt/methods/gavis/gavis/train_utils.py

# 4. CUDA extensions. No build isolation: setup.py imports torch. The sources use uint32_t /
#    FLT_MAX without the headers newer GCC needs, hence the pre-includes (as in the
#    reference build). CC/CXX select Ubuntu's GCC 13 (also nvcc's -ccbin, which torch passes
#    from CC) instead of the conda python's sysconfig "gcc -B compiler_compat" (conda ld);
#    the sysconfig LDSHARED tail is kept, so the .so files get -rpath to the env lib, the
#    same libcudart.so.12 resolution as the reference binaries. cicc occasionally emits bad
#    PTX under parallel builds; retry up to three times.
ENV CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:${PATH}
RUN set -e; nvcc --version | grep -q 'release 12.8'; \
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS=${BUILD_JOBS} CC=gcc CXX=g++ \
           NVCC_PREPEND_FLAGS="--pre-include cstdint --pre-include cfloat" \
           CXXFLAGS="-include cstdint -include cfloat"; \
    mkdir -p /wheels; \
    for pkg in dgr gavis_rasterizer simple-knn; do \
      ok=0; \
      for attempt in 1 2 3; do \
        rm -rf /src/$pkg/build /src/$pkg/*.egg-info; \
        if /opt/conda/envs/gavis/bin/python -m pip wheel --no-build-isolation --no-deps \
             -w /wheels /src/$pkg; then ok=1; break; fi; \
        echo "build of $pkg failed (attempt $attempt)"; \
      done; \
      test $ok = 1; \
    done; \
    /opt/conda/envs/gavis/bin/python -m pip install --no-deps /wheels/*.whl; \
    SP=$(/opt/conda/envs/gavis/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'); \
    install -m 0644 /deps/gavis_rasterizer.py "$SP/gavis_rasterizer.py"; \
    sha256sum /wheels/*.whl > /wheels/SHA256SUMS; cat /wheels/SHA256SUMS

# Every compiled CUDA binary must carry sm_90 (H200) SASS.
RUN set -e; SP=/opt/conda/envs/gavis/lib/python3.10/site-packages; : > /wheels/cuda-archs.txt; \
    for f in $SP/diff_gaussian_rasterization/_C*.so $SP/gavis_rasterization/_C*.so $SP/simple_knn/_C*.so; do \
      test -f "$f"; \
      elf=$(cuobjdump --list-elf "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      ptx=$(cuobjdump --list-ptx "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      echo "$f: sass=[$elf] ptx=[$ptx] sha256=$(sha256sum "$f" | cut -c1-64)" | tee -a /wheels/cuda-archs.txt; \
      echo " $elf " | grep -q ' sm_90 ' || { echo "missing sm_90 SASS in $f"; exit 1; }; \
    done

# Import check without a GPU (no CUDA context is created), and construction of the registry entry
# as the realtime worker builds it.
RUN cd /tmp && PYTHONPATH=/opt/activebench/src:/opt/methods/gavis GAVIS_REPO=/opt/methods/gavis \
    /opt/conda/envs/gavis/bin/python -c "import torch, diff_gaussian_rasterization, gavis_rasterizer, \
simple_knn._C, nerfacc, lpips, omegaconf, plyfile, jaxtyping, scipy; \
from gavis import GAVIS; from gavis.train_utils import train_gaussian_model; import inspect; \
assert 'single_center_extent_fallback' in inspect.signature(train_gaussian_model).parameters; \
from activebench.registry import build_agent; \
a = build_agent('gavis-public-api-v1', {'scene_bbox': [[-2.0, 0.0, -1.0], [2.0, 2.5, 4.0]], 'width': 64, 'height': 48, \
'hfov': 90.0, 'single_center_extent_fallback': True}, allow_streaming=True, factory_input_policy='realtime_factory_inputs_v1'); \
assert a.selector.repo_root == '/opt/methods/gavis' and a.selector.single_center_extent_fallback, a.selector; \
print('gavis env OK')"

# ------------------------------------------------------------------------ runtime
FROM ${BASE_IMAGE} AS method
ARG GAVIS_COMMIT=85a7197ccc6dafd48feb6655706eb8dd9bef3eff
COPY --from=build /opt/conda/envs/gavis /opt/conda/envs/gavis
COPY --from=build /opt/methods/gavis /opt/methods/gavis
COPY --from=build /wheels /opt/wheels/gavis
COPY docker/methods/gavis /opt/activebench/docker/methods/gavis
# activebench records `git rev-parse HEAD` / `git status` of the method checkout as run
# provenance; the job user differs from the image owner, so mark the tree safe. Refresh the
# index once so stat changes from the copy do not show as modifications.
RUN git config --system --add safe.directory /opt/methods/gavis \
 && { git -C /opt/methods/gavis update-index -q --refresh || true; }
RUN test "$(git -C /opt/methods/gavis rev-parse HEAD)" = "${GAVIS_COMMIT}" \
 && test "$(git -C /opt/methods/gavis status --porcelain=v1 --untracked-files=normal)" = " M gavis/train_utils.py" \
 && chmod 0755 /opt/activebench/docker/methods/gavis/smoke.sh
# external_repo("gavis") reads GAVIS_REPO.
ENV GAVIS_REPO=/opt/methods/gavis
