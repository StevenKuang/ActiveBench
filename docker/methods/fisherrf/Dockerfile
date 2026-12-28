# FisherRF baseline image (registry entry `fisherrf-public-api-v1`, conda env `fisherrf`),
# layered on the ActiveBench GS platform image. Build from the repository root:
#
#   podman build -f docker/methods/fisherrf/Dockerfile \
#       --build-arg BASE_IMAGE=localhost/activebench-gs:<rev> -t activebench-fisherrf .
#
# Pinned: upstream JiangWenPL/FisherRF b7473281 with its recorded submodules (vanilla
# graphdeco diff-gaussian-rasterization 59f5f77e + glm 5c46b9c0, Inria simple-knn 44f76429,
# in-tree Hessian rasterizer diff/ = modified_diff_gaussian_rasterization + glm 4eb3fe1d).
# No local patch: the reference checkout is byte-identical to that upstream tree.
# Env: locks/fisherrf-conda-explicit.txt (Python 3.10.20, conda-forge) +
# locks/fisherrf-pip.txt (torch 2.8.0+cu128, numpy 2.2.6), identical to scripts/dependencies/.
# The three CUDA extensions are rebuilt from source with CUDA 12.8.1 nvcc for
# TORCH_CUDA_ARCH_LIST below. They are new binaries, not the reference machine's.
# FisherRF uses no weights or caches (weights.json is empty).

ARG BASE_IMAGE=localhost/activebench-gs:latest
ARG CUDA_IMAGE=docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/2.3.3

FROM ${CUDA_IMAGE} AS cuda

# --------------------------------------------------------------------------- build
FROM ${BASE_IMAGE} AS build
ARG MICROMAMBA_URL
ARG FISHERRF_URL=https://github.com/JiangWenPL/FisherRF
ARG FISHERRF_COMMIT=b74732812b295189f230a192418375f56cec3bd6
# torch 2.8.0+cu128 / nvcc 12.8 compile every requested arch; +PTX JIT-covers newer GPUs.
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0+PTX"
ARG REQUIRED_SASS="sm_75 sm_80 sm_86 sm_89 sm_90 sm_120"
ARG BUILD_JOBS=16
COPY --from=cuda /usr/local/cuda /usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential gcc-13 g++-13 bzip2 ninja-build \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "${MICROMAMBA_URL}" | tar -xj -C /usr/local bin/micromamba

# Method env from the locks. The conda list carries its own CUDA 12.8 nvcc and gcc 14
# (the reference build toolchain); they stay in the env as locked but are not used here.
COPY docker/methods/fisherrf/locks/fisherrf-conda-explicit.txt docker/methods/fisherrf/locks/fisherrf-pip.txt /deps/
RUN micromamba create -y -p /opt/conda/envs/fisherrf --file /deps/fisherrf-conda-explicit.txt \
 && micromamba clean -afy
RUN /opt/conda/envs/fisherrf/bin/python -m pip install --no-cache-dir --no-deps --only-binary=:all: \
      --extra-index-url https://download.pytorch.org/whl/cu128 -r /deps/fisherrf-pip.txt \
 && /opt/conda/envs/fisherrf/bin/python -c "import torch, numpy; assert torch.__version__ == '2.8.0+cu128', torch.__version__; assert torch.version.cuda == '12.8', torch.version.cuda; assert numpy.__version__ == '2.2.6'; print(torch.__version__, torch.version.cuda)"

# Upstream source at the pinned commit and gitlinks (simple-knn comes from gitlab.inria.fr).
WORKDIR /src
RUN git clone "${FISHERRF_URL}" FisherRF \
 && git -C FisherRF checkout --detach "${FISHERRF_COMMIT}" \
 && git -C FisherRF submodule update --init --recursive \
 && git -C FisherRF submodule status --recursive | tee /src/submodules.txt \
 && ! grep -q '^[-+U]' /src/submodules.txt \
 && grep -Eq '^ 4eb3fe1d7d8fd407cc7ccfa801a0311bb7dd281c diff/third_party/glm( |$)' /src/submodules.txt \
 && grep -Eq '^ 59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d submodules/diff-gaussian-rasterization( |$)' /src/submodules.txt \
 && grep -Eq '^ 5c46b9c07008ae65cb81ab79cd677ecc1934b903 submodules/diff-gaussian-rasterization/third_party/glm( |$)' /src/submodules.txt \
 && grep -Eq '^ 44f764299fa305faf6ec5ebd99939e0508331503 submodules/simple-knn( |$)' /src/submodules.txt
# Runtime copy of the source tree, taken before any build. Keep .git: every realtime cell
# records `git rev-parse HEAD` / `git status` of FISHERRF_REPO (environment_snapshot).
RUN mkdir -p /opt/methods \
 && cp -a /src/FisherRF /opt/methods/FisherRF \
 && test -z "$(git -C /opt/methods/FisherRF status --porcelain=v1 --untracked-files=normal)"

# CUDA extensions: vanilla rasterizer, simple-knn, and FisherRF's Hessian rasterizer (diff/).
# torch's BuildExtension needs torch at build time, hence --no-build-isolation. The
# pre-includes are the reference workaround for <cstdint>/<cfloat> under gcc >= 13; cicc
# sporadically emits bad PTX, so each build is retried up to three times.
ENV CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH} \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    MAX_JOBS=${BUILD_JOBS} \
    CC=gcc-13 CXX=g++-13 \
    NVCC_PREPEND_FLAGS="--pre-include cstdint --pre-include cfloat" \
    CXXFLAGS="-include cstdint -include cfloat"
RUN nvcc --version && gcc-13 --version | head -1 \
 && for s in submodules/diff-gaussian-rasterization submodules/simple-knn diff; do \
      ok=0; \
      for i in 1 2 3; do \
        if /opt/conda/envs/fisherrf/bin/python -m pip wheel --no-cache-dir --no-build-isolation --no-deps \
             "/src/FisherRF/$s" -w /wheels; then ok=1; break; fi; \
        echo "build attempt $i for $s failed; retrying"; rm -rf "/src/FisherRF/$s/build"; \
      done; \
      [ "$ok" = 1 ] || { echo "FAILED to build $s" >&2; exit 1; }; \
    done \
 && ls -l /wheels \
 && [ "$(ls /wheels/*.whl | wc -l)" = 3 ] \
 && /opt/conda/envs/fisherrf/bin/python -m pip install --no-cache-dir --no-deps /wheels/*.whl \
 && /opt/conda/envs/fisherrf/bin/python -m pip check
# Every compiled extension must carry SASS for each requested arch (sm_90 = H100/H200) and
# compute_120 PTX.
RUN SP=/opt/conda/envs/fisherrf/lib/python3.10/site-packages; n=0; \
    for f in $SP/diff_gaussian_rasterization/_C*.so $SP/modified_diff_gaussian_rasterization/_C*.so \
             $SP/simple_knn/_C*.so; do \
      [ -f "$f" ] || { echo "missing extension $f" >&2; exit 1; }; \
      elf=" $(cuobjdump --list-elf "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ')"; \
      ptx=" $(cuobjdump --list-ptx "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ')"; \
      echo "$f: sass=[$elf] ptx=[$ptx]" | tee -a /wheels/cuda-archs.txt; \
      for a in ${REQUIRED_SASS}; do \
        case "$elf" in *" $a "*) ;; *) echo "$f lacks $a" >&2; exit 1;; esac; \
      done; \
      case "$ptx" in *" sm_120 "*) ;; *) echo "$f lacks compute_120 PTX" >&2; exit 1;; esac; \
      n=$((n + 1)); \
    done; \
    [ "$n" = 3 ] && grep -q sm_90 /wheels/cuda-archs.txt
COPY docker/methods/fisherrf/provenance.py /deps/provenance.py
RUN /opt/conda/envs/fisherrf/bin/python /deps/provenance.py /src/FisherRF /wheels \
      /opt/conda/envs/fisherrf/lib/python3.10/site-packages /wheels/ACTIVEBENCH_SOURCE.json \
 && sha256sum /wheels/*.whl > /wheels/SHA256SUMS && cat /wheels/SHA256SUMS

# ------------------------------------------------------------------------ runtime
FROM ${BASE_IMAGE} AS method
ARG RUN_BUILD_SMOKE=1
COPY --from=build /opt/conda/envs/fisherrf /opt/conda/envs/fisherrf
COPY --from=build /opt/methods/FisherRF /opt/methods/FisherRF
COPY --from=build /wheels /opt/wheels/fisherrf
COPY docker/methods/fisherrf /opt/activebench/docker/methods/fisherrf
# activebench.runtime.external_repo("FisherRF") reads FISHERRF_REPO; conda_python("fisherrf")
# resolves ${ACTIVEBENCH_ENVS_DIR}/fisherrf/bin/python.
ENV FISHERRF_REPO=/opt/methods/FisherRF \
    ACTIVEBENCH_ENVS_DIR=/opt/conda/envs
# Provenance probes run git as the job user, who does not own the image files.
RUN git config --system --add safe.directory '*' \
 && test -z "$(git -C /opt/methods/FisherRF status --porcelain=v1 --untracked-files=normal)"
LABEL org.activebench.method="fisherrf-public-api-v1" \
      org.activebench.environment="fisherrf" \
      org.activebench.upstream="https://github.com/JiangWenPL/FisherRF@b74732812b295189f230a192418375f56cec3bd6"
# GPU-free part of the smoke test (imports, upstream modules and construction of the registry entry).
RUN if [ "${RUN_BUILD_SMOKE}" = 1 ]; then \
      FISHERRF_SMOKE_GPU=0 bash /opt/activebench/docker/methods/fisherrf/smoke.sh \
        > /opt/wheels/fisherrf/smoke-build.json \
      || { cat /opt/wheels/fisherrf/smoke-build.json; exit 1; }; \
    fi
