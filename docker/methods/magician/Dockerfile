# MAGICIAN baseline image (imagined-Gaussian beam planning; registry entry
# `magician-adapter-v3`, environment `magician`).
#
#   podman build -f docker/methods/magician/Dockerfile \
#       --build-arg BASE_IMAGE=localhost/activebench-gs:<rev> --target method \
#       -t activebench-magician .
#
# Build context: the repository root. The method env is rebuilt from the locked files in
# docker/methods/magician/locks (Python 3.10.20 conda + pip; torch 2.11.0+cu130 from PyPI).
# The four CUDA extensions (RaDe-GS diff-gaussian-rasterization, simple-knn, pytorch3d,
# fused-ssim) were sm_120-only on the reference machine and are recompiled here with CUDA
# 13.0 nvcc for every listed architecture: new binaries, not bit-identical to the reference.
# Weights are NOT in the image: stage them under /data/methods/magician/ (weights.json).

ARG BASE_IMAGE=localhost/activebench-gs:latest
ARG CUDA_IMAGE=docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04

FROM ${CUDA_IMAGE} AS cuda

# --------------------------------------------------------------------------- build
FROM ${BASE_IMAGE} AS build
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/2.3.3
ARG MAGICIAN_URL=https://github.com/shiyao-li/MAGICIAN.git
ARG MAGICIAN_COMMIT=1aad178728910d0a514a7c69b09f339fa558223f
ARG RADE_GS_COMMIT=5f5cd3b0ecb329645bde45216fa826e9e85a7e1c
ARG SIMPLE_KNN_COMMIT=44f764299fa305faf6ec5ebd99939e0508331503
ARG GLM_COMMIT=5c46b9c07008ae65cb81ab79cd677ecc1934b903
ARG PYTORCH3D_URL=https://github.com/facebookresearch/pytorch3d.git
ARG PYTORCH3D_COMMIT=7f8a8a142fa1383a7895ed01dd7082105f9a81fb
ARG FUSED_SSIM_URL=https://github.com/rahul-goel/fused-ssim.git
ARG FUSED_SSIM_COMMIT=a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38
# torch 2.11.0+cu130 ships SASS for sm_75..sm_120; CUDA 13.0 nvcc compiles all of these.
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0+PTX"
# fused-ssim's setup.py ignores TORCH_CUDA_ARCH_LIST and reads CUDA_ARCHITECTURES (SASS only).
ARG FUSED_SSIM_ARCHS="75;80;86;89;90;120"
ARG BUILD_JOBS=16

COPY --from=cuda /usr/local/cuda /usr/local/cuda
# ninja comes from apt so the locked env stays unchanged (torch uses `ninja` from PATH).
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential git bzip2 curl ca-certificates ninja-build \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "${MICROMAMBA_URL}" | tar -xj -C /usr/local bin/micromamba

# ---- method environment from the locks (conda explicit list, then pip with --no-deps)
COPY docker/methods/magician/locks/ /deps/locks/
COPY docker/methods/magician/patches/ /deps/patches/
ENV MAMBA_ROOT_PREFIX=/opt/micromamba
RUN micromamba create -y -p /opt/conda/envs/magician --file /deps/locks/magician-conda-explicit.txt \
 && micromamba clean -afy
# setuptools first: iopath 0.1.10 is sdist-only and is built without isolation.
RUN /opt/conda/envs/magician/bin/python -m pip install --no-cache-dir --no-deps setuptools==81.0.0 \
 && /opt/conda/envs/magician/bin/python -m pip install --no-cache-dir --no-deps --no-build-isolation \
      -r /deps/locks/magician-pip.txt \
 && /opt/conda/envs/magician/bin/python -c "import sys, numpy, torch; \
assert sys.version.startswith('3.10.20'), sys.version; \
assert torch.__version__ == '2.11.0+cu130', torch.__version__; \
assert torch.version.cuda == '13.0', torch.version.cuda; \
assert numpy.__version__ == '2.2.5', numpy.__version__; \
print('python', sys.version.split()[0], 'torch', torch.__version__, 'numpy', numpy.__version__)"

# ---- method source: upstream at the pinned commit + the declared patch, installed at /opt/methods
RUN git clone "${MAGICIAN_URL}" /opt/methods/MAGICIAN \
 && git -C /opt/methods/MAGICIAN checkout --detach "${MAGICIAN_COMMIT}" \
 && git -C /opt/methods/MAGICIAN submodule update --init --recursive \
 && test "$(git -C /opt/methods/MAGICIAN/RaDe-GS rev-parse HEAD)" = "${RADE_GS_COMMIT}" \
 && test "$(git -C /opt/methods/MAGICIAN/RaDe-GS/submodules/simple-knn rev-parse HEAD)" = "${SIMPLE_KNN_COMMIT}" \
 && test "$(git -C /opt/methods/MAGICIAN/RaDe-GS/submodules/diff-gaussian-rasterization/third_party/glm rev-parse HEAD)" = "${GLM_COMMIT}" \
 && git -C /opt/methods/MAGICIAN apply --whitespace=nowarn /deps/patches/MAGICIAN.patch \
 && git -C /opt/methods/MAGICIAN status --porcelain=v1 \
 && git -C /opt/methods/MAGICIAN submodule status --recursive

# ---- CUDA extensions, built out of tree so the installed source stays clean
ENV CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH} \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    FORCE_CUDA=1 \
    MAX_JOBS=${BUILD_JOBS} \
    CC=gcc-13 CXX=g++-13 \
    NVCC_PREPEND_FLAGS="--pre-include cstdint --pre-include cfloat" \
    CXXFLAGS="-include cstdint -include cfloat"
WORKDIR /build
RUN cp -a /opt/methods/MAGICIAN/RaDe-GS/submodules/diff-gaussian-rasterization /build/diff-gaussian-rasterization \
 && cp -a /opt/methods/MAGICIAN/RaDe-GS/submodules/simple-knn /build/simple-knn \
 && rm -f /build/diff-gaussian-rasterization/.git /build/simple-knn/.git \
 && git clone "${PYTORCH3D_URL}" /build/pytorch3d \
 && git -C /build/pytorch3d checkout --detach "${PYTORCH3D_COMMIT}" \
 && git clone "${FUSED_SSIM_URL}" /build/fused-ssim \
 && git -C /build/fused-ssim checkout --detach "${FUSED_SSIM_COMMIT}" \
 && nvcc --version && gcc --version | head -1
RUN /opt/conda/envs/magician/bin/python -m pip wheel --no-build-isolation --no-deps --no-cache-dir \
      -w /wheels /build/diff-gaussian-rasterization \
 && /opt/conda/envs/magician/bin/python -m pip wheel --no-build-isolation --no-deps --no-cache-dir \
      -w /wheels /build/simple-knn
RUN /opt/conda/envs/magician/bin/python -m pip wheel --no-build-isolation --no-deps --no-cache-dir \
      -w /wheels /build/pytorch3d
RUN CUDA_ARCHITECTURES="${FUSED_SSIM_ARCHS}" /opt/conda/envs/magician/bin/python -m pip wheel \
      --no-build-isolation --no-deps --no-cache-dir -w /wheels /build/fused-ssim
RUN /opt/conda/envs/magician/bin/python -m pip install --no-cache-dir --no-deps /wheels/*.whl \
 && sha256sum /wheels/*.whl > /wheels/SHA256SUMS && cat /wheels/SHA256SUMS
# Every compiled CUDA extension must carry sm_90 (H200) SASS; record the full arch list.
RUN set -eu; SP=/opt/conda/envs/magician/lib/python3.10/site-packages; : > /wheels/cuda-archs.txt; \
    for f in $SP/diff_gaussian_rasterization/_C*.so $SP/simple_knn/_C*.so \
             $SP/pytorch3d/_C*.so $SP/fused_ssim_cuda*.so; do \
      test -f "$f"; \
      elf=$(cuobjdump --list-elf "$f" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      ptx=$(cuobjdump --list-ptx "$f" 2>/dev/null | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
      echo "$f: sass=[ $elf] ptx=[ $ptx]" | tee -a /wheels/cuda-archs.txt; \
      case " $elf " in *" sm_90 "*) ;; *) echo "FAIL: $f has no sm_90 SASS"; exit 1 ;; esac; \
    done; \
    test "$(wc -l < /wheels/cuda-archs.txt)" -eq 4
RUN printf '{"schema":"activebench_method_build_v1","environment":"magician","env":"/opt/conda/envs/magician",\n "magician":"%s@%s","rade_gs":"%s","simple_knn":"%s","glm":"%s",\n "pytorch3d":"%s@%s","fused_ssim":"%s@%s",\n "patch_sha256":"%s","torch_cuda_arch_list":"%s","fused_ssim_archs":"%s",\n "nvcc":"%s","gcc":"%s","tetra_nerf":"not built (not on the adapter path)"}\n' \
      "${MAGICIAN_URL}" "${MAGICIAN_COMMIT}" "${RADE_GS_COMMIT}" "${SIMPLE_KNN_COMMIT}" "${GLM_COMMIT}" \
      "${PYTORCH3D_URL}" "${PYTORCH3D_COMMIT}" "${FUSED_SSIM_URL}" "${FUSED_SSIM_COMMIT}" \
      "$(sha256sum /deps/patches/MAGICIAN.patch | cut -d' ' -f1)" "${TORCH_CUDA_ARCH_LIST}" "${FUSED_SSIM_ARCHS}" \
      "$(nvcc --version | tail -1)" "$(gcc --version | head -1)" > /wheels/BUILD.json \
 && cat /wheels/BUILD.json && /opt/conda/envs/magician/bin/python -m json.tool /wheels/BUILD.json > /dev/null

# ------------------------------------------------------------------------- runtime
FROM ${BASE_IMAGE} AS method
COPY --from=build /opt/conda/envs/magician /opt/conda/envs/magician
COPY --from=build /opt/methods/MAGICIAN /opt/methods/MAGICIAN
COPY --from=build /wheels /opt/wheels/magician
# The base image's copy of docker/ may predate this recipe; ship the current one with the image.
COPY docker/methods/magician /opt/activebench/docker/methods/magician
# Weights resolve repo-relatively (<repo>/weights/...); point each file into the data mount.
# Real directories keep `git status` clean (upstream ignores weights/ and results/).
# The adapter writes its per-frame .pt files to <repo>/results/bench_frames (no
# scratch_dir option is passed by the registry), so results/ must be writable.
RUN mkdir -p /opt/methods/MAGICIAN/weights/macarons /opt/methods/MAGICIAN/weights/resnet \
             /opt/methods/MAGICIAN/results \
 && ln -s /data/methods/magician/weights/macarons/trained_macarons.pth \
          /opt/methods/MAGICIAN/weights/macarons/trained_macarons.pth \
 && ln -s /data/methods/magician/weights/macarons/pretrained_macarons.pth \
          /opt/methods/MAGICIAN/weights/macarons/pretrained_macarons.pth \
 && ln -s /data/methods/magician/weights/resnet/depth_with_resnet_imagenet_weights.pth \
          /opt/methods/MAGICIAN/weights/resnet/depth_with_resnet_imagenet_weights.pth \
 && chmod 1777 /opt/methods/MAGICIAN/results \
 && git config --system --add safe.directory '*' \
 && test -z "$(git -C /opt/methods/MAGICIAN status --porcelain=v1 --untracked-files=normal | grep -v ' configs/test/test_in_default_scenes_config.json$')"
# activebench.runtime.external_repo("MAGICIAN") reads MAGICIAN_REPO; runtime provenance
# (environment_snapshot.capture_repository) runs git in this checkout, so .git is kept.
ENV MAGICIAN_REPO=/opt/methods/MAGICIAN
