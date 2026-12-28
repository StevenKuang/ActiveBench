#!/usr/bin/env bash
# Install the same ActiveGS environment and source in an image or next to an
# existing native simulator. The caller owns the new environment directory.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PREFIX=${1:?method environment}
REPO=${2:?source directory}
WHEELS=${3:?wheel directory}
R3CON_WHEELS=${4:-}
PY="$PREFIX/bin/python"
LOCKS="$HERE/locks"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
unset PYTHONPATH
ACTIVEGS_URL=${ACTIVEGS_URL:-https://github.com/dmar-bonn/active-gs.git}
ACTIVEGS_COMMIT=558121a00b2eca84d9851a609e99ebb8e26ea2d8
DGR2D_URL=${DGR2D_URL:-https://github.com/liren-jin/diff-gaussian-rasterization_2d.git}
DGR2D_COMMIT=53be5e91b2d81081ae0829d5b5c16d47b98293fb

checkout() {
    local url=$1 commit=$2 dest=$3
    if [ ! -e "$dest" ]; then
        git clone -q "$url" "$dest"
        git -C "$dest" checkout -q --detach "$commit"
    fi
    if [ "$(git -C "$dest" rev-parse HEAD)" != "$commit" ]; then
        echo "Expected $commit at $dest. Kept the existing checkout." >&2
        exit 1
    fi
}

(cd "$LOCKS" && sha256sum -c SHA256SUMS)
if [ ! -x "$PY" ]; then
    manager=$(command -v micromamba || command -v conda || true)
    if [ -z "$manager" ]; then
        echo "ActiveGS needs micromamba or conda to create its isolated environment." >&2
        exit 1
    fi
    "$manager" create -y -p "$PREFIX" --file "$LOCKS/activegs-conda-explicit.txt"
fi
"$PY" -c "import sys; assert sys.version.startswith('3.9.19'), sys.version"
"$PY" -m pip install --no-cache-dir --no-deps --no-build-isolation --require-hashes \
    --index-url https://pypi.org/simple -r "$LOCKS/activegs-pip.hashes.txt"
"$PY" -c "import torch; assert torch.__version__ == '2.8.0+cu128' and torch.version.cuda == '12.8', torch.__version__"
checkout "$ACTIVEGS_URL" "$ACTIVEGS_COMMIT" "$REPO"
test -f "$REPO/config/mapper/incremental.yaml"
test -f "$REPO/config/planner/confidence.yaml"

mkdir -p "$WHEELS"
if [ -n "$R3CON_WHEELS" ]; then
    # In the image graph R3CON already compiled the same extension.
    # R3CON wrote absolute /wheels paths before the Docker COPY relocated them.
    (cd "$R3CON_WHEELS" && grep diff_gaussian_rasterization_2d SHA256SUMS \
        | sed 's@/wheels/@./@g' | sha256sum -c -)
    grep -q "$DGR2D_COMMIT" "$R3CON_WHEELS/SOURCES.txt"
    cp "$R3CON_WHEELS"/diff_gaussian_rasterization_2d-*.whl "$WHEELS/"
else
    # A native install needs just the shared rasterizer, not the R3CON planner.
    # Build in a private copy. The pinned upstream tracks a prebuilt CPython .so.
    build=$(mktemp -d)
    trap 'rm -rf -- "$build"' EXIT
    checkout "$DGR2D_URL" "$DGR2D_COMMIT" "$build/src"
    rm -f "$build/src/diff_gaussian_rasterization_2d/_C.cpython-39-x86_64-linux-gnu.so"
    test -f "$build/src/third_party/glm/glm/glm.hpp"
    if find "$build/src" \( -name '*.so' -o -name '*.o' \) | grep -q .; then
        echo "Unexpected binary in rasterizer source" >&2
        exit 1
    fi
    # The explicit conda lock includes nvcc, headers and the CUDA 12.8 runtime.
    export CUDA_HOME="$PREFIX" PATH="$PREFIX/bin:$PATH" CC=gcc-13 CXX=g++-13
    export MAX_JOBS="${BUILD_JOBS:-4}" TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0+PTX"
    export NVCC_PREPEND_FLAGS="--pre-include cstdint --pre-include cfloat"
    export CXXFLAGS="-include cstdint -include cfloat"
    nvcc --version | grep 'release 12.8'
    "$PY" -m pip wheel --no-build-isolation --no-deps --no-cache-dir "$build/src" -w "$WHEELS"
fi
"$PY" -m pip install --no-cache-dir --no-deps "$WHEELS"/diff_gaussian_rasterization_2d-*.whl
"$PY" -c 'import torch, torchvision, torchmetrics, open3d, cv2, diff_gaussian_rasterization_2d._C'
printf 'diff_gaussian_rasterization_2d %s\n' "$DGR2D_COMMIT" > "$WHEELS/SOURCES.txt"
(cd "$WHEELS" && sha256sum ./*.whl > SHA256SUMS)
