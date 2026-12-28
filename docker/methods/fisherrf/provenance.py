"""Write the FisherRF image's source/binary provenance receipt (build stage only).

Usage: python provenance.py <git checkout> <wheel dir> <site-packages> <out.json>
Records the upstream commit and submodule gitlinks of the checkout the extensions were
built from, the applied patches (none for FisherRF), the toolchain and arch list, and the
sha256 of every wheel and installed extension module. These rebuilt binaries are new:
they are not the reference machine's (see locks/reference-extension-sha256.txt).
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

checkout, wheel_dir, site, out = (Path(arg) for arg in sys.argv[1:5])


def run(*cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


extensions = {}
for package in ("diff_gaussian_rasterization", "modified_diff_gaussian_rasterization", "simple_knn"):
    for so in sorted((site / package).glob("_C*.so")):
        extensions[str(so)] = sha256(so)

receipt = {
    "schema": "activebench_method_source_v1",
    "environment": "fisherrf",
    "upstream": run("git", "-C", str(checkout), "remote", "get-url", "origin"),
    "commit": run("git", "-C", str(checkout), "rev-parse", "HEAD"),
    "submodules": run("git", "-C", str(checkout), "submodule", "status", "--recursive").splitlines(),
    # Tracked source only: the in-tree extension builds leave untracked build/ and egg-info.
    "worktree_clean": run("git", "-C", str(checkout), "status", "--porcelain",
                          "--ignore-submodules=untracked", "--untracked-files=no") == "",
    "patches": [],
    "build": {
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "cuda_home": os.environ.get("CUDA_HOME"),
        "nvcc": run(os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc"),
                    "--version").splitlines()[-1],
        "cc": run(os.environ.get("CC", "gcc"), "--version").splitlines()[0],
        "cxx": run(os.environ.get("CXX", "g++"), "--version").splitlines()[0],
        "nvcc_prepend_flags": os.environ.get("NVCC_PREPEND_FLAGS"),
        "cxxflags": os.environ.get("CXXFLAGS"),
    },
    "wheels": {p.name: sha256(p) for p in sorted(wheel_dir.glob("*.whl"))},
    "extensions": extensions,
}
out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print(json.dumps(receipt, indent=2, sort_keys=True))
