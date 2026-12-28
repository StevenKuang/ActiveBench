#!/bin/bash
# Prove the container route on this machine in one go: build, fetch one scene, check the renderer, fly a
# 60 s trial of the random walk, score it. Run it from a checkout, on a GPU that does nothing else.
#
#   bash docker/test_container.sh [--full] [--paper]
#
#   (default)  the core image and the mesh scene apartment_1: about 85 MB of downloads
#   --full     also the gs and bench images, the Gaussian scene interior_0007 (350 MB), the evaluator's
#              weights (244 MB), a 60 s trial flight in the Gaussian scene and an import check of the evaluator
#   --paper    also one cell of the paper's protocol in the bench image: the evaluation package for apartment_1
#              (300 MB; needs HF_TOKEN of an account that accepted its terms), the frozen plan compared with the
#              paper's, the 300 s flight of the random walk at D0, the common reconstruction and the scores.
#              Implies --full.
#
# It uses the directories of docker/activebench.sh (./data, ./work, ./runs or ACTIVEBENCH_*_DIR) and writes
# RUNS/container-test-TIME/test.log (everything) and summary.txt (step, result, seconds, sizes). It stops at
# the first step that fails and names it. Nothing it prints or writes contains HF_TOKEN.
set -uo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
AB="$HERE/activebench.sh"
ENGINE=${ACTIVEBENCH_ENGINE:-docker}
FULL=0; PAPER=0
for argument in "$@"; do
  case "$argument" in
    --full) FULL=1 ;;
    --paper) PAPER=1; FULL=1 ;;
    -h|--help) sed -n '2,17p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option $argument" >&2; exit 2 ;;
  esac
done
DATA=${ACTIVEBENCH_DATA_DIR:-$ROOT/data}
OUT=${ACTIVEBENCH_OUT_DIR:-$ROOT/runs}
STAMP=$(date +%Y%m%d-%H%M%S)
NAME=container-test-$STAMP
TEST="$OUT/$NAME"
mkdir -p "$TEST" "$DATA"
LOG="$TEST/test.log"; SUMMARY="$TEST/summary.txt"
if [ "$PAPER" = 1 ] && [ -z "${HF_TOKEN:-}" ]; then
  echo "--paper needs HF_TOKEN: accept the terms on the dataset's page, create a token of type Read, export HF_TOKEN" >&2
  exit 2
fi
{
  echo "container test $STAMP: engine $ENGINE, full=$FULL, paper=$PAPER"
  echo "checkout: $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout')"
  uname -srm
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "nvidia-smi not found"
} | tee "$SUMMARY" | tee -a "$LOG"

size_of() {   # image size in GB, or the size of a directory
  if [ -d "$1" ]; then du -sh "$1" 2>/dev/null | cut -f1
  else "$ENGINE" image inspect "$1" --format '{{.Size}}' 2>/dev/null | awk '{printf "%.1f GB", $1 / 1e9}'
  fi
}

step() {   # step "title" [size-of] -- command...
  local title=$1 measure="" started status seconds note=""
  shift
  if [ "$1" != -- ]; then measure=$1; shift; fi
  shift
  echo | tee -a "$LOG"
  echo "=== $title" | tee -a "$LOG"
  started=$(date +%s)
  "$@" >> "$LOG" 2>&1
  status=$?
  seconds=$(( $(date +%s) - started ))
  if [ -n "$measure" ]; then note="  [$measure: $(size_of "$measure")]"; fi
  if [ $status -eq 0 ]; then
    printf '%-58s ok      %5d s%s\n' "$title" "$seconds" "$note" | tee -a "$SUMMARY"
  else
    printf '%-58s FAILED  %5d s (exit %d)\n' "$title" "$seconds" "$status" | tee -a "$SUMMARY"
    echo "last lines of the log:"; tail -25 "$LOG"
    echo
    echo "stopped at: $title. Full log: $LOG   Summary: $SUMMARY"
    echo "docs/DEPLOYMENT.md, section 'Troubleshooting', lists the usual causes."
    exit 1
  fi
}

flight_facts() {   # the flight's own record: seconds flown, frames, path
  "$AB" python -c "
import json, sys
manifest = json.load(open(sys.argv[1] + '/manifest.json'))
clock = manifest['clock']
frames = (manifest.get('reconstruction') or {}).get('num_frames', manifest.get('num_captures'))
print('flight record: %.1f s of scene time, %s frames, %.1f m path' % (clock['final_sim_time'], frames, clock['path_length_m']))
assert clock['final_sim_time'] >= float(sys.argv[2]) - 1.0, 'the flight ended before its budget'
" "$1" "$2"
}

cd "$ROOT" || exit 1
step "host check" -- "$AB" check
step "build the core image" activebench-core -- "$AB" build core
export ACTIVEBENCH_IMAGE=${ACTIVEBENCH_IMAGE_PREFIX:-}activebench-core
[ "$ENGINE" = podman ] && export ACTIVEBENCH_IMAGE=${ACTIVEBENCH_IMAGE_PREFIX:-localhost/}activebench-core
step "fetch the scene apartment_1" "$DATA" -- "$AB" fetch --scenes apartment_1
step "renderer check (hardware EGL, render rate)" -- "$AB" python docker/smoke_core.py
step "60 s trial flight, random walk, apartment_1 D0" -- \
    "$AB" fly apartment_1 d0 random-public-v1 --seconds 60 --out "/out/$NAME/mesh-flight"
step "the flight's record" -- flight_facts "/out/$NAME/mesh-flight" 60
step "coverage of the flight" "$TEST/mesh-flight" -- "$AB" python -m activebench coverage \
    --scene-config scenes/apartment_1/episodes/apartment_1__d0__s0.yaml \
    --samples "/out/$NAME/apartment_1_surface.npz" "/out/$NAME/mesh-flight"
grep -A3 '^episode ' "$LOG" | tail -4 | tee -a "$SUMMARY"

if [ "$FULL" = 1 ]; then
  step "build the gs image" activebench-gs -- "$AB" build gs
  step "build the bench image" activebench -- "$AB" build bench
  export ACTIVEBENCH_IMAGE=${ACTIVEBENCH_IMAGE_PREFIX:-}activebench
  [ "$ENGINE" = podman ] && export ACTIVEBENCH_IMAGE=${ACTIVEBENCH_IMAGE_PREFIX:-localhost/}activebench
  step "fetch the scene interior_0007 and the evaluator's weights" "$DATA" -- \
      "$AB" fetch --scenes interior_0007 --weights evaluator
  step "60 s trial flight, random walk, interior_0007 D0" -- \
      "$AB" fly interior_0007 d0 random-public-v1 --seconds 60 --out "/out/$NAME/gaussian-flight"
  step "the flight's record" -- flight_facts "/out/$NAME/gaussian-flight" 60
  step "evaluator environment sees the GPU" -- "$AB" run /opt/conda/envs/bencheval/bin/python -c \
      "import torch, gsplat, lpips; assert torch.cuda.is_available(); print('torch', torch.__version__, 'gsplat', gsplat.__version__, torch.cuda.get_device_name(0))"
fi

if [ "$PAPER" = 1 ]; then
  export ACTIVEBENCH_PAPER_ROOTS=/work/roots-$NAME
  step "evaluation package for apartment_1" -- "$AB" paper install apartment_1
  step "freeze one cell and compare the plan with the paper's" -- "$AB" paper freeze apartment_1 d0 random-public-v1
  step "fly the cell (300 s)" -- "$AB" paper fly apartment_1 d0
  step "common reconstruction and scores" -- "$AB" paper score apartment_1 d0
  "$AB" paper table apartment_1 d0 2>> "$LOG" | tee -a "$SUMMARY"
  echo "the paper: random walk in apartment_1, mean of the four levels and three flights each: PSNR 19.42 +- 0.19 dB, coverage 57.8 +- 1.8 %" | tee -a "$SUMMARY"
fi

echo | tee -a "$SUMMARY"
echo "all steps passed. Summary: $SUMMARY   Log: $LOG" | tee -a "$SUMMARY"
