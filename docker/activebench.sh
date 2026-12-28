#!/bin/bash
# ActiveBench in containers: one script on the host. docs/DEPLOYMENT.md walks through it step by step.
#
#   docker/activebench.sh check                    what this host has: container engine, GPU runtime, driver, disk
#   docker/activebench.sh build [TARGET...]        build images; default: core gs bench
#   docker/activebench.sh plan TARGET...           print the dependency order without contacting the engine
#   docker/activebench.sh fetch [--scenes ID...] [--weights NAME...]
#                                                  fetch scene data and weights into the data directory
#   docker/activebench.sh fly SCENE LEVEL [METHOD] [--seconds N]
#                                                  one flight, as a cell of the paper's campaign (docker/fly.sh)
#   docker/activebench.sh paper install|freeze|fly|score|table|all ...
#                                                  the paper's protocol for one group (docker/paper.sh)
#   docker/activebench.sh run COMMAND...           any command in the image
#   docker/activebench.sh python ARGS...           the simulator's Python in the image (python -m activebench ...)
#   docker/activebench.sh shell                    an interactive shell in the image
#
# Build targets
#   core      simulator for the mesh scenes, the platform, the methods without an environment       activebench-core
#   gs        core + the simulator for the Gaussian scenes (CUDA 13, NVIDIA driver 580 or newer)     activebench-gs
#   bench     gs + the common evaluator: flies and scores on all six scenes                          activebench
#   r3con activegs trace activegamer fisherrf gavis magician    one baseline on gs                   activebench-NAME
#   baselines the seven baselines of the paper's roster, in the order their builds need
#   campaign  gs + the seven baselines + the evaluator in one image (needs the seven images)     activebench-campaign
#
# Directories on the host (created when missing) and where a container sees them
#   ACTIVEBENCH_DATA_DIR  default ./data   /data   scene data and weights; read-only except during `fetch`
#   ACTIVEBENCH_WORK_DIR  default ./work   /work   the evaluation package and campaign roots
#   ACTIVEBENCH_OUT_DIR   default ./runs   /out    single flights
# Other settings
#   ACTIVEBENCH_ENGINE    docker (default) or podman
#   ACTIVEBENCH_IMAGE     image of fetch / fly / paper / run / python / shell (default: activebench when it is
#                         built, else activebench-core)
#   ACTIVEBENCH_SRC       a checkout to mount over /opt/activebench instead of the image's copy
#   BUILD_JOBS            parallel compile jobs of a build (default: the number of cores, at most 16)
#   ACTIVEBENCH_DRY_RUN   1: print the engine's commands instead of running them
#   ACTIVEBENCH_GPU       0: request no GPU for run / python / shell (a host without a GPU runtime, such as
#                         Docker Desktop: tests and tools only; fly, paper fly and paper score need the GPU)
# HF_TOKEN (the gated evaluation package) is handed to the container of `paper install` only, by name: its
# value is in no command line, no image and no output of this script; no flight sees it.
# ACTIVEBENCH_* policy variables are passed through (docker/run.sh).
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
ENGINE=${ACTIVEBENCH_ENGINE:-docker}
DRY=${ACTIVEBENCH_DRY_RUN:-0}
DATA=${ACTIVEBENCH_DATA_DIR:-$ROOT/data}
WORK=${ACTIVEBENCH_WORK_DIR:-$ROOT/work}
OUT=${ACTIVEBENCH_OUT_DIR:-$ROOT/runs}
SIM_PY=/opt/venvs/habitat-ros312/bin/python
CORES=$(nproc 2>/dev/null || echo 4)
JOBS=${BUILD_JOBS:-$(( CORES > 16 ? 16 : CORES ))}
case "$ENGINE" in
  docker) PREFIX=${ACTIVEBENCH_IMAGE_PREFIX:-} ;;
  podman) PREFIX=${ACTIVEBENCH_IMAGE_PREFIX:-localhost/} ;;
  *) echo "ACTIVEBENCH_ENGINE must be docker or podman" >&2; exit 2 ;;
esac
BASELINES="r3con activegs trace activegamer fisherrf gavis magician"

usage() { sed -n '2,37p' "${BASH_SOURCE[0]}"; }
die() { echo "$*" >&2; exit 1; }
engine() {
  if [ "$DRY" = 1 ]; then printf '%q ' "$ENGINE" "$@"; echo; else "$ENGINE" "$@"; fi
}
image() {   # image NAME -> the tag of a target
  case "$1" in bench) echo "${PREFIX}activebench" ;; *) echo "${PREFIX}activebench-$1" ;; esac
}
have_image() { [ "$DRY" = 1 ] || "$ENGINE" image inspect "$1" > /dev/null 2>&1; }
# Reuse the build graph below. Explicit 'build' still forces a rebuild of its targets.
declare -A planned=()
need_image() {
  if [ "$COMMAND" = ensure ] || [ "$COMMAND" = plan ]; then
    if [ -n "${planned[$1]:-}" ]; then return; fi
    if [ "$DRY" != 1 ] && have_image "$(image "$1")"; then return; fi
    build_target "$1"
    planned[$1]=1
    return
  fi
  have_image "$(image "$1")" || die "image $(image "$1") is not built yet: docker/activebench.sh build $1"
}

build_target() {
  local target=$1 args
  args=(build --build-arg "BUILD_JOBS=$JOBS")
  case "$target" in
    core)
      args+=(-f "$HERE/Dockerfile.core" --target core) ;;
    gs)
      need_image core
      args+=(-f "$HERE/Dockerfile.gs" --target core-gs --build-arg "CORE_IMAGE=$(image core)") ;;
    bench)
      need_image gs
      args+=(-f "$HERE/Dockerfile.campaign" --target bench --build-arg "BASE_IMAGE=$(image gs)") ;;
    r3con|activegamer|fisherrf|gavis|magician)
      need_image gs
      args+=(-f "$HERE/methods/$target/Dockerfile" --target method --build-arg "BASE_IMAGE=$(image gs)") ;;
    activegs)
      need_image gs; need_image r3con
      args+=(-f "$HERE/methods/activegs/Dockerfile" --target method --build-arg "BASE_IMAGE=$(image gs)"
             --build-arg "R3CON_IMAGE=$(image r3con)") ;;
    trace)
      need_image gs; need_image activegs
      args+=(-f "$HERE/methods/trace/Dockerfile" --target method --build-arg "BASE_IMAGE=$(image gs)"
             --build-arg "ACTIVEGS_IMAGE=$(image activegs)") ;;
    campaign)
      need_image gs
      args+=(-f "$HERE/Dockerfile.campaign" --target campaign --build-arg "BASE_IMAGE=$(image gs)")
      local name
      for name in $BASELINES; do
        need_image "$name"
        args+=(--build-arg "$(echo "$name" | tr '[:lower:]' '[:upper:]')_IMAGE=$(image "$name")")
      done ;;
    *) die "unknown build target $target (targets: core gs bench $BASELINES baselines campaign)" ;;
  esac
  if [ "$COMMAND" = plan ]; then echo "$target"; return; fi
  echo "== building $(image "$target") ($target)"
  engine "${args[@]}" -t "$(image "$target")" "$ROOT"
}

default_image() {
  if [ -n "${ACTIVEBENCH_IMAGE:-}" ]; then echo "$ACTIVEBENCH_IMAGE"; return; fi
  if have_image "$(image bench)"; then image bench
  elif have_image "$(image core)"; then image core
  else die "no ActiveBench image is built yet: docker/activebench.sh build (or set ACTIVEBENCH_IMAGE)"
  fi
}

inside() {   # inside [run.sh options] -- COMMAND...
  local options=(--engine "$ENGINE" --image "$(default_image)" --data "$DATA" --out "$OUT" --work "$WORK")
  if [ -n "${ACTIVEBENCH_SRC:-}" ]; then options+=(--src "$ACTIVEBENCH_SRC"); fi
  if [ "$DRY" = 1 ]; then options+=(--dry-run); fi
  if [ "${ACTIVEBENCH_GPU:-1}" = 0 ]; then options+=(--no-gpu); fi
  mkdir -p "$DATA"
  "$HERE/run.sh" "${options[@]}" "$@"
}

check() {
  local status=0 driver free
  echo "engine: $ENGINE"
  if ! command -v "$ENGINE" > /dev/null; then
    echo "  not installed. Docker Engine 23 or newer (docs.docker.com/engine/install) or Podman 4 or newer."
    return 1
  fi
  "$ENGINE" --version | sed 's/^/  /'
  if "$ENGINE" info > /dev/null 2>&1; then echo "  the engine answers"
  else
    echo "  the engine does not answer: start its service (Docker: sudo systemctl start docker) and make sure"
    echo "  this user may use it (Docker: membership of the group docker, then a new login)."
    status=1
  fi
  if command -v nvidia-smi > /dev/null; then
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/  GPU: /'
    echo "  NVIDIA driver $driver"
    if [ "${driver%%.*}" -lt 580 ]; then
      echo "  older than 580: the mesh scenes work (build core); the Gaussian scenes and the baseline MAGICIAN"
      echo "  need 580 or newer (CUDA 13)."
    fi
  else
    echo "  nvidia-smi not found: an NVIDIA GPU with its driver is required."
    status=1
  fi
  if [ "$ENGINE" = docker ] && "$ENGINE" info --format '{{.OperatingSystem}}' 2> /dev/null | grep -q 'Docker Desktop'; then
    echo "  Docker Desktop: its virtual machine has no NVIDIA GPU, so flights and scoring cannot run here. Builds"
    echo "  and the steps without a GPU work (ACTIVEBENCH_GPU=0 for run / python / shell). For flights install"
    echo "  Docker Engine with the NVIDIA Container Toolkit (docs/DEPLOYMENT.md, Troubleshooting)."
    status=1
  elif [ "$ENGINE" = docker ]; then
    if "$ENGINE" info 2> /dev/null | grep -qi 'runtimes:.*nvidia' || command -v nvidia-ctk > /dev/null; then
      echo "  NVIDIA Container Toolkit found"
    else
      echo "  NVIDIA Container Toolkit not detected: install it and run 'sudo nvidia-ctk runtime configure"
      echo "  --runtime=docker', then restart Docker (docs.nvidia.com: Container Toolkit, Installing)."
      status=1
    fi
  elif [ ! -e /etc/cdi/nvidia.yaml ] && [ ! -e /var/run/cdi/nvidia.yaml ]; then
    echo "  no CDI specification for the GPUs: sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml"
    status=1
  fi
  mkdir -p "$DATA"
  free=$(df -BG --output=avail "$DATA" | tail -1 | tr -dc '0-9')
  echo "data directory $DATA: $free GB free on its file system (docs/DEPLOYMENT.md lists what each step needs)"
  return $status
}

fetch() {
  # fetch                      all six scenes and the evaluator's weights
  # fetch --scenes ID...       these scenes only (no weights)
  # fetch --weights NAME...    these weights only: evaluator, or a baseline (docker/fetch_weights.py)
  local scenes=() weights=() mode="" want_scenes=0 want_weights=0
  if [ $# -eq 0 ]; then want_scenes=1; want_weights=1; weights=(evaluator); fi
  while [ $# -gt 0 ]; do
    case "$1" in
      --scenes) mode=scenes; want_scenes=1; shift ;;
      --weights) mode=weights; want_weights=1; shift ;;
      -*) die "unknown option $1 of fetch (--scenes ID..., --weights NAME...)" ;;
      *) case "$mode" in
           scenes) scenes+=("$1") ;;
           weights) weights+=("$1") ;;
           *) die "fetch: say --scenes or --weights before $1" ;;
         esac; shift ;;
    esac
  done
  if [ "$want_scenes" = 1 ]; then
    if [ "${#scenes[@]}" -gt 0 ]; then
      inside --rw-data --no-gpu -- "$SIM_PY" scripts/install_scenes.py install --fetch --scenes "${scenes[@]}"
    else
      inside --rw-data --no-gpu -- "$SIM_PY" scripts/install_scenes.py install --fetch
    fi
  fi
  if [ "$want_weights" = 1 ]; then
    if [ "${#weights[@]}" -eq 0 ]; then weights=(evaluator); fi
    inside --rw-data --no-gpu -- "$SIM_PY" docker/fetch_weights.py --data /data "${weights[@]}"
  fi
}

COMMAND=${1:-}
if [ $# -gt 0 ]; then shift; fi
case "$COMMAND" in
  check) check ;;
  ensure|plan)
    if [ "$COMMAND" = plan ]; then DRY=1; fi
    [ $# -gt 0 ] || die "$COMMAND needs at least one build target"
    for target in "$@"; do need_image "$target"; done ;;
  build)
    [ $# -gt 0 ] || set -- core gs bench
    for target in "$@"; do
      case "$target" in
        baselines) for name in $BASELINES; do build_target "$name"; done ;;
        *) build_target "$target" ;;
      esac
    done ;;
  fetch) fetch "$@" ;;
  fly) inside -- bash docker/fly.sh "$@" ;;
  paper)
    case "${1:-}" in
      install) inside --no-gpu --token -- bash docker/paper.sh "$@" ;;
      freeze|table|-h|--help|help) inside --no-gpu -- bash docker/paper.sh "$@" ;;
      *) inside -- bash docker/paper.sh "$@" ;;
    esac ;;
  run) [ $# -gt 0 ] || die "run: give a command"; inside -- "$@" ;;
  python) inside -- "$SIM_PY" "$@" ;;
  shell) inside -- bash ;;
  -h|--help|help) usage ;;
  "") usage >&2; exit 2 ;;
  *) echo "unknown command $COMMAND" >&2; usage >&2; exit 2 ;;
esac
