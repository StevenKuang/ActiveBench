#!/bin/bash
# Run a command inside an ActiveBench image with Docker or Podman.
#
#   docker/run.sh --image IMAGE --data DIR [--out DIR] [--work DIR] [--src CHECKOUT] [--engine docker|podman]
#                 [--rw-data] [--no-gpu] [--token] [--shm SIZE] [--dry-run] -- COMMAND...
#
# Mounts DIR read-only at /data (ACTIVEBENCH_DATA=/data/data, HABITAT_SIM_ROOT=/data/habitat-sim,
# HABITAT_GS_ROOT=/data/habitat-gs), the output directory at /out, optionally a work directory at /work (the
# evaluation package and campaign roots) and a checkout over /opt/activebench. Requests all GPUs with
# compute/utility/graphics/video (never `display`), gives /dev/shm SIZE (default 16g) and passes the
# ACTIVEBENCH_* policy variables through. --rw-data mounts the data directory writable (the scene fetch);
# --no-gpu asks for no GPU (fetching and verifying need none).
# --token hands HF_TOKEN of the host to the container, by name: its value appears in no command line and is
# not printed here. Only the installer of the evaluation package needs it; a flight runs third-party code and
# gets no token.
# docker/activebench.sh is the short form of this script for the common steps.
set -euo pipefail
ENGINE=${ACTIVEBENCH_ENGINE:-docker}
IMAGE=""; DATA=""; OUT="$PWD/runs"; WORK=""; SRC=""; SHM=16g; DRY=0; DATA_MODE=ro; GPU=1; TOKEN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --image) IMAGE=$2; shift 2 ;;
    --data) DATA=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --work) WORK=$2; shift 2 ;;
    --src) SRC=$2; shift 2 ;;
    --engine) ENGINE=$2; shift 2 ;;
    --shm) SHM=$2; shift 2 ;;
    --rw-data) DATA_MODE=rw; shift ;;
    --no-gpu) GPU=0; shift ;;
    --token) TOKEN=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --) shift; break ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown option $1 (use -- before the command)" >&2; exit 2 ;;
  esac
done
[ -n "$IMAGE" ] || { echo "--image is required" >&2; exit 2; }
[ -n "$DATA" ] && [ -d "$DATA" ] || { echo "--data must be an existing directory" >&2; exit 2; }
case "$ENGINE" in docker|podman) ;; *) echo "unsupported engine $ENGINE" >&2; exit 2 ;; esac
[ $# -gt 0 ] || set -- bash
if [ "$DRY" != 1 ]; then
  mkdir -p "$OUT"
  if [ -n "$WORK" ]; then mkdir -p "$WORK"; fi
fi
# The container's own network namespace keeps each run's DDS traffic private (every process of
# a run lives in the one container); no host networking is needed.
# --init: the command must not be PID 1. The ROS bridge treats a parent of PID 1 as "parent exited"
# (src/activebench/ros_bridge.py, alive()), so `activebench run` exec'd as PID 1 could not start a method.
ARGS=(run --rm --init --shm-size "$SHM"
      -v "$(realpath "$DATA"):/data:$DATA_MODE" -v "$(realpath -m "$OUT"):/out")
if [ "$GPU" = 1 ]; then
  ARGS+=(-e "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,video")
  case "$ENGINE" in
    docker) ARGS+=(--gpus all) ;;
    podman) ARGS+=(--device nvidia.com/gpu=all) ;;
  esac
fi
if [ "$ENGINE" = podman ]; then ARGS+=(--security-opt=label=disable); fi
# Docker Engine runs the container as root, and root's files in ./data, ./work and ./runs could not be removed
# without sudo: run as the calling user (rootless Podman maps its root to that user already).
if [ "$ENGINE" = docker ]; then ARGS+=(--user "$(id -u):$(id -g)"); fi
if [ -t 0 ] && [ -t 1 ]; then ARGS+=(-it); fi
if [ -n "$WORK" ]; then ARGS+=(-v "$(realpath -m "$WORK"):/work"); fi
if [ -n "$SRC" ]; then ARGS+=(-v "$(realpath "$SRC"):/opt/activebench"); fi
if [ -n "${ACTIVEBENCH_AGENT_SOURCE:-}" ]; then
  target=/opt/activebench-agent
  if [ -f "$ACTIVEBENCH_AGENT_SOURCE" ]; then target+=/agent.py; fi
  ARGS+=(-v "$(realpath -e "$ACTIVEBENCH_AGENT_SOURCE"):$target:ro")
fi
# Policy variables reach the container. The path roots and this tool's own settings do not: inside the image
# the roots are the image's (/opt/activebench, /data/...), whatever `source env.sh` set on the host.
# (ACTIVEBENCH_ROOT_OVERRIDE is passed: it names a root inside the container on purpose.)
HOST_ONLY='^ACTIVEBENCH_(ENGINE|IMAGE|IMAGE_PREFIX|DATA_DIR|WORK_DIR|OUT_DIR|SRC|AGENT_SOURCE|DRY_RUN|GPU|ROOT|SOURCE_DIR|DATA|ENVS_DIR|GS_PYTHON)$'
for v in $(compgen -e | grep '^ACTIVEBENCH_' | grep -Ev "$HOST_ONLY" || true); do
  ARGS+=(-e "$v=${!v}")
done
if [ "$TOKEN" = 1 ]; then
  [ -n "${HF_TOKEN:-}" ] || { echo "--token: HF_TOKEN is not set on the host" >&2; exit 2; }
  ARGS+=(-e HF_TOKEN)
fi
ARGS+=("$IMAGE" "$@")
if [ "$DRY" = 1 ]; then printf '%q ' "$ENGINE" "${ARGS[@]}"; echo; exit 0; fi
exec "$ENGINE" "${ARGS[@]}"
