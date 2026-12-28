#!/bin/bash
# Container environment for ActiveBench: ROS 2 Jazzy, path roots and DDS isolation.
# Usage: activebench-env <command...>   (also the image ENTRYPOINT)
set -e
# Read-only or unmounted homes (enroot without --rw, rootless runs): ROS logging, matplotlib
# and numba write below $HOME, so give them a writable one.
if [ -z "${HOME:-}" ] || ! { mkdir -p "$HOME" && [ -w "$HOME" ]; } 2>/dev/null; then
  export HOME=/tmp/activebench-home
  mkdir -p "$HOME"
fi
export ROS_LOG_DIR="${ROS_LOG_DIR:-$HOME/.ros/log}"
source /opt/ros/jazzy/setup.bash
export ACTIVEBENCH_ROOT="${ACTIVEBENCH_ROOT_OVERRIDE:-${ACTIVEBENCH_ROOT:-/opt/activebench}}"
case ":${PYTHONPATH:-}:" in
  *":${ACTIVEBENCH_ROOT}/src:"*) ;;
  *) export PYTHONPATH="${ACTIVEBENCH_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac
# Shared nodes run several jobs: keep DDS discovery on this host and give each job its
# own domain unless the caller chose one.
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
if [ -z "${ROS_DOMAIN_ID:-}" ]; then
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    export ROS_DOMAIN_ID=$(( SLURM_JOB_ID % 100 + 1 ))
  else
    export ROS_DOMAIN_ID=0
  fi
fi
if [ "$#" -eq 0 ]; then set -- bash; fi
exec "$@"
