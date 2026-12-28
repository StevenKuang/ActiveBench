#!/bin/bash
# ActiveGS image smoke test (registry entry activegs-native-loop-v1). Run inside the image:
#   activebench-env bash /opt/activebench/docker/methods/activegs/smoke.sh
# Needs /data/methods/activegs/ staged per weights.json. With a GPU visible it also runs two
# decisions of ActiveGS's own loop behind the adapter (mapper + planner + rasterizer + export);
# without one that stage is reported as skipped. Prints JSON on stdout; non-zero exit on failure.
# Set ACTIVEGS_SMOKE_REQUIRE_GPU=1 to fail when no CUDA device is visible.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY="${ACTIVEBENCH_ENVS_DIR:-/opt/conda/envs}/activegs/bin/python"
[ -x "$PY" ] || { echo "{\"ok\": false, \"error\": \"missing $PY\"}"; exit 1; }
export PYTHONPATH="${ACTIVEBENCH_ROOT:-/opt/activebench}/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
cd "${TMPDIR:-/tmp}"
out=$(mktemp)
set +e
# stdin from /dev/null: upstream calls pdb.set_trace() on an infinite path length; with no
# terminal pdb quits (BdbQuit) instead of hanging, and the stage is reported as failed.
timeout "${ACTIVEGS_SMOKE_TIMEOUT:-900}" "$PY" "$HERE/smoke.py" < /dev/null > "$out"
rc=$?
set -e
cat "$out"
if [ "${ACTIVEGS_SMOKE_REQUIRE_GPU:-0}" = 1 ] && grep -q '"gpu": null' "$out"; then
  echo "ACTIVEGS_SMOKE_REQUIRE_GPU=1 but no CUDA device is visible" >&2; rc=1
fi
rm -f "$out"
exit "$rc"
