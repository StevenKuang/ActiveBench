#!/bin/bash
# Default is a required CUDA smoke. --cpu-only explicitly limits qualification.
set -euo pipefail
ROOT=${ACTIVEBENCH_ROOT:-/opt/activebench}
PYTHON=${TRACE_PYTHON:-/opt/conda/envs/trace/bin/python}
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" "$ROOT/docker/methods/trace/smoke.py" "$@" </dev/null
