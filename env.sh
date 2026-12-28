# Source from bash: source env.sh
# ROS 2 Jazzy, the ActiveBench path roots (docs/DEPLOYMENT.md) and the source tree on PYTHONPATH.
# Exported values win; the defaults below expect the data under ./data.
if [ -f /opt/ros/jazzy/setup.bash ]; then source /opt/ros/jazzy/setup.bash; fi
ACTIVEBENCH_SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ACTIVEBENCH_ROOT="${ACTIVEBENCH_ROOT_OVERRIDE:-$ACTIVEBENCH_SOURCE_DIR}"
export ACTIVEBENCH_DATA="${ACTIVEBENCH_DATA:-$ACTIVEBENCH_SOURCE_DIR/data/data}"
export HABITAT_SIM_ROOT="${HABITAT_SIM_ROOT:-$ACTIVEBENCH_SOURCE_DIR/data/habitat-sim}"
export HABITAT_GS_ROOT="${HABITAT_GS_ROOT:-$ACTIVEBENCH_SOURCE_DIR/data/habitat-gs}"
export PYTHONPATH="$ACTIVEBENCH_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
