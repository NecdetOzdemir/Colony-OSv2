#!/bin/bash
# ==============================================================================
# run_experiments.sh - Paired FCFS vs AUCTION Experiment Matrix Runner
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f /opt/ros/humble/setup.bash ]; then
    echo "❌ Error: /opt/ros/humble/setup.bash not found." >&2
    exit 1
fi
if [ ! -f "$SCRIPT_DIR/install/setup.bash" ]; then
    echo "❌ Error: $SCRIPT_DIR/install/setup.bash not found. Run 'colcon build --symlink-install' first." >&2
    exit 1
fi

source /opt/ros/humble/setup.bash
source "$SCRIPT_DIR/install/setup.bash"

export ROS_LOCALHOST_ONLY=1
export IGN_IP=127.0.0.1
export GZ_IP=127.0.0.1

exec python3 "$SCRIPT_DIR/scripts/run_experiments.py" "$@"
