#!/bin/bash
# ==============================================================================
# run_gui.sh - Colony-OS Full Visual Simulation Runner
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEANUP_PATTERN="ign gazebo|ros_gz_bridge|parameter_bridge|box_spawner|spawn_robots|robot_state_publisher|queen_node|worker_node|marvel_planner|fog_of_war_mapper|depthimage_to_laserscan|rviz2|nav2_|lifecycle_manager|tf_relay"
UID_NUM="$(id -u)"

find_target_pids() {
    local ancestors=" $$ "
    local cur=$$
    while [ "$cur" -gt 1 ]; do
        local ppid
        ppid="$(ps -o ppid= -p "$cur" 2>/dev/null | tr -d ' ')" || break
        [ -n "$ppid" ] || break
        ancestors="${ancestors}${ppid} "
        cur="$ppid"
    done
    local pid
    for pid in $(pgrep -u "$UID_NUM" -f "$CLEANUP_PATTERN" 2>/dev/null || true); do
        case "$ancestors" in
            *" $pid "*) continue ;;
        esac
        echo "$pid"
    done
}

cleanup_existing() {
    local pids
    pids="$(find_target_pids)"
    if [ -n "$pids" ]; then
        kill -TERM $pids 2>/dev/null || true
        for _ in 1 2 3 4 5; do
            pids="$(find_target_pids)"
            [ -n "$pids" ] || break
            sleep 0.5
        done
        if [ -n "$pids" ]; then
            kill -KILL $pids 2>/dev/null || true
        fi
    fi
    find /dev/shm -maxdepth 1 -type f -user "$UID_NUM" \( -name 'fastrtps*' -o -name 'sem.fastrtps*' \) -delete 2>/dev/null || true
}

echo "🧹 1. Cleaning up previous simulation processes and FastDDS memory..."
cleanup_existing

echo "🎮 2. Configuring display and graphics environment..."
export DISPLAY="${DISPLAY:-:1}"
export QT_QPA_PLATFORM=xcb
if [ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    export __NV_PRIME_RENDER_OFFLOAD=1
    export __GLX_VENDOR_LIBRARY_NAME=nvidia
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi

echo "📦 3. Sourcing ROS 2 and Colony-OS workspace..."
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

HAS_SEED=0
for arg in "$@"; do
    case "$arg" in
        random_seed:=*) HAS_SEED=1 ;;
    esac
done

SEED_ARGS=()
if [ "$HAS_SEED" -eq 0 ]; then
    AUTO_SEED="$(python3 -c 'import secrets; print(secrets.randbelow(900000) + 100000)')"
    SEED_ARGS=("random_seed:=${AUTO_SEED}")
    echo "🎲 Auto-selected random_seed=${AUTO_SEED} (pass random_seed:=1 to replay a fixed layout)"
fi

echo "🚀 4. Launching Colony-OS Simulation with Gazebo GUI and RViz2..."
echo "ℹ️  Fleet will initialize first, and RViz2 will open automatically once all 3 robots are localized!"
echo "🛑 Press Ctrl+C in this terminal to safely stop all processes."

exec ros2 launch colony_bringup system.launch.py headless:=false use_rviz:=true "${SEED_ARGS[@]}" "$@"
