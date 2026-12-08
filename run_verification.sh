#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/.agent_vision/verification}"
SNAPSHOT_DIR="$OUTPUT_DIR/snapshots"
VIDEO_PATH="$OUTPUT_DIR/colony_verified_final.mp4"
SIM_LOG="$OUTPUT_DIR/colony_simulation.log"

DURATION="${DURATION:-120}"
INTERVAL="${INTERVAL:-4.0}"
FPS="${FPS:-10}"
HEADLESS="${HEADLESS:-false}"
MODE="${MODE:-FCFS}"
SEED="${SEED:-1}"

CLEANUP_PATTERN="ign gazebo|ros_gz_bridge|parameter_bridge|box_spawner|spawn_robots|robot_state_publisher|queen_node|worker_node|marvel_planner|fog_of_war_mapper|depthimage_to_laserscan|rviz2|nav2_|lifecycle_manager|tf_relay|screen_recorder.py"
UID_NUM="$(id -u)"
SIM_PID=""
CLEANED_UP=0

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

cleanup_processes() {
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

cleanup() {
    if [ "$CLEANED_UP" -eq 1 ]; then
        return
    fi
    CLEANED_UP=1
    echo "🛑 Stopping simulation..."
    if [ -n "$SIM_PID" ]; then
        kill -INT -- -"$SIM_PID" 2>/dev/null || kill -INT "$SIM_PID" 2>/dev/null || true
        sleep 3
        kill -TERM -- -"$SIM_PID" 2>/dev/null || kill -TERM "$SIM_PID" 2>/dev/null || true
        sleep 2
        kill -KILL -- -"$SIM_PID" 2>/dev/null || kill -KILL "$SIM_PID" 2>/dev/null || true
    fi
    cleanup_processes
}
trap cleanup EXIT INT TERM

echo "🧹 Pre-flight cleanup..."
cleanup_processes
rm -rf "$SNAPSHOT_DIR"
mkdir -p "$SNAPSHOT_DIR"

if [ ! -f /opt/ros/humble/setup.bash ]; then
    echo "❌ Error: /opt/ros/humble/setup.bash not found." >&2
    exit 1
fi
if [ ! -f "$SCRIPT_DIR/install/setup.bash" ]; then
    echo "❌ Error: $SCRIPT_DIR/install/setup.bash not found. Run 'colcon build --symlink-install' first." >&2
    exit 1
fi

echo "🚀 Launching Colony-OS full simulation (headless=$HEADLESS, mode=$MODE, seed=$SEED)..."
source /opt/ros/humble/setup.bash
source "$SCRIPT_DIR/install/setup.bash"

export DISPLAY="${DISPLAY:-:1}"
export QT_QPA_PLATFORM=xcb
if [ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    export __NV_PRIME_RENDER_OFFLOAD=1
    export __GLX_VENDOR_LIBRARY_NAME=nvidia
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi

export ROS_LOCALHOST_ONLY=1
export IGN_IP=127.0.0.1
export GZ_IP=127.0.0.1

setsid ros2 launch colony_bringup system.launch.py \
    headless:="$HEADLESS" \
    use_rviz:=true \
    algorithm_mode:="$MODE" \
    random_seed:="$SEED" > "$SIM_LOG" 2>&1 &
SIM_PID=$!
echo "📡 Simulation PID: $SIM_PID (logging to $SIM_LOG)"

echo "🎥 Launching screen recorder (${DURATION}s)..."
python3 "$SCRIPT_DIR/.agents/skills/visual-verification-loop/scripts/screen_recorder.py" \
    --duration "$DURATION" \
    --interval "$INTERVAL" \
    --fps "$FPS" \
    --output-dir "$SNAPSHOT_DIR" \
    --video-path "$VIDEO_PATH"

echo "✅ Visual Verification Run Complete! Outputs in $OUTPUT_DIR"
