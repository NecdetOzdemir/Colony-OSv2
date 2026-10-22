#!/bin/bash
set -e

echo "🧹 Pre-flight cleanup..."
pkill -9 -f "system.launch.py|navigation.launch.py|workers.launch.py|queen_node|worker_node|rviz2|ign|gz|screen_recorder.py" 2>/dev/null || true
rm -f /dev/shm/fastrtps* /dev/shm/sem.fastrtps* 2>/dev/null || true
rm -rf /tmp/colony_verification_frames
mkdir -p /tmp/colony_verification_frames
mkdir -p /home/necdet/.gemini/antigravity-ide/brain/3c32d06f-e6bf-4303-9a67-872a31c8dc6b/verification_snapshots

echo "🚀 Launching Colony-OS full simulation..."
source /opt/ros/humble/setup.bash
source /home/necdet/Colony-OSv2/install/setup.bash

export DISPLAY=:1
export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export QT_QPA_PLATFORM=xcb
ros2 launch colony_bringup system.launch.py > /tmp/colony_simulation.log 2>&1 &
SIM_PID=$!
echo "📡 Simulation PID: $SIM_PID (logging to /tmp/colony_simulation.log)"

echo "🎥 Launching screen recorder (120s)..."
python3 /home/necdet/Colony-OSv2/.agents/skills/visual-verification-loop/scripts/screen_recorder.py \
  --duration 120 \
  --interval 4.0 \
  --output-dir /tmp/colony_verification_frames \
  --video-path /home/necdet/.gemini/antigravity-ide/brain/3c32d06f-e6bf-4303-9a67-872a31c8dc6b/colony_verified_final.mp4

echo "📦 Copying verification snapshots to artifact directory..."
cp /tmp/colony_verification_frames/*.png /home/necdet/.gemini/antigravity-ide/brain/3c32d06f-e6bf-4303-9a67-872a31c8dc6b/verification_snapshots/ 2>/dev/null || true

echo "🛑 Stopping simulation..."
kill -INT $SIM_PID 2>/dev/null || true
sleep 3
pkill -9 -f "system.launch.py|navigation.launch.py|workers.launch.py|queen_node|worker_node|rviz2|ign|gz|screen_recorder.py" 2>/dev/null || true

echo "✅ Visual Verification Run Complete!"
