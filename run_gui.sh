#!/bin/bash
# ==============================================================================
# run_gui.sh - Colony-OS Full Visual Simulation Runner (NVIDIA RTX 3060 Offload)
# ==============================================================================
set -e

echo "🧹 1. Cleaning up previous simulation processes and FastDDS memory..."
pkill -9 -f "system.launch.py|navigation.launch.py|workers.launch.py|queen_node|worker_node|rviz2|ign|gz|nav2_|lifecycle_manager|tf_relay" 2>/dev/null || true
rm -f /dev/shm/fastrtps* /dev/shm/sem.fastrtps* 2>/dev/null || true

echo "🎮 2. Activating NVIDIA GeForce RTX 3060 Hardware Offload..."
export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export QT_QPA_PLATFORM=xcb

echo "📦 3. Sourcing ROS 2 and Colony-OS workspace..."
source /opt/ros/humble/setup.bash
source /home/necdet/Colony-OSv2/install/setup.bash

echo "🚀 4. Launching Colony-OS Simulation with Gazebo GUI and RViz2..."
echo "ℹ️  Fleet will initialize first, and RViz2 will open automatically once all 3 robots are localized!"
echo "🛑 Press Ctrl+C in this terminal to safely stop all processes."

ros2 launch colony_bringup system.launch.py headless:=true use_rviz:=true
