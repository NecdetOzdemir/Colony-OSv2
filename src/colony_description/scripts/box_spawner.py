#!/usr/bin/env python3
"""Colony-OS Safe Random Box Spawner.

Spawns 10 boxes (4 Light, 4 Medium, 2 Heavy) inside warehouse corridors
using deterministic ground-truth coordinates from colony_config.
"""

import os
import subprocess
import sys
import time

from ament_index_python.packages import get_package_share_directory
from colony_config import config as c
import rclpy
from rclpy.node import Node

_SCRIPTS_DIR = os.path.dirname(os.path.realpath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gazebo_utils import wait_for_gazebo  # noqa: E402


class BoxSpawner(Node):
    """Spawns 10 payload boxes into Gazebo Fortress warehouse with clearance constraints."""

    def __init__(self):
        super().__init__('box_spawner')

        self.declare_parameter('random_seed', c.RANDOM_SEED)
        self.declare_parameter('world_name', 'warehouse')

        self.seed = self.get_parameter('random_seed').get_parameter_value().integer_value
        self.world_name = self.get_parameter('world_name').get_parameter_value().string_value

        self.get_logger().info(f'Initializing Box Spawner (world: {self.world_name}, seed: {self.seed})')

        try:
            self.share_dir = get_package_share_directory('colony_description')
        except Exception:
            self.share_dir = os.path.abspath(
                os.path.join(_SCRIPTS_DIR, '..')
            )

        self.spawn_all_boxes()

    def spawn_all_boxes(self):
        """Fetch ground-truth box coordinates and invoke ros_gz_sim create for all 10 boxes."""
        gt_positions = c.get_ground_truth_box_positions(self.seed)
        gt_yaws = c.get_ground_truth_box_yaws(self.seed)
        box_layouts = []
        for box_name, (bx, by, b_type) in gt_positions.items():
            box_info = c.BOX_SPECS[b_type]
            box_layouts.append({
                'name': box_name,
                'type': b_type,
                'x': bx,
                'y': by,
                'z': box_info['size'] / 2.0,
                'yaw': gt_yaws.get(box_name, 0.0),
                'model_prefix': box_info['model_prefix'],
            })

        wait_for_gazebo(self.world_name, max_wait_sec=25.0, logger=self.get_logger())

        self.get_logger().info(f'--- Spawning {len(box_layouts)} boxes (Seed: {self.seed}) ---')
        for b in box_layouts:
            model_path = os.path.join(self.share_dir, 'models', b['model_prefix'], 'model.sdf')
            cmd = [
                'ros2', 'run', 'ros_gz_sim', 'create',
                '-world', self.world_name,
                '-file', model_path,
                '-name', b['name'],
                '-x', str(b['x']),
                '-y', str(b['y']),
                '-z', str(b['z']),
                '-Y', str(b['yaw']),
            ]

            spawned = False
            last_err = ''
            for _ in range(3):
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode == 0:
                    spawned = True
                    break
                last_err = res.stderr.strip()
                time.sleep(0.5)

            if spawned:
                self.get_logger().info(
                    f"✓ {b['name']:<14} (Type {b['type']}) at X={b['x']:>6.2f}, Y={b['y']:>6.2f}, "
                    f"Z={b['z']:.2f}, Yaw={b['yaw']:>5.2f}"
                )
            else:
                self.get_logger().error(f"✗ Failed to spawn {b['name']}: {last_err}")

        self.get_logger().info('Box Spawning completed.')


def main(args=None):
    rclpy.init(args=args)
    node = BoxSpawner()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
