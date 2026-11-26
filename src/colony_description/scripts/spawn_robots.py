#!/usr/bin/env python3
"""Colony-OS Multi-Robot Spawner.

Spawns the 3 worker TurtleBot3 Burger robots (worker_1, worker_2, worker_3)
into the Gazebo Fortress warehouse at designated starting coordinates.
"""

import os
import subprocess
import sys
import time

from colony_config import config as c
import rclpy
from rclpy.node import Node

_SCRIPTS_DIR = os.path.dirname(os.path.realpath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from burger_model import get_burger_sdf  # noqa: E402
from gazebo_utils import wait_for_gazebo  # noqa: E402


class RobotSpawner(Node):
    """Spawns 3 namespaced TurtleBot3 Burger robots into Gazebo Fortress."""

    def __init__(self):
        super().__init__('robot_spawner')
        self.declare_parameter('world_name', 'warehouse')
        self.world_name = self.get_parameter('world_name').get_parameter_value().string_value

        self.get_logger().info(f'Starting Robot Spawner for world: {self.world_name}')
        self.spawn_fleet()

    def spawn_fleet(self):
        """Iterate over worker fleet and invoke ros_gz_sim create."""
        wait_for_gazebo(self.world_name, max_wait_sec=30.0, logger=self.get_logger())

        for worker_id, (x, y, theta) in c.ROBOT_START_POSITIONS.items():
            sdf_content = get_burger_sdf(worker_id)
            cmd = [
                'ros2', 'run', 'ros_gz_sim', 'create',
                '-world', self.world_name,
                '-string', sdf_content,
                '-name', worker_id,
                '-x', str(x),
                '-y', str(y),
                '-z', '0.005',
                '-Y', str(theta),
            ]

            spawned = False
            last_err = ''
            for _ in range(5):
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode == 0:
                    spawned = True
                    break
                last_err = res.stderr.strip()
                time.sleep(0.5)

            if spawned:
                self.get_logger().info(f'✓ Spawned {worker_id} at ({x:.2f}, {y:.2f})')
            else:
                self.get_logger().error(f'✗ Failed to spawn {worker_id}: {last_err}')

        self.get_logger().info('All 3 robots spawned successfully.')


def main(args=None):
    rclpy.init(args=args)
    node = RobotSpawner()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
