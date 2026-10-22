#!/usr/bin/env python3
"""Colony-OS Safe Random Box Spawner.

Spawns 10 boxes (4 Light, 4 Medium, 2 Heavy) inside warehouse corridors
using rejection sampling with strict clearance constraints and deterministic seed.
"""

import math
import os
import random
import subprocess
import sys
import time

from ament_index_python.packages import get_package_share_directory
from colony_config import config as c
import rclpy
from rclpy.node import Node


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
            # Fallback if package share is not found in environment
            self.share_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), '..')
            )

        self.spawn_all_boxes()

    def generate_valid_box_positions(self) -> list:
        """Compute 10 valid collision-free box coordinates using rejection sampling."""
        rng = random.Random(self.seed)
        boxes_to_place = [
            ('box_light_1', 1), ('box_light_2', 1), ('box_light_3', 1), ('box_light_4', 1),
            ('box_medium_1', 2), ('box_medium_2', 2), ('box_medium_3', 2), ('box_medium_4', 2),
            ('box_heavy_1', 3), ('box_heavy_2', 3),
        ]

        placed_boxes = []  # list of dicts: {'name': str, 'type': int, 'x': float, 'y': float, 'z': float, 'size': float}

        max_attempts_per_box = 1000
        x_min, x_max = c.BOX_SPAWN_X_BOUNDS

        for box_name, box_type in boxes_to_place:
            box_info = c.BOX_SPECS[box_type]
            box_size = box_info['size']
            half_size = box_size / 2.0
            z_pos = half_size  # resting on ground plane

            placed = False
            for attempt in range(max_attempts_per_box):
                # Pick a corridor and add small deviation
                corridor_y = rng.choice(c.CORRIDORS_Y)
                dev_y = rng.uniform(-c.BOX_SPAWN_CORRIDOR_DEVIATION, c.BOX_SPAWN_CORRIDOR_DEVIATION)
                cand_y = round(corridor_y + dev_y, 3)
                cand_x = round(rng.uniform(x_min, x_max), 3)

                # 1. Check distance against all previously placed boxes (>= 1.5m)
                conflict_dist = False
                for pb in placed_boxes:
                    dist = math.hypot(cand_x - pb['x'], cand_y - pb['y'])
                    if dist < c.MIN_BOX_DISTANCE:
                        conflict_dist = True
                        break
                if conflict_dist:
                    continue

                # 2. Check collision with shelves
                conflict_shelf = False
                for shelf in c.SHELVES:
                    sx_min, sx_max = shelf['x_bounds']
                    sy_center = shelf['y_center']
                    sy_thick = shelf['thickness']
                    sy_min = sy_center - sy_thick / 2.0
                    sy_max = sy_center + sy_thick / 2.0

                    margin = half_size + 0.15
                    if (sx_min - margin <= cand_x <= sx_max + margin) and (sy_min - margin <= cand_y <= sy_max + margin):
                        conflict_shelf = True
                        break
                if conflict_shelf:
                    continue

                # 3. Check warehouse boundary collision
                wx_min, wx_max = c.WAREHOUSE_X_BOUNDS
                wy_min, wy_max = c.WAREHOUSE_Y_BOUNDS
                wall_margin = half_size + 0.3
                if not (wx_min + wall_margin <= cand_x <= wx_max - wall_margin):
                    continue
                if not (wy_min + wall_margin <= cand_y <= wy_max - wall_margin):
                    continue

                # Passed all checks!
                placed_boxes.append({
                    'name': box_name,
                    'type': box_type,
                    'x': cand_x,
                    'y': cand_y,
                    'z': z_pos,
                    'size': box_size,
                    'model_prefix': box_info['model_prefix'],
                })
                placed = True
                break

            if not placed:
                raise RuntimeError(
                    f'Failed to safely place {box_name} after {max_attempts_per_box} attempts. '
                    f'Random seed: {self.seed}'
                )

        return placed_boxes

    def wait_for_gazebo(self, max_wait_sec: float = 30.0) -> bool:
        """Wait until Gazebo simulation world is initialized and responding."""
        self.get_logger().info(f'Waiting for Gazebo world "{self.world_name}"...')
        start_time = time.time()
        while time.time() - start_time < max_wait_sec:
            try:
                # Check if ign service list responds and contains the world
                res = subprocess.run(
                    ['ign', 'service', '-l'],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=3.0,
                )
                if f'/world/{self.world_name}' in res.stdout:
                    self.get_logger().info('Gazebo world is ready!')
                    return True
            except Exception:
                pass
            time.sleep(1.0)
        self.get_logger().warn('Timeout waiting for Gazebo service list; will attempt spawn directly.')
        return False

    def spawn_all_boxes(self):
        """Generate layouts and invoke ros_gz_sim create for all 10 boxes."""
        box_layouts = self.generate_valid_box_positions()

        # Wait for Gazebo service readiness
        self.wait_for_gazebo(max_wait_sec=25.0)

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
            ]

            # Retry up to 3 times per box
            spawned = False
            for attempt in range(3):
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode == 0:
                    spawned = True
                    break
                time.sleep(0.5)

            if spawned:
                self.get_logger().info(
                    f"✓ {b['name']:<14} (Type {b['type']}) at X={b['x']:>6.2f}, Y={b['y']:>6.2f}, Z={b['z']:.2f}"
                )
            else:
                self.get_logger().error(f"✗ Failed to spawn {b['name']}: {res.stderr.strip()}")

        self.get_logger().info('Box Spawning completed.')


def main(args=None):
    rclpy.init(args=args)
    node = BoxSpawner()
    # Destroy after spawning
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
