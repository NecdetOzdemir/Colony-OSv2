#!/usr/bin/env python3
"""Colony-OS Map Generator.

Generates mathematical digital-twin 2D grid map (map.pgm and map.yaml)
directly from warehouse geometry in config.py for zero localization drift.
"""

import os
from colony_config import config as c


def generate_warehouse_map(output_dir: str):
    """Generate map.pgm and map.yaml from config.py warehouse geometry."""
    os.makedirs(output_dir, exist_ok=True)

    resolution = 0.05  # meters per pixel
    x_min, x_max = c.WAREHOUSE_X_BOUNDS  # -7.5 to 7.5 -> 15m
    y_min, y_max = c.WAREHOUSE_Y_BOUNDS  # -5.0 to 5.0 -> 10m

    width = int(round((x_max - x_min) / resolution))    # 300 px
    height = int(round((y_max - y_min) / resolution))   # 200 px

    # Values: 254 = free space, 0 = occupied (wall/shelf), 205 = unknown
    # Initialize all interior as free space
    grid = [[254 for _ in range(width)] for _ in range(height)]

    def world_to_grid(x: float, y: float):
        col = int(round((x - x_min) / resolution))
        # PGM image: row 0 is top (y_max), row (height-1) is bottom (y_min)
        row = int(round((y_max - y) / resolution))
        col = max(0, min(width - 1, col))
        row = max(0, min(height - 1, row))
        return col, row

    # 1. Draw outer boundary walls (wall thickness ~0.2m = 4 pixels)
    wall_px = int(round(0.2 / resolution))
    # North wall (top)
    for r in range(wall_px):
        for c_idx in range(width):
            grid[r][c_idx] = 0
    # South wall (bottom)
    for r in range(height - wall_px, height):
        for c_idx in range(width):
            grid[r][c_idx] = 0
    # West wall (left)
    for r in range(height):
        for c_idx in range(wall_px):
            grid[r][c_idx] = 0
    # East wall (right)
    for r in range(height):
        for c_idx in range(width - wall_px, width):
            grid[r][c_idx] = 0

    # 2. Draw 4 shelves
    for shelf in c.SHELVES:
        sx_min, sx_max = shelf['x_bounds']
        sy_center = shelf['y_center']
        sy_thick = shelf['thickness']
        sy_min = sy_center - sy_thick / 2.0
        sy_max = sy_center + sy_thick / 2.0

        col_min, row_max = world_to_grid(sx_min, sy_min)
        col_max, row_min = world_to_grid(sx_max, sy_max)

        for r in range(row_min, row_max + 1):
            for col_idx in range(col_min, col_max + 1):
                grid[r][col_idx] = 0

    # Write PGM binary file (P5)
    pgm_path = os.path.join(output_dir, 'map.pgm')
    with open(pgm_path, 'wb') as f:
        header = f"P5\n{width} {height}\n255\n"
        f.write(header.encode('ascii'))
        for r in range(height):
            f.write(bytes(grid[r]))

    # Write YAML file
    yaml_path = os.path.join(output_dir, 'map.yaml')
    yaml_content = f"""image: map.pgm
mode: trinary
resolution: {resolution}
origin: [{x_min}, {y_min}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.25
"""
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"Generated map: {pgm_path} ({width}x{height} px, res={resolution}m)")
    print(f"Generated yaml: {yaml_path}")


if __name__ == '__main__':
    default_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'maps')
    )
    generate_warehouse_map(default_dir)
