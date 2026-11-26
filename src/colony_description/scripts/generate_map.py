#!/usr/bin/env python3
"""Colony-OS Map Generator.

Generates mathematical digital-twin 2D grid map (map.pgm and map.yaml)
directly from warehouse geometry in config.py for zero localization drift.
"""

import argparse
import os
from typing import Tuple
from colony_config import config as c


def generate_warehouse_map(output_dir: str) -> Tuple[str, str]:
    """Generate map.pgm and map.yaml from config.py warehouse geometry."""
    os.makedirs(output_dir, exist_ok=True)

    resolution = 0.05  # meters per pixel
    wall_thickness = 0.2  # meters (matches warehouse.sdf outer_walls)
    wall_px = int(round(wall_thickness / resolution))  # 4 pixels

    x_min, x_max = c.WAREHOUSE_X_BOUNDS  # -7.5 to 7.5 -> 15.0m free interior
    y_min, y_max = c.WAREHOUSE_Y_BOUNDS  # -5.0 to 5.0 -> 10.0m free interior

    # Expand map bounds by wall_thickness so outer walls sit at X=+-7.6, Y=+-5.1
    # and interior free space spans the full [-7.5, 7.5] x [-5.0, 5.0].
    map_x_min = round(x_min - wall_thickness, 4)  # -7.7
    map_x_max = round(x_max + wall_thickness, 4)  # +7.7
    map_y_min = round(y_min - wall_thickness, 4)  # -5.2
    map_y_max = round(y_max + wall_thickness, 4)  # +5.2

    width = int(round((map_x_max - map_x_min) / resolution))    # 308 px
    height = int(round((map_y_max - map_y_min) / resolution))   # 208 px

    # Values: 254 = free space, 0 = occupied (wall/shelf), 205 = unknown
    grid = [[254 for _ in range(width)] for _ in range(height)]

    def world_to_grid_edge(x: float, y: float) -> Tuple[int, int]:
        """Convert world boundary coordinate to half-open grid edge index."""
        col = int(round((x - map_x_min) / resolution))
        # PGM image: row 0 is top (map_y_max), row height is bottom (map_y_min)
        row = int(round((map_y_max - y) / resolution))
        col = max(0, min(width, col))
        row = max(0, min(height, row))
        return col, row

    # 1. Draw outer boundary walls (0.2m = 4 pixels outside interior bounds)
    # North wall (top: Y in [5.0, 5.2])
    for r in range(wall_px):
        for c_idx in range(width):
            grid[r][c_idx] = 0
    # South wall (bottom: Y in [-5.2, -5.0])
    for r in range(height - wall_px, height):
        for c_idx in range(width):
            grid[r][c_idx] = 0
    # West wall (left: X in [-7.7, -7.5])
    for r in range(height):
        for c_idx in range(wall_px):
            grid[r][c_idx] = 0
    # East wall (right: X in [7.5, 7.7])
    for r in range(height):
        for c_idx in range(width - wall_px, width):
            grid[r][c_idx] = 0

    # 2. Draw 4 shelves using half-open intervals for exact 120x12 px (6.0x0.6m)
    for shelf in c.SHELVES:
        sx_min, sx_max = shelf['x_bounds']
        sy_center = shelf['y_center']
        sy_thick = shelf['thickness']
        sy_min = sy_center - sy_thick / 2.0
        sy_max = sy_center + sy_thick / 2.0

        col_start, row_end = world_to_grid_edge(sx_min, sy_min)
        col_end, row_start = world_to_grid_edge(sx_max, sy_max)

        for r in range(row_start, row_end):
            for col_idx in range(col_start, col_end):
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
origin: [{map_x_min}, {map_y_min}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.25
"""
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"Generated map: {pgm_path} ({width}x{height} px, res={resolution}m)")
    print(f"Generated yaml: {yaml_path}")
    return pgm_path, yaml_path


if __name__ == '__main__':
    default_dir = os.path.abspath(
        os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'maps')
    )
    parser = argparse.ArgumentParser(description='Generate warehouse 2D occupancy map.')
    parser.add_argument(
        '--output-dir',
        default=default_dir,
        help='Directory where map.pgm and map.yaml are written.',
    )
    args = parser.parse_args()
    generate_warehouse_map(args.output_dir)
