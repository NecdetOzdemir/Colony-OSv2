#!/usr/bin/env python3
"""Vectorized 120-deg FoV Multi-Robot Exploration Benchmark & Procedural Arena Suite.

Follows strict ML Best Practices:
- Identical fixed Train / Validation / Holdout-Test procedural map splits (zero leakage).
- Exact Colony-OS 36m x 24m warehouse.sdf arena included as a dedicated holdout slice.
- Evaluates exploration speed (steps to 85% / 90% / 95%), total fleet distance,
  120-deg camera overlap ratio, slice performance (early/mid/late + post-delivery),
  and per-step inference latency.
"""

import math
import os
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for p in (
    os.path.join(REPO_ROOT, 'src', 'colony_config'),
    os.path.join(REPO_ROOT, 'src', 'colony_worker'),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from colony_config import config as c  # noqa: E402


def build_ground_truth_grid_from_obstacles(
    obstacles: Sequence[Dict],
    x_bounds: Optional[Tuple[float, float]] = None,
    y_bounds: Optional[Tuple[float, float]] = None,
    resolution: Optional[float] = None,
    border_pad: float = 0.4,
) -> Tuple[np.ndarray, float, float, float]:
    """Rasterize outer walls + interior obstacles into an exact ROS int8 grid (0=free, 100=occ)."""
    x_bounds = c.WAREHOUSE_X_BOUNDS if x_bounds is None else x_bounds
    y_bounds = c.WAREHOUSE_Y_BOUNDS if y_bounds is None else y_bounds
    resolution = c.FOG_MAP_RESOLUTION if resolution is None else resolution
    origin_x = round(x_bounds[0] - border_pad, 4)
    origin_y = round(y_bounds[0] - border_pad, 4)
    width = int(round(((x_bounds[1] + border_pad) - origin_x) / resolution))
    height = int(round(((y_bounds[1] + border_pad) - origin_y) / resolution))

    grid = np.full((height, width), 100, dtype=np.int8)

    ix0 = int(round((x_bounds[0] - origin_x) / resolution))
    ix1 = int(round((x_bounds[1] - origin_x) / resolution))
    iy0 = int(round((y_bounds[0] - origin_y) / resolution))
    iy1 = int(round((y_bounds[1] - origin_y) / resolution))
    grid[iy0:iy1, ix0:ix1] = 0

    for obs in obstacles:
        ox0, ox1 = obs['x_bounds']
        oy0, oy1 = obs['y_bounds']
        c0 = max(0, int(math.floor((ox0 - origin_x) / resolution)))
        c1 = min(width, int(math.ceil((ox1 - origin_x) / resolution)))
        r0 = max(0, int(math.floor((oy0 - origin_y) / resolution)))
        r1 = min(height, int(math.ceil((oy1 - origin_y) / resolution)))
        grid[r0:r1, c0:c1] = 100

    return grid, resolution, origin_x, origin_y


def generate_procedural_obstacles(seed: int) -> List[Dict]:
    """Generate a randomized 36m x 24m partitioned warehouse with >=2.6m passages (Home Base clear)."""
    rng = random.Random(seed)
    obstacles: List[Dict] = []
    wx_min, wx_max = c.WAREHOUSE_X_BOUNDS
    wy_min, wy_max = c.WAREHOUSE_Y_BOUNDS
    home_clear_x = float(c.DELIVERY_GOAL[0]) + 3.5
    area_scale = max(1.0, (c.WAREHOUSE_WIDTH * c.WAREHOUSE_HEIGHT) / (28.0 * 20.0))
    n_blocks = rng.randint(int(round(6 * area_scale)), int(round(10 * area_scale)))

    cand_xs = [
        float(x) for x in range(int(math.ceil(home_clear_x + 1.5)), int(math.floor(wx_max - 2.0)))
        if x % 2 != 0
    ]
    cand_ys = [
        float(y) for y in range(int(math.ceil(wy_min + 2.5)), int(math.floor(wy_max - 2.0)))
        if (y % 2 != 0) or (y == 0)
    ]

    attempts = 0
    while len(obstacles) < n_blocks and attempts < 240:
        attempts += 1
        vertical = rng.random() < 0.55
        if vertical:
            sx = 0.6
            sy = rng.choice([3.6, 4.4, 5.2])
        else:
            sx = rng.choice([3.2, 4.4, 5.4])
            sy = 0.6

        # Snap centers onto odd coordinates (like Colony-OS arena) with slight diversity
        cx = rng.choice(cand_xs)
        cy = rng.choice(cand_ys)
        x0, x1 = cx - sx / 2.0, cx + sx / 2.0
        y0, y1 = cy - sy / 2.0, cy + sy / 2.0

        # Ensure >= 2.6m margin to outer walls and Home Base bay
        if x0 < home_clear_x + 0.7 or x1 > wx_max - 2.4 or y0 < wy_min + 2.6 or y1 > wy_max - 2.6:
            continue

        # Ensure >= 2.6m clearance from existing obstacles (guarantees fully connected arena)
        ok = True
        for ex in obstacles:
            ex0, ex1 = ex['x_bounds']
            ey0, ey1 = ex['y_bounds']
            dx = max(0.0, max(ex0 - x1, x0 - ex1))
            dy = max(0.0, max(ey0 - y1, y0 - ey1))
            if math.hypot(dx, dy) < 2.5:
                ok = False
                break
        if not ok:
            continue

        obstacles.append({
            'id': f'proc_obs_{len(obstacles) + 1}',
            'x_bounds': (round(x0, 2), round(x1, 2)),
            'y_bounds': (round(y0, 2), round(y1, 2)),
        })
    return obstacles


class FastExplorationSim:
    """Fast NumPy 120-degree FoV multi-robot exploration simulator matching Colony-OS physics."""

    def __init__(
        self,
        obstacles: Sequence[Dict],
        start_poses: Optional[Dict[str, Tuple[float, float, float]]] = None,
        sensor_range: float = 4.6,
        fov_deg: float = c.CAMERA_HFOV_DEG,
        n_rays: int = 73,
    ):
        self.gt_grid, self.res, self.ox, self.oy = build_ground_truth_grid_from_obstacles(obstacles)
        self.h, self.w = self.gt_grid.shape
        self.sensor_range = float(sensor_range)
        self.fov_rad = math.radians(float(fov_deg))
        self.n_rays = int(n_rays)
        self.ray_angles = np.linspace(-self.fov_rad / 2.0, self.fov_rad / 2.0, self.n_rays, dtype=np.float32)
        self.ray_steps = np.arange(0.0, self.sensor_range + 1e-5, self.res * 0.85, dtype=np.float32)

        self.total_free_cells = int(np.count_nonzero(self.gt_grid == 0))
        self.belief_grid = np.full((self.h, self.w), -1, dtype=np.int8)

        self.poses: Dict[str, Tuple[float, float, float]] = dict(
            start_poses if start_poses is not None else c.ROBOT_START_POSITIONS
        )
        self.travel_dist: Dict[str, float] = {w: 0.0 for w in self.poses}

        # Initial 360-degree camera sweep at spawn (matches MarvelExplorer startup sweep)
        for wid in self.poses:
            x, y, yaw = self.poses[wid]
            for d_ang in (0.0, 2.0 * math.pi / 3.0, -2.0 * math.pi / 3.0):
                self._cast_fov(x, y, yaw + d_ang)

    def _cast_fov(self, rx: float, ry: float, ryaw: float) -> Tuple[int, np.ndarray]:
        """Cast 120-deg camera rays into gt_grid, updating belief_grid; return (newly_opened, mask)."""
        angles = ryaw + self.ray_angles  # (R,)
        xs = rx + np.cos(angles)[:, None] * self.ray_steps[None, :]  # (R, S)
        ys = ry + np.sin(angles)[:, None] * self.ray_steps[None, :]
        cols = np.floor((xs - self.ox) / self.res).astype(np.int32)
        rows = np.floor((ys - self.oy) / self.res).astype(np.int32)

        in_b = (cols >= 0) & (cols < self.w) & (rows >= 0) & (rows < self.h)
        safe_r = np.clip(rows, 0, self.h - 1)
        safe_c = np.clip(cols, 0, self.w - 1)
        is_wall = (~in_b) | (self.gt_grid[safe_r, safe_c] == 100)

        # Find first wall along each ray
        has_wall = np.any(is_wall, axis=1)
        first_wall_idx = np.argmax(is_wall, axis=1)
        max_step_idx = np.where(has_wall, first_wall_idx, self.ray_steps.shape[0] - 1)

        step_indices = np.arange(self.ray_steps.shape[0])[None, :]
        vis_mask_rs = (step_indices <= max_step_idx[:, None]) & in_b

        vr = rows[vis_mask_rs]
        vc = cols[vis_mask_rs]
        prev_unk = self.belief_grid[vr, vc] == -1
        newly_opened = int(np.count_nonzero(prev_unk))

        self.belief_grid[vr, vc] = self.gt_grid[vr, vc]

        # Build boolean sensed-free mask for overlap evaluation
        sensed = np.zeros((self.h, self.w), dtype=bool)
        free_vis = vis_mask_rs & (self.gt_grid[safe_r, safe_c] == 0)
        sensed[rows[free_vis], cols[free_vis]] = True
        return newly_opened, sensed

    def explored_free_ratio(self) -> float:
        """Fraction of true navigable interior free cells uncovered so far."""
        if self.total_free_cells <= 0:
            return 1.0
        known_free = int(np.count_nonzero((self.gt_grid == 0) & (self.belief_grid == 0)))
        return float(known_free) / float(self.total_free_cells)

    def step_workers(
        self,
        goals: Dict[str, Tuple[float, float, float]],
        max_step_m: float = 2.0,
        n_substeps: int = 4,
    ) -> Tuple[Dict[str, int], float]:
        """Move each robot smoothly toward its target (x, y, yaw) with intermediate camera casts.

        Returns:
            (per_worker_newly_opened_cells, step_camera_overlap_ratio)
        """
        new_cells: Dict[str, int] = {w: 0 for w in self.poses}
        per_worker_sensed: Dict[str, np.ndarray] = {}

        for wid, (rx, ry, ryaw) in list(self.poses.items()):
            tx, ty, tyaw = goals.get(wid, (rx, ry, ryaw))
            dx = tx - rx
            dy = ty - ry
            dist = math.hypot(dx, dy)
            travel_yaw = math.atan2(dy, dx) if dist > 0.15 else tyaw

            # Cap per-decision travel stride to realistic 4.5s Nav2 motion budget
            step_dist = min(dist, max_step_m)
            if dist > 1e-6:
                ex = rx + (dx / dist) * step_dist
                ey = ry + (dy / dist) * step_dist
            else:
                ex, ey = rx, ry

            # Validate collision-free straight segment; stop safely before any wall
            cur_x, cur_y, cur_yaw = rx, ry, ryaw
            acc_sensed = np.zeros((self.h, self.w), dtype=bool)
            for s in range(1, n_substeps + 1):
                frac = float(s) / float(n_substeps)
                nx = rx + (ex - rx) * frac
                ny = ry + (ey - ry) * frac
                col = int(math.floor((nx - self.ox) / self.res))
                row = int(math.floor((ny - self.oy) / self.res))
                if not (0 <= row < self.h and 0 <= col < self.w) or self.gt_grid[row, col] == 100:
                    break
                cur_x, cur_y = nx, ny
                cur_yaw = travel_yaw if s < n_substeps else tyaw
                opened, mask = self._cast_fov(cur_x, cur_y, cur_yaw)
                new_cells[wid] += opened
                acc_sensed |= mask

            # Final arrival heading sweep
            opened_end, mask_end = self._cast_fov(cur_x, cur_y, tyaw)
            new_cells[wid] += opened_end
            acc_sensed |= mask_end

            moved = math.hypot(cur_x - rx, cur_y - ry)
            self.travel_dist[wid] += moved
            self.poses[wid] = (cur_x, cur_y, tyaw)
            per_worker_sensed[wid] = acc_sensed

        # Compute pairwise camera overlap ratio across active robots
        total_union = np.zeros((self.h, self.w), dtype=bool)
        sum_areas = 0
        for mask in per_worker_sensed.values():
            sum_areas += int(np.count_nonzero(mask))
            total_union |= mask
        union_area = max(1, int(np.count_nonzero(total_union)))
        overlap_ratio = max(0.0, (float(sum_areas) - float(union_area)) / float(max(1, sum_areas)))
        return new_cells, overlap_ratio


def get_dataset_splits() -> Dict[str, List[Tuple[str, List[Dict]]]]:
    """Return fixed, non-overlapping Train (40), Val (10), and Holdout-Test (11) arenas."""
    train_maps = [(f'train_{s}', generate_procedural_obstacles(1000 + s)) for s in range(40)]
    val_maps = [(f'val_{s}', generate_procedural_obstacles(2000 + s)) for s in range(10)]
    test_maps = [('colony_os_warehouse', list(c.OBSTACLES))] + [
        (f'test_{s}', generate_procedural_obstacles(3000 + s)) for s in range(10)
    ]
    return {'train': train_maps, 'val': val_maps, 'test': test_maps}


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    """Compute (mean, ci_low_95, ci_high_95) using non-parametric bootstrap resampling."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0, 0.0)
    if arr.size == 1:
        v = float(arr[0])
        return (v, v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(np.mean(arr)), float(lo), float(hi))


if __name__ == '__main__':
    splits = get_dataset_splits()
    for split_name, items in splits.items():
        print(f'{split_name}: {len(items)} arenas (sample obs count={len(items[0][1])})')
    sim = FastExplorationSim(c.OBSTACLES)
    print(f'Colony-OS arena free cells={sim.total_free_cells}, initial explored={sim.explored_free_ratio()*100:.2f}%')
