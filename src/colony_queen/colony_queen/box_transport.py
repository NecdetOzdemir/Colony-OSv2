"""
box_transport.py - Pure-Python smooth box trajectory and shelf non-penetration helper for Colony Queen.
"""

import math
from typing import Dict, Tuple
from colony_config import config as c


def _in_any_expanded_shelf(x: float, y: float, pad: float) -> bool:
    for shelf in c.SHELVES:
        sx_min, sx_max = shelf['x_bounds']
        sy_min, sy_max = shelf['y_bounds']
        if (sx_min - pad) < x < (sx_max + pad) and (sy_min - pad) < y < (sy_max + pad):
            return True
    return False


def project_outside_shelves_and_bounds(
    x: float,
    y: float,
    box_size: float,
    safety_margin: float = 0.05,
) -> Tuple[float, float]:
    """Clamp box center within warehouse bounds and outside all shelf AABBs."""
    half = float(box_size) / 2.0
    pad = half + safety_margin

    wx_min, wx_max = c.WAREHOUSE_X_BOUNDS
    wy_min, wy_max = c.WAREHOUSE_Y_BOUNDS
    ox = max(wx_min + pad, min(wx_max - pad, float(x)))
    oy = max(wy_min + pad, min(wy_max - pad, float(y)))
    px, py = ox, oy

    for _ in range(4):
        moved = False
        for shelf in c.SHELVES:
            sx_min, sx_max = shelf['x_bounds']
            sy_min, sy_max = shelf['y_bounds']
            ex_min = sx_min - pad
            ex_max = sx_max + pad
            ey_min = sy_min - pad
            ey_max = sy_max + pad

            if ex_min < px < ex_max and ey_min < py < ey_max:
                d_left = px - ex_min
                d_right = ex_max - px
                d_bottom = py - ey_min
                d_top = ey_max - py
                min_d = min(d_left, d_right, d_bottom, d_top)
                if min_d == d_bottom:
                    py = ey_min
                elif min_d == d_top:
                    py = ey_max
                elif min_d == d_left:
                    px = ex_min
                else:
                    px = ex_max
                moved = True
        px = max(wx_min + pad, min(wx_max - pad, px))
        py = max(wy_min + pad, min(wy_max - pad, py))
        if not moved:
            break

    # Resolve multi-wall L-corner / T-junction ping-pong by sampling exterior faces & corners
    if _in_any_expanded_shelf(px, py, pad):
        candidates = []
        for shelf in c.SHELVES:
            sx_min, sx_max = shelf['x_bounds']
            sy_min, sy_max = shelf['y_bounds']
            ex_min, ex_max = sx_min - pad, sx_max + pad
            ey_min, ey_max = sy_min - pad, sy_max + pad
            if not (ex_min - 1.0 <= ox <= ex_max + 1.0 and ey_min - 1.0 <= oy <= ey_max + 1.0):
                continue
            for cx, cy in (
                (ex_min, oy), (ex_max, oy), (ox, ey_min), (ox, ey_max),
                (ex_min, py), (ex_max, py), (px, ey_min), (px, ey_max),
                (ex_min, ey_min), (ex_min, ey_max), (ex_max, ey_min), (ex_max, ey_max),
            ):
                cx_c = max(wx_min + pad, min(wx_max - pad, cx))
                cy_c = max(wy_min + pad, min(wy_max - pad, cy))
                if not _in_any_expanded_shelf(cx_c, cy_c, pad):
                    candidates.append((cx_c, cy_c))
        if candidates:
            px, py = min(candidates, key=lambda pt: math.hypot(pt[0] - ox, pt[1] - oy))

    return (px, py)


class SmoothBoxCarrier:
    """Rate-limited, shelf-safe 3D trajectory interpolator for carried boxes."""

    def __init__(self):
        # box_id -> (x, y, z, last_t)
        self._states: Dict[str, Tuple[float, float, float, float]] = {}
        self._pinned_ticks: Dict[str, int] = {}

    def init_box(self, box_id: str, x: float, y: float, box_size: float, t_now: float):
        """Register initial floor pose of a discovered/picked-up box."""
        cx, cy = project_outside_shelves_and_bounds(x, y, box_size)
        self._states[box_id] = (cx, cy, float(box_size) / 2.0, float(t_now))
        self._pinned_ticks[box_id] = 0

    def step(
        self,
        box_id: str,
        target_x: float,
        target_y: float,
        box_size: float,
        t_now: float,
        max_xy_speed: float = 1.00,
        max_step_xy: float = 0.10,
        max_z_speed: float = 1.10,
    ) -> Tuple[float, float, float]:
        """Advance box smoothly toward clamped coalition centroid and lift height."""
        goal_x, goal_y = project_outside_shelves_and_bounds(target_x, target_y, box_size)
        # Bottom face hovers at z=0.36m, staying 20cm above the 0.16m RGB-D cameras
        lift_z = 0.36 + (float(box_size) / 2.0)

        if box_id not in self._states:
            self._states[box_id] = (goal_x, goal_y, lift_z, float(t_now))
            self._pinned_ticks[box_id] = 0
            return goal_x, goal_y, lift_z

        cur_x, cur_y, cur_z, last_t = self._states[box_id]
        dt = max(0.01, min(0.10, float(t_now) - last_t))

        dx = goal_x - cur_x
        dy = goal_y - cur_y
        dist = math.hypot(dx, dy)
        step_limit = min(max_xy_speed * dt, max_step_xy)
        if dist > step_limit and dist > 1e-9:
            scale = step_limit / dist
            next_x = cur_x + dx * scale
            next_y = cur_y + dy * scale
        else:
            next_x = goal_x
            next_y = goal_y

        next_x, next_y = project_outside_shelves_and_bounds(next_x, next_y, box_size)

        # Escape interior L-wall pins when workers have detoured around a wall and pulled >1.5m away
        moved = math.hypot(next_x - cur_x, next_y - cur_y)
        if dist > 1.5 and moved < 0.01:
            pinned = self._pinned_ticks.get(box_id, 0) + 1
            if pinned >= 10:
                next_x, next_y = goal_x, goal_y
                pinned = 0
            self._pinned_ticks[box_id] = pinned
        else:
            self._pinned_ticks[box_id] = 0

        dz = lift_z - cur_z
        z_limit = max_z_speed * dt
        if abs(dz) > z_limit:
            next_z = cur_z + math.copysign(z_limit, dz)
        else:
            next_z = lift_z

        self._states[box_id] = (next_x, next_y, next_z, float(t_now))
        return next_x, next_y, next_z

    def remove_box(self, box_id: str):
        """Remove tracked box pose state after delivery completion."""
        self._states.pop(box_id, None)
        self._pinned_ticks.pop(box_id, None)
