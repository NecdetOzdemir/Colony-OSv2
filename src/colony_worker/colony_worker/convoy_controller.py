"""
convoy_controller.py - Pure-Python Leader-Follower trail & Pure-Pursuit convoy controller.

Allows multi-robot DELIVER coalitions to traverse narrow corridors and bypass floor
obstacles (such as unpicked boxes or shelf corners) cohesively along a single shared
trajectory without splitting lanes or triggering Nav2 teammate-costmap deadlocks.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

TRAIL_SAMPLE_DIST: float = 0.05
TRAIL_MAX_POINTS: int = 800
LOOKAHEAD_DIST: float = 0.50

SLOT_SPACING_TWO: float = 0.60
SLOT_SPACING_THREE: float = 0.58

MAX_LINEAR_VEL: float = 0.48
MAX_ANGULAR_VEL: float = 1.75
HEADING_DEADBAND: float = 0.05
IN_PLACE_TURN_ANGLE: float = 1.25

PEER_FILTER_RADIUS: float = 0.28
PEER_HARD_STOP_DIST: float = 0.32
PEER_SLOW_DIST: float = 0.46
PEER_SIDE_REPULSE_DIST: float = 0.32

LIDAR_OFFSET_X: float = 0.050
LIDAR_STOP_DIST: float = 0.22
LIDAR_REPULSE_DIST: float = 0.36

DIRECT_DELIVERY_RADIUS: float = 2.80
FINAL_ARRIVAL_TOL: float = 0.30


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians into [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp float value into [lo, hi]."""
    return max(lo, min(hi, value))


class LeaderTrail:
    """Arc-length-parameterized polyline recording the convoy leader's traversed path."""

    def __init__(
        self,
        sample_dist: float = TRAIL_SAMPLE_DIST,
        max_points: int = TRAIL_MAX_POINTS,
    ):
        self.sample_dist = float(sample_dist)
        self.max_points = int(max_points)
        self.points: List[Tuple[float, float]] = []
        self._last_pose: Optional[Tuple[float, float]] = None
        self._last_t: Optional[float] = None
        self.leader_speed: float = 0.0

    def reset(self, start_x: float, start_y: float, t_now: float = 0.0) -> None:
        """Initialize trail with the leader's starting position."""
        pt = (float(start_x), float(start_y))
        self.points = [pt]
        self._last_pose = pt
        self._last_t = float(t_now)
        self.leader_speed = 0.0

    def update(self, lx: float, ly: float, t_now: float) -> None:
        """Append breadcrumb when leader moves >= sample_dist and estimate speed."""
        lx = float(lx)
        ly = float(ly)
        t_now = float(t_now)

        if not self.points:
            self.reset(lx, ly, t_now)
            return

        if self._last_pose is not None and self._last_t is not None:
            dt = t_now - self._last_t
            if dt >= 0.04:
                inst_v = math.hypot(lx - self._last_pose[0], ly - self._last_pose[1]) / dt
                inst_v = clamp(inst_v, 0.0, MAX_LINEAR_VEL)
                self.leader_speed = 0.65 * self.leader_speed + 0.35 * inst_v
                self._last_pose = (lx, ly)
                self._last_t = t_now

        px, py = self.points[-1]
        if math.hypot(lx - px, ly - py) >= self.sample_dist:
            self.points.append((lx, ly))
            if len(self.points) > self.max_points:
                del self.points[:-self.max_points]

    def total_length(self) -> float:
        """Return total arc length of the recorded trail."""
        if len(self.points) < 2:
            return 0.0
        total = 0.0
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:]):
            total += math.hypot(x1 - x0, y1 - y0)
        return total

    def project_and_lookahead(
        self,
        mx: float,
        my: float,
        lookahead_dist: float = LOOKAHEAD_DIST,
    ) -> Tuple[float, float, float, float]:
        """Project (mx, my) onto the trail and return (s_from_leader, d_cross, look_x, look_y).

        s_from_leader is the arc-length remaining along the trail from the closest
        projection point to the leader's latest pose (points[-1]).
        """
        if not self.points:
            return 0.0, 0.0, mx, my

        if len(self.points) == 1:
            lx, ly = self.points[0]
            dist = math.hypot(lx - mx, ly - my)
            return dist, 0.0, lx, ly

        # Precompute cumulative arc-length from trail start (index 0)
        cum_s: List[float] = [0.0]
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:]):
            cum_s.append(cum_s[-1] + math.hypot(x1 - x0, y1 - y0))
        total_s = cum_s[-1]

        best_d2 = float('inf')
        best_s = 0.0
        for i in range(len(self.points) - 1):
            x0, y0 = self.points[i]
            x1, y1 = self.points[i + 1]
            dx = x1 - x0
            dy = y1 - y0
            seg_len2 = dx * dx + dy * dy
            if seg_len2 <= 1e-12:
                t = 0.0
            else:
                t = clamp(((mx - x0) * dx + (my - y0) * dy) / seg_len2, 0.0, 1.0)
            qx = x0 + t * dx
            qy = y0 + t * dy
            d2 = (mx - qx) ** 2 + (my - qy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_s = cum_s[i] + t * math.sqrt(seg_len2)

        d_cross = math.sqrt(best_d2)
        s_from_leader = max(0.0, total_s - best_s)
        if best_s <= 0.05 and d_cross > 0.25:
            # Follower has not entered trail start yet: steer smoothly into trail entry
            return s_from_leader + d_cross, d_cross, self.points[0][0], self.points[0][1]
        target_s = min(total_s, best_s + max(0.05, float(lookahead_dist)))
        look_x, look_y = self._point_at_s(cum_s, target_s)
        return s_from_leader, d_cross, look_x, look_y

    def _point_at_s(self, cum_s: List[float], target_s: float) -> Tuple[float, float]:
        if target_s <= 0.0:
            return self.points[0]
        if target_s >= cum_s[-1]:
            return self.points[-1]
        for i in range(len(cum_s) - 1):
            if cum_s[i] <= target_s <= cum_s[i + 1]:
                span = cum_s[i + 1] - cum_s[i]
                if span <= 1e-9:
                    return self.points[i + 1]
                ratio = (target_s - cum_s[i]) / span
                x0, y0 = self.points[i]
                x1, y1 = self.points[i + 1]
                return (x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0))
        return self.points[-1]


def compute_non_peer_lidar_clearance(
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    robot_pose: Tuple[float, float, float],
    coalition_peer_poses: Sequence[Tuple[float, float]],
    peer_filter_radius: float = PEER_FILTER_RADIUS,
) -> Tuple[float, float, float]:
    """Return (d_center, d_left, d_right) closest non-peer obstacle distances in front sector.

    Laser hits falling within peer_filter_radius of any coalition teammate center are
    masked out so followers never mistake their own convoy partners for blocking walls.
    """
    if not ranges or angle_increment == 0.0:
        return (range_max, range_max, range_max)

    mx, my, myaw = robot_pose
    cos_y = math.cos(myaw)
    sin_y = math.sin(myaw)
    scan_x = mx + LIDAR_OFFSET_X * cos_y
    scan_y = my + LIDAR_OFFSET_X * sin_y
    r2_thresh = peer_filter_radius * peer_filter_radius

    d_center = float(range_max)
    d_left = float(range_max)
    d_right = float(range_max)

    max_sector = math.radians(70.0)
    center_sector = math.radians(26.0)
    side_min = math.radians(6.0)

    for idx, dist in enumerate(ranges):
        if not math.isfinite(dist) or dist < range_min or dist > range_max:
            continue
        ang = wrap_angle(angle_min + idx * angle_increment)
        if abs(ang) > max_sector:
            continue

        # Only spend trig work for potentially close hits (< 1.2 m)
        if dist < 1.2 and coalition_peer_poses:
            world_ang = myaw + ang
            hx = scan_x + dist * math.cos(world_ang)
            hy = scan_y + dist * math.sin(world_ang)
            is_peer_hit = False
            for px, py in coalition_peer_poses:
                if (hx - px) ** 2 + (hy - py) ** 2 <= r2_thresh:
                    is_peer_hit = True
                    break
            if is_peer_hit:
                continue

        if abs(ang) <= center_sector and dist < d_center:
            d_center = dist
        if side_min <= ang <= max_sector and dist < d_left:
            d_left = dist
        elif -max_sector <= ang <= -side_min and dist < d_right:
            d_right = dist

    return (d_center, d_left, d_right)


def desired_slot_distance(rank: int, coalition_size: int) -> float:
    """Target arc-length distance behind convoy leader for follower at given rank."""
    if rank <= 0:
        return 0.0
    if coalition_size <= 2:
        return SLOT_SPACING_TWO * rank
    return SLOT_SPACING_THREE * rank


def compute_leader_speed_limit(
    leader_pose: Tuple[float, float],
    follower_poses: Sequence[Tuple[float, float]],
    delivery_goal: Tuple[float, float],
    coalition_size: int,
) -> float:
    """Compute smooth Nav2 SpeedLimit (m/s) for the convoy leader.

    Returns 0.0 (Nav2 unlimited / full cruise speed) whenever the coalition stays within
    its natural formation span (1.15m for 2-robot, 1.70m for 3-robot) so the leader pulls
    away immediately at full speed instead of crawling during lineup, and tapers smoothly
    to 0.20-0.22 m/s only if a follower falls far behind around a corner.
    """
    if not follower_poses or coalition_size < 2:
        return 0.0

    lx, ly = leader_pose
    gx, gy = delivery_goal
    if math.hypot(lx - gx, ly - gy) <= 2.2:
        return 0.0

    max_sep = max(math.hypot(lx - fx, ly - fy) for fx, fy in follower_poses)

    if coalition_size == 2:
        s_full, s_crawl, v_crawl = 1.15, 2.00, 0.22
    else:
        s_full, s_crawl, v_crawl = 1.70, 2.60, 0.20

    if max_sep <= s_full:
        return 0.0
    if max_sep >= s_crawl:
        return v_crawl

    leader_cruise = 0.44
    ratio = (max_sep - s_full) / (s_crawl - s_full)
    return round(leader_cruise - ratio * (leader_cruise - v_crawl), 3)


def compute_follower_cmd(
    mx: float,
    my: float,
    myaw: float,
    rank: int,
    coalition_size: int,
    trail: LeaderTrail,
    coalition_peer_poses: Dict[str, Tuple[float, float]],
    predecessor_id: str,
    final_target: Tuple[float, float],
    leader_pose: Tuple[float, float],
    leader_in_delivery_zone: bool,
    lidar_clearances: Tuple[float, float, float],
    is_direct_final: bool,
) -> Tuple[float, float, bool, bool]:
    """Compute smooth (vx, wz, reached_final, is_direct_final) command for a convoy follower.

    Follows the leader's exact obstacle-free trail through corridors and around floor
    boxes, then transitions cleanly to its final delivery offset once past the shelves.
    """
    fx, fy = final_target
    lx, ly = leader_pose
    dist_final = math.hypot(fx - mx, fy - my)

    # Transition to direct final offset once within open Home Base bay
    direct = is_direct_final or (
        dist_final <= DIRECT_DELIVERY_RADIUS
        and (leader_in_delivery_zone or math.hypot(lx - fx, ly - fy) <= DIRECT_DELIVERY_RADIUS)
    )

    if direct and (
        dist_final <= FINAL_ARRIVAL_TOL
        or (leader_in_delivery_zone and dist_final <= 0.48)
    ):
        return (0.0, 0.0, True, True)

    d_slot = desired_slot_distance(rank, coalition_size)

    if direct:
        target_x, target_y = fx, fy
        v_base = clamp(0.85 * dist_final, 0.14, MAX_LINEAR_VEL)
    elif rank >= 2 and trail.total_length() < 0.70 and predecessor_id in coalition_peer_poses:
        # Clean rank-ordered lineup during initial pull-away: Rank 2 queues smoothly behind
        # Rank 1 instead of racing Rank 1 for trail.points[0] inside the gather triangle.
        pred_x, pred_y = coalition_peer_poses[predecessor_id]
        target_x, target_y = pred_x, pred_y
        pred_gap = math.hypot(pred_x - mx, pred_y - my) - SLOT_SPACING_THREE
        v_base = clamp(max(trail.leader_speed, 0.18) + 0.85 * pred_gap, 0.0, MAX_LINEAR_VEL)
    else:
        s_from_leader, d_cross, target_x, target_y = trail.project_and_lookahead(
            mx, my, lookahead_dist=LOOKAHEAD_DIST
        )
        # If trail hasn't started moving yet, pull gently toward leader's starting wake
        if len(trail.points) < 2:
            s_gap = math.hypot(lx - mx, ly - my) - d_slot
        else:
            s_gap = (s_from_leader + 0.30 * d_cross) - d_slot

        if s_gap <= 0.02 and trail.leader_speed < 0.02 and not leader_in_delivery_zone:
            v_base = 0.0
        else:
            v_base = clamp(trail.leader_speed + 0.95 * s_gap, 0.0, MAX_LINEAR_VEL)

    alpha = wrap_angle(math.atan2(target_y - my, target_x - mx) - myaw)

    # Pure-Pursuit heading control with in-place turn for large initial alignment errors
    if abs(alpha) > IN_PLACE_TURN_ANGLE:
        v_cmd = 0.0
        wz_cmd = clamp(1.5 * alpha, -1.25, 1.25)
    else:
        v_cmd = v_base * max(0.0, math.cos(alpha))
        if abs(alpha) < HEADING_DEADBAND:
            wz_cmd = 0.0
        else:
            wz_cmd = clamp(1.9 * alpha, -MAX_ANGULAR_VEL, MAX_ANGULAR_VEL)

    # Coalition peer frontal braking & close-side repulsion (keeps sep >= 0.32 m > 0.22 m)
    head_x = math.cos(myaw)
    head_y = math.sin(myaw)
    front_peer_min = float('inf')
    side_repulse_wz = 0.0

    for peer_id, (px, py) in coalition_peer_poses.items():
        dx = px - mx
        dy = py - my
        dist = math.hypot(dx, dy)
        if dist <= 1e-6:
            continue
        forward_cos = (dx * head_x + dy * head_y) / dist
        if forward_cos > 0.25 or peer_id == predecessor_id:
            if forward_cos > 0.15 and dist < front_peer_min:
                front_peer_min = dist
        if dist < PEER_SIDE_REPULSE_DIST:
            peer_ang = wrap_angle(math.atan2(dy, dx) - myaw)
            push_dir = -1.0 if peer_ang >= 0.0 else 1.0
            strength = (PEER_SIDE_REPULSE_DIST - dist) / PEER_SIDE_REPULSE_DIST
            side_repulse_wz += push_dir * 0.75 * strength

    if front_peer_min <= PEER_HARD_STOP_DIST:
        v_cmd = 0.0
        if abs(alpha) < 0.35:
            wz_cmd = 0.0
    elif front_peer_min < PEER_SLOW_DIST:
        scale = (front_peer_min - PEER_HARD_STOP_DIST) / (PEER_SLOW_DIST - PEER_HARD_STOP_DIST)
        v_cmd *= clamp(scale, 0.0, 1.0)

    # Short-range non-peer lidar safety shield (shelves, walls, unpicked floor boxes)
    d_center, d_left, d_right = lidar_clearances
    lidar_repulse_wz = 0.0
    if d_left < LIDAR_REPULSE_DIST:
        lidar_repulse_wz -= 0.70 * ((LIDAR_REPULSE_DIST - d_left) / LIDAR_REPULSE_DIST)
    if d_right < LIDAR_REPULSE_DIST:
        lidar_repulse_wz += 0.70 * ((LIDAR_REPULSE_DIST - d_right) / LIDAR_REPULSE_DIST)

    if d_center <= LIDAR_STOP_DIST:
        v_cmd = 0.0
        if d_left > d_right + 0.05:
            turn_dir = 1.0
        elif d_right > d_left + 0.05:
            turn_dir = -1.0
        else:
            turn_dir = 1.0 if alpha >= 0.0 else -1.0
        wz_cmd = turn_dir * 0.85
    else:
        if d_center < LIDAR_REPULSE_DIST:
            c_scale = (d_center - LIDAR_STOP_DIST) / (LIDAR_REPULSE_DIST - LIDAR_STOP_DIST)
            v_cmd *= clamp(c_scale, 0.15, 1.0)
        wz_cmd = clamp(wz_cmd + side_repulse_wz + lidar_repulse_wz, -MAX_ANGULAR_VEL, MAX_ANGULAR_VEL)

    # Suppress tiny stationary angular twitch (prevents sustained oscillation)
    if v_cmd < 0.015 and abs(wz_cmd) < 0.20:
        wz_cmd = 0.0

    return (round(v_cmd, 4), round(wz_cmd, 4), False, direct)


def should_fallback_convoy_to_nav2(
    cur_pos: Tuple[float, float],
    anchor_pos: Optional[Tuple[float, float]],
    elapsed_sec: float,
    expects_motion: bool,
    min_net_m: float = 0.45,
    timeout_sec: float = 15.0,
) -> Tuple[bool, bool]:
    """Return (fallback_to_nav2, reset_anchor) to rescue oscillating convoy followers."""
    if not expects_motion or anchor_pos is None:
        return (False, True)
    net_dist = math.hypot(cur_pos[0] - anchor_pos[0], cur_pos[1] - anchor_pos[1])
    if net_dist >= min_net_m:
        return (False, True)
    if elapsed_sec >= timeout_sec:
        return (True, True)
    return (False, False)
