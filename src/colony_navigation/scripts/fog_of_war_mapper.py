#!/usr/bin/env python3
"""Colony-OS Shared Dynamic Fog-of-War Mapper & Drift-Free TF Broadcaster.

Starts with a 100% dark (UNKNOWN = -1) global OccupancyGrid on /map and uncovers
FREE (0) and OCCUPIED (100) space in real time using each robot's constrained
120-degree RGB-D depth camera. Also computes and publishes exact map -> {w}/odom
transforms from Gazebo pose truth + wheel odometry so Nav2 and RViz operate
with zero SLAM drift.
"""

from collections import deque
import math
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from colony_config import config as c
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import MapMetaData, OccupancyGrid, Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray


def compute_map_to_odom_transform(
    world_pose: Tuple[float, float, float],
    odom_pose: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Compute exact 2D rigid transform T(map -> odom) = T(map -> base) * inv(T(odom -> base))."""
    gx, gy, gyaw = world_pose
    ox, oy, oyaw = odom_pose
    dyaw = math.atan2(math.sin(gyaw - oyaw), math.cos(gyaw - oyaw))
    cos_d = math.cos(dyaw)
    sin_d = math.sin(dyaw)
    tx = gx - (ox * cos_d - oy * sin_d)
    ty = gy - (ox * sin_d + oy * cos_d)
    return (tx, ty, dyaw)


def interpolate_pose_from_history(
    history: Sequence[Tuple[float, float, float, float]],
    target_t: float,
) -> Tuple[Optional[Tuple[float, float, float]], float]:
    """Interpolate (x, y, yaw) at target_t from timestamped pose history and estimate |wz|.

    Returns:
        (pose_or_none, abs_yaw_rate_rad_s)
    """
    if not history:
        return None, 0.0
    if len(history) == 1:
        _, x, y, yaw = history[0]
        return (x, y, yaw), 0.0

    # Estimate local yaw rate around the closest pair
    if target_t <= history[0][0]:
        t0, x0, y0, yaw0 = history[0]
        t1, _, _, yaw1 = history[1]
        dt = max(1e-3, t1 - t0)
        wz = abs(math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))) / dt
        return (x0, y0, yaw0), wz

    if target_t >= history[-1][0]:
        t0, _, _, yaw0 = history[-2]
        t1, x1, y1, yaw1 = history[-1]
        dt = max(1e-3, t1 - t0)
        wz = abs(math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))) / dt
        return (x1, y1, yaw1), wz

    # Walk backwards (target_t is almost always near the tail)
    for idx in range(len(history) - 1, 0, -1):
        t0, x0, y0, yaw0 = history[idx - 1]
        t1, x1, y1, yaw1 = history[idx]
        if t0 <= target_t <= t1:
            dt = max(1e-6, t1 - t0)
            alpha = (target_t - t0) / dt
            dyaw = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
            x = x0 + alpha * (x1 - x0)
            y = y0 + alpha * (y1 - y0)
            yaw = math.atan2(math.sin(yaw0 + alpha * dyaw), math.cos(yaw0 + alpha * dyaw))
            wz = abs(dyaw) / max(1e-3, dt)
            return (x, y, yaw), wz

    _, x, y, yaw = history[-1]
    return (x, y, yaw), 0.0


def extract_depth_band_meters(msg: Image, upper_band: bool = True) -> Optional[np.ndarray]:
    """Decode ROS 2 depth Image (32FC1 or 16UC1) without cv_bridge and extract wall-height band.

    Samples rows strictly above the optical horizon (rows ~41%..47% from top, i.e.,
    +5 deg to +11 deg elevation) so rays hit all 1.5m walls cleanly while never
    touching the flat warehouse floor, peer robots, or floor boxes even under pitch.
    """
    width = int(msg.width)
    height = int(msg.height)
    if width <= 0 or height <= 0 or not msg.data:
        return None

    enc = (msg.encoding or '').lower()
    if '32fc1' in enc:
        arr = np.frombuffer(msg.data, dtype=np.float32)
        if arr.size < width * height:
            return None
        depth = arr[: width * height].reshape(height, width)
    elif '16uc1' in enc:
        arr = np.frombuffer(msg.data, dtype=np.uint16)
        if arr.size < width * height:
            return None
        depth = arr[: width * height].reshape(height, width).astype(np.float32) * 0.001
    else:
        return None

    if upper_band and height >= 32:
        # Rows above horizon: for 240px height -> rows [98..112] (+5 deg .. +11 deg)
        r0 = max(0, int(height * 0.41))
        r1 = max(r0 + 2, int(height * 0.47))
    else:
        mid = height // 2
        r0 = max(0, mid - 2)
        r1 = min(height, mid + 2)
    band = depth[r0:r1, :]

    valid = np.where((band > 0.12) & np.isfinite(band), band, np.nan)
    with np.errstate(all='ignore'):
        med = np.nanmedian(valid, axis=0)

    # Columns where >50% of band pixels are +inf indicate open far corridor space
    inf_ratio = np.mean(np.isposinf(band), axis=0)
    med = np.where(inf_ratio >= 0.5, np.inf, med)
    return med.astype(np.float32)


class FogOfWarMap:
    """Pure-NumPy log-odds 2D occupancy grid that starts 100% UNKNOWN (-1)."""

    LO_FREE: float = -0.75
    LO_OCC: float = 0.95
    LO_MIN: float = -4.0
    LO_MAX: float = 4.5
    OCC_THRESH: float = 1.20

    def __init__(
        self,
        x_bounds: Tuple[float, float] = c.WAREHOUSE_X_BOUNDS,
        y_bounds: Tuple[float, float] = c.WAREHOUSE_Y_BOUNDS,
        resolution: float = c.FOG_MAP_RESOLUTION,
        border_pad: float = 0.4,
    ):
        self.resolution = float(resolution)
        self.origin_x = round(float(x_bounds[0]) - border_pad, 4)
        self.origin_y = round(float(y_bounds[0]) - border_pad, 4)
        span_x = (float(x_bounds[1]) + border_pad) - self.origin_x
        span_y = (float(y_bounds[1]) + border_pad) - self.origin_y
        self.width = int(round(span_x / self.resolution))
        self.height = int(round(span_y / self.resolution))

        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self.observed = np.zeros((self.height, self.width), dtype=bool)

        # Precompute interior mask for accurate explored_ratio() metric
        ix0, iy0 = self.world_to_cell(x_bounds[0], y_bounds[0])
        ix1, iy1 = self.world_to_cell(x_bounds[1], y_bounds[1])
        self._interior_slice = (
            slice(max(0, iy0), min(self.height, iy1)),
            slice(max(0, ix0), min(self.width, ix1)),
        )

    def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world meters (x, y) to grid (col, row)."""
        col = int(math.floor((x - self.origin_x) / self.resolution))
        row = int(math.floor((y - self.origin_y) / self.resolution))
        return col, row

    def seed_free_disk(self, cx: float, cy: float, radius: float = 0.45) -> None:
        """Mark a tiny disk under a robot's starting wheels as FREE so Nav2 can initialize."""
        col_c, row_c = self.world_to_cell(cx, cy)
        r_cells = int(math.ceil(radius / self.resolution))
        r0 = max(0, row_c - r_cells)
        r1 = min(self.height, row_c + r_cells + 1)
        c0 = max(0, col_c - r_cells)
        c1 = min(self.width, col_c + r_cells + 1)
        if r0 >= r1 or c0 >= c1:
            return
        yy, xx = np.ogrid[r0:r1, c0:c1]
        mask = ((xx - col_c) ** 2 + (yy - row_c) ** 2) <= (r_cells ** 2)
        sub_obs = self.observed[r0:r1, c0:c1]
        sub_lo = self.log_odds[r0:r1, c0:c1]
        sub_obs[mask] = True
        sub_lo[mask] = np.minimum(sub_lo[mask], -1.0)

    def integrate_depth_row(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        depth_row: np.ndarray,
        hfov_rad: float = c.CAMERA_HFOV_RAD,
        fx: Optional[float] = None,
        cx: Optional[float] = None,
        min_range: float = c.CAMERA_MIN_RANGE,
        max_range: float = c.CAMERA_MAX_RANGE,
        peer_positions: Sequence[Tuple[float, float]] = (),
        peer_mask_radius: float = 0.42,
        camera_offset_x: float = 0.05,
        stride: int = 2,
        mark_obstacles: bool = True,
    ) -> None:
        """Raycast a 1D depth camera row (planar Z-depth in meters) into the Fog-of-War grid."""
        n_cols = int(depth_row.shape[0])
        if n_cols == 0:
            return

        if cx is None or cx <= 0.0:
            cx = (n_cols - 1) / 2.0
        if fx is None or fx <= 0.0:
            fx = (n_cols / 2.0) / math.tan(hfov_rad / 2.0)

        cos_y = math.cos(robot_yaw)
        sin_y = math.sin(robot_yaw)
        cam_x = robot_x + camera_offset_x * cos_y
        cam_y = robot_y + camera_offset_x * sin_y

        us = np.arange(0, n_cols, max(1, int(stride)), dtype=np.float32)
        zs = depth_row[0::max(1, int(stride))]

        # Pinhole horizontal ray angles: u=0 is left (+theta), u=W-1 is right (-theta)
        tan_theta = (cx - us) / fx
        thetas = np.arctan(tan_theta)
        cos_theta = np.cos(thetas)

        # Planar Z-depth -> radial range along each camera ray
        is_inf = np.isposinf(zs)
        is_finite = np.isfinite(zs) & (zs >= min_range)
        radial_raw = np.where(is_finite, zs / np.maximum(cos_theta, 0.2), np.nan)

        hit_mask = is_finite & (radial_raw <= max_range)
        free_only_mask = is_inf | (is_finite & (radial_raw > max_range))
        active_mask = hit_mask | free_only_mask
        if not np.any(active_mask):
            return

        active_thetas = thetas[active_mask]
        active_hits = hit_mask[active_mask]
        # Free trace limit: stop one cell before hit, or trace open rays up to max_range - 0.15m
        free_end_r = np.where(
            active_hits,
            np.maximum(0.0, radial_raw[active_mask] - self.resolution * 0.9),
            max_range - 0.15,
        )
        hit_r = radial_raw[active_mask]

        world_angles = robot_yaw + active_thetas
        ray_dx = np.cos(world_angles)
        ray_dy = np.sin(world_angles)

        # Vectorized ray marching for FREE cells
        step_size = self.resolution * 0.85
        max_steps = int(math.ceil(max_range / step_size))
        dists = np.arange(0.0, max_steps * step_size, step_size, dtype=np.float32)  # (S,)

        # (R, S) ray samples
        valid_steps = dists[None, :] <= free_end_r[:, None]
        xs = cam_x + ray_dx[:, None] * dists[None, :]
        ys = cam_y + ray_dy[:, None] * dists[None, :]

        cols = np.floor((xs - self.origin_x) / self.resolution).astype(np.int32)
        rows = np.floor((ys - self.origin_y) / self.resolution).astype(np.int32)
        in_bounds = (
            valid_steps
            & (cols >= 0)
            & (cols < self.width)
            & (rows >= 0)
            & (rows < self.height)
        )

        free_rows = rows[in_bounds]
        free_cols = cols[in_bounds]
        if free_rows.size > 0:
            # Unique cell indices per frame so overlapping near rays do not over-weight close cells
            flat_free = np.unique(free_rows * self.width + free_cols)
            fr = flat_free // self.width
            fc = flat_free % self.width
            self.observed[fr, fc] = True
            self.log_odds[fr, fc] = np.clip(
                self.log_odds[fr, fc] + self.LO_FREE, self.LO_MIN, self.LO_MAX
            )

        # Mark OCCUPIED endpoints (with teammate masking and angular-rate guard)
        if mark_obstacles and np.any(active_hits):
            hx = cam_x + ray_dx[active_hits] * hit_r[active_hits]
            hy = cam_y + ray_dy[active_hits] * hit_r[active_hits]

            if peer_positions:
                keep = np.ones(hx.shape[0], dtype=bool)
                r2 = peer_mask_radius * peer_mask_radius
                for px, py in peer_positions:
                    keep &= ((hx - px) ** 2 + (hy - py) ** 2) > r2
                hx = hx[keep]
                hy = hy[keep]

            if hx.size > 0:
                hcols = np.floor((hx - self.origin_x) / self.resolution).astype(np.int32)
                hrows = np.floor((hy - self.origin_y) / self.resolution).astype(np.int32)
                valid_h = (
                    (hcols >= 0) & (hcols < self.width)
                    & (hrows >= 0) & (hrows < self.height)
                )
                hrows = hrows[valid_h]
                hcols = hcols[valid_h]
                if hrows.size > 0:
                    flat_occ = np.unique(hrows * self.width + hcols)
                    orr = flat_occ // self.width
                    occ = flat_occ % self.width
                    self.observed[orr, occ] = True
                    self.log_odds[orr, occ] = np.clip(
                        self.log_odds[orr, occ] + self.LO_OCC, self.LO_MIN, self.LO_MAX
                    )

    def to_occupancy_grid_array(self) -> np.ndarray:
        """Return ROS OccupancyGrid int8 array (-1=unknown, 0=free, 100=occupied)."""
        grid = np.full((self.height, self.width), -1, dtype=np.int8)
        obs = self.observed
        grid[obs & (self.log_odds <= self.OCC_THRESH)] = 0
        grid[obs & (self.log_odds > self.OCC_THRESH)] = 100
        return grid

    def explored_ratio(self) -> float:
        """Return fraction of arena interior cells that have been observed."""
        sub = self.observed[self._interior_slice]
        if sub.size == 0:
            return 0.0
        return float(np.count_nonzero(sub)) / float(sub.size)


class FogOfWarMapperNode(Node):
    """ROS 2 node publishing live dynamic /map, drift-free map->{w}/odom TF, and /fov_cones."""

    def __init__(self):
        super().__init__('fog_of_war_mapper')

        self.fow_map = FogOfWarMap()
        self.world_poses: Dict[str, Tuple[float, float, float]] = {}
        self.pose_history: Dict[str, Deque[Tuple[float, float, float, float]]] = {
            w: deque(maxlen=120) for w in c.WORKER_IDS
        }
        self.odom_poses: Dict[str, Tuple[float, float, float]] = {}
        self.camera_intrinsics: Dict[str, Tuple[float, float]] = {}
        self._seeded_workers = set()
        self._last_progress_log = -1.0

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.map_pub = self.create_publisher(OccupancyGrid, c.TOPIC_MAP, map_qos)
        self.fov_pub = self.create_publisher(MarkerArray, c.TOPIC_FOV_MARKERS, 10)
        self.progress_pub = self.create_publisher(Float32, c.TOPIC_EXPLORATION_PROGRESS, 10)
        self.global_tf_pub = self.create_publisher(TFMessage, '/tf', 50)
        self.worker_tf_pubs = {
            w: self.create_publisher(TFMessage, f'/{w}/tf', 50) for w in c.WORKER_IDS
        }

        self.create_subscription(
            TFMessage, '/world/warehouse/pose/info', self._pose_info_callback, 10
        )

        for w in c.WORKER_IDS:
            self.create_subscription(
                Odometry,
                f'/{w}/odom',
                lambda msg, wid=w: self._odom_callback(wid, msg),
                10,
            )
            self.create_subscription(
                CameraInfo,
                f'/{w}/camera/camera_info',
                lambda msg, wid=w: self._camera_info_callback(wid, msg),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                Image,
                f'/{w}/camera/depth_image',
                lambda msg, wid=w: self._depth_callback(wid, msg),
                qos_profile_sensor_data,
            )

        # Publish initial 100% dark map immediately so RViz/Nav2 latch onto /map
        self._publish_map()

        self.tf_timer = self.create_timer(0.05, self._publish_map_odom_tfs)
        self.map_timer = self.create_timer(0.33, self._publish_map)
        self.fov_timer = self.create_timer(0.20, self._publish_fov_cones)

        self.get_logger().info(
            f'FogOfWarMapper online: {self.fow_map.width}x{self.fow_map.height} '
            f'@ {self.fow_map.resolution:.2f}m/cell (starting 100% dark UNKNOWN).'
        )

    @staticmethod
    def _quat_to_yaw(q) -> float:
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    def _pose_info_callback(self, msg: TFMessage) -> None:
        fallback_t = self.get_clock().now().nanoseconds / 1e9
        for t in msg.transforms:
            name = t.child_frame_id.strip('/')
            if name in c.WORKER_IDS:
                x = float(t.transform.translation.x)
                y = float(t.transform.translation.y)
                yaw = self._quat_to_yaw(t.transform.rotation)
                stamp_t = float(t.header.stamp.sec) + float(t.header.stamp.nanosec) * 1e-9
                if stamp_t <= 0.0:
                    stamp_t = fallback_t
                self.world_poses[name] = (x, y, yaw)
                hist = self.pose_history[name]
                if not hist or stamp_t >= hist[-1][0]:
                    hist.append((stamp_t, x, y, yaw))
                if name not in self._seeded_workers:
                    self._seeded_workers.add(name)
                    self.fow_map.seed_free_disk(x, y, radius=0.55)

    def _odom_callback(self, worker_id: str, msg: Odometry) -> None:
        p = msg.pose.pose.position
        yaw = self._quat_to_yaw(msg.pose.pose.orientation)
        self.odom_poses[worker_id] = (float(p.x), float(p.y), yaw)

    def _camera_info_callback(self, worker_id: str, msg: CameraInfo) -> None:
        if len(msg.k) >= 9 and msg.k[0] > 0.0:
            self.camera_intrinsics[worker_id] = (float(msg.k[0]), float(msg.k[2]))

    def _depth_callback(self, worker_id: str, msg: Image) -> None:
        img_t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        hist = self.pose_history.get(worker_id)
        if hist and img_t > 0.0:
            pose, abs_wz = interpolate_pose_from_history(hist, img_t)
        else:
            pose = self.world_poses.get(worker_id)
            abs_wz = 0.0
        if pose is None:
            return

        # Skip obstacle writes during rapid rotation to eliminate diagonal wall smearing
        if abs_wz > 1.05:
            return

        depth_row = extract_depth_band_meters(msg, upper_band=True)
        if depth_row is None:
            return

        fx, cx = self.camera_intrinsics.get(worker_id, (0.0, 0.0))
        peers = [
            (px, py) for w, (px, py, _) in self.world_poses.items() if w != worker_id
        ]
        self.fow_map.integrate_depth_row(
            robot_x=pose[0],
            robot_y=pose[1],
            robot_yaw=pose[2],
            depth_row=depth_row,
            hfov_rad=c.CAMERA_HFOV_RAD,
            fx=fx if fx > 0.0 else None,
            cx=cx if cx > 0.0 else None,
            min_range=c.CAMERA_MIN_RANGE,
            max_range=min(c.CAMERA_MAX_RANGE, 4.6),
            peer_positions=peers,
            mark_obstacles=(abs_wz <= 0.70),
        )

    def _publish_map_odom_tfs(self) -> None:
        stamp = self.get_clock().now().to_msg()
        global_transforms: List[TransformStamped] = []

        for w in c.WORKER_IDS:
            world_p = self.world_poses.get(w)
            if world_p is None:
                continue
            odom_p = self.odom_poses.get(w, (0.0, 0.0, 0.0))
            tx, ty, dyaw = compute_map_to_odom_transform(world_p, odom_p)

            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = 'map'
            tf_msg.child_frame_id = f'{w}/odom'
            tf_msg.transform.translation.x = float(tx)
            tf_msg.transform.translation.y = float(ty)
            tf_msg.transform.translation.z = 0.0
            tf_msg.transform.rotation.z = math.sin(dyaw / 2.0)
            tf_msg.transform.rotation.w = math.cos(dyaw / 2.0)

            self.worker_tf_pubs[w].publish(TFMessage(transforms=[tf_msg]))
            global_transforms.append(tf_msg)

        if global_transforms:
            self.global_tf_pub.publish(TFMessage(transforms=global_transforms))

    def _publish_map(self) -> None:
        now = self.get_clock().now().to_msg()
        grid = self.fow_map.to_occupancy_grid_array()

        msg = OccupancyGrid()
        msg.header.stamp = now
        msg.header.frame_id = 'map'
        msg.info = MapMetaData()
        msg.info.map_load_time = now
        msg.info.resolution = float(self.fow_map.resolution)
        msg.info.width = int(self.fow_map.width)
        msg.info.height = int(self.fow_map.height)
        msg.info.origin.position.x = float(self.fow_map.origin_x)
        msg.info.origin.position.y = float(self.fow_map.origin_y)
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.ravel().tolist()
        self.map_pub.publish(msg)

        ratio = self.fow_map.explored_ratio()
        self.progress_pub.publish(Float32(data=float(ratio * 100.0)))
        if abs(ratio - self._last_progress_log) >= 0.05:
            self._last_progress_log = ratio
            self.get_logger().info(f'[FogOfWar] Arena explored: {ratio * 100.0:.1f}%')

    def _publish_fov_cones(self) -> None:
        now = self.get_clock().now().to_msg()
        colors = {
            'worker_1': (0.1, 0.95, 0.25),
            'worker_2': (1.0, 0.85, 0.05),
            'worker_3': (0.0, 0.80, 1.0),
        }
        markers = MarkerArray()
        half_fov = c.CAMERA_HFOV_RAD / 2.0
        cone_r = min(c.CAMERA_MAX_RANGE, 4.45)
        n_segs = 18

        for idx, w in enumerate(c.WORKER_IDS):
            pose = self.world_poses.get(w)
            if pose is None:
                continue
            rx, ry, ryaw = pose
            cx = rx + 0.05 * math.cos(ryaw)
            cy = ry + 0.05 * math.sin(ryaw)
            r_col, g_col, b_col = colors.get(w, (0.7, 0.7, 0.7))

            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = now
            m.ns = 'camera_fov'
            m.id = idx
            m.type = Marker.TRIANGLE_LIST
            m.action = Marker.ADD
            m.scale.x = 1.0
            m.scale.y = 1.0
            m.scale.z = 1.0
            m.color.r = r_col
            m.color.g = g_col
            m.color.b = b_col
            m.color.a = 0.20

            origin_pt = Point(x=float(cx), y=float(cy), z=0.04)
            angles = np.linspace(ryaw - half_fov, ryaw + half_fov, n_segs + 1)
            for a0, a1 in zip(angles[:-1], angles[1:]):
                p1 = Point(x=float(cx + cone_r * math.cos(a0)), y=float(cy + cone_r * math.sin(a0)), z=0.04)
                p2 = Point(x=float(cx + cone_r * math.cos(a1)), y=float(cy + cone_r * math.sin(a1)), z=0.04)
                m.points.extend([origin_pt, p1, p2])

            markers.markers.append(m)

        if markers.markers:
            self.fov_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = FogOfWarMapperNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except BaseException:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
