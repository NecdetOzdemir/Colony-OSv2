"""
camera_box_detector.py - Real RGB-D camera visual box perception for Colony-OS workers.

Decodes ROS 2 sensor_msgs/Image (RGB + 32FC1/16UC1 depth) directly with NumPy
(zero cv_bridge dependency, avoiding NumPy 2.x ABI conflicts), segments Green
(Box-1), Yellow (Box-2), and Red (Box-3) payloads in HSV color space, computes
3D world coordinates via pinhole depth back-projection, and confirms detections
over consecutive frames before publishing BoxDiscovery messages.
"""

import math
from typing import Callable, Dict, List, Optional, Set, Tuple

from colony_config import config as c
from colony_interfaces.msg import BoxDiscovery
import cv2
from nav_msgs.msg import OccupancyGrid
import numpy as np
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CameraInfo, Image

# HSV color thresholds tuned for Gazebo Fortress box materials
# Green box_light:  diffuse (0.1, 0.8, 0.1)  -> H ~ 60
# Yellow box_medium: diffuse (0.95, 0.85, 0.1) -> H ~ 27
# Red box_heavy:    diffuse (0.9, 0.1, 0.1)  -> H ~ 0 / 179
HSV_RANGES: Dict[int, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    1: [((38, 95, 60), (86, 255, 255))],
    2: [((18, 110, 90), (37, 255, 255))],
    3: [((0, 110, 70), (11, 255, 255)), ((169, 110, 70), (179, 255, 255))],
}


def decode_rgb_image(msg: Image) -> Optional[np.ndarray]:
    """Decode ROS 2 RGB/BGR Image message into HxWx3 uint8 RGB NumPy array without cv_bridge."""
    w = int(msg.width)
    h = int(msg.height)
    if w <= 0 or h <= 0 or not msg.data:
        return None
    enc = (msg.encoding or 'rgb8').lower()
    if enc in ('rgb8', 'bgr8'):
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if buf.size < w * h * 3:
            return None
        img = buf[: w * h * 3].reshape(h, w, 3)
        if enc == 'bgr8':
            img = img[:, :, ::-1].copy()
        return img
    if enc in ('rgba8', 'bgra8'):
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if buf.size < w * h * 4:
            return None
        img = buf[: w * h * 4].reshape(h, w, 4)[:, :, :3]
        if enc == 'bgra8':
            img = img[:, :, ::-1].copy()
        return img
    return None


def decode_depth_image(msg: Image) -> Optional[np.ndarray]:
    """Decode ROS 2 depth Image (32FC1 or 16UC1) into HxW float32 meters array without cv_bridge."""
    w = int(msg.width)
    h = int(msg.height)
    if w <= 0 or h <= 0 or not msg.data:
        return None
    enc = (msg.encoding or '32fc1').lower()
    if '32fc1' in enc:
        buf = np.frombuffer(msg.data, dtype=np.float32)
        if buf.size < w * h:
            return None
        return buf[: w * h].reshape(h, w)
    if '16uc1' in enc:
        buf = np.frombuffer(msg.data, dtype=np.uint16)
        if buf.size < w * h:
            return None
        return buf[: w * h].reshape(h, w).astype(np.float32) * 0.001
    return None


def detect_boxes_in_rgbd(
    rgb_img: np.ndarray,
    depth_img: np.ndarray,
    robot_pose: Tuple[float, float, float],
    fx: Optional[float] = None,
    cx: Optional[float] = None,
    hfov_rad: float = c.CAMERA_HFOV_RAD,
    camera_offset_x: float = 0.05,
    min_area_px: int = 110,
    min_depth: float = 0.22,
    max_depth: float = c.DETECTION_RADIUS,
) -> List[Tuple[int, float, float, float, float]]:
    """Detect colored payload boxes in RGB-D frame and project to global map coordinates.

    Returns:
        List of (box_type, world_x, world_y, front_depth_m, contour_area_px), closest first.
    """
    if rgb_img is None or depth_img is None:
        return []
    h, w = rgb_img.shape[:2]
    dh, dw = depth_img.shape[:2]
    if h == 0 or w == 0 or dh != h or dw != w:
        return []

    if cx is None or cx <= 0.0:
        cx = (w - 1) / 2.0
    if fx is None or fx <= 0.0:
        fx = (w / 2.0) / math.tan(hfov_rad / 2.0)

    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    kernel = np.ones((3, 3), dtype=np.uint8)

    rx, ry, ryaw = robot_pose
    cos_y = math.cos(ryaw)
    sin_y = math.sin(ryaw)
    cam_wx = rx + camera_offset_x * cos_y
    cam_wy = ry + camera_offset_x * sin_y

    wx_min, wx_max = c.WAREHOUSE_X_BOUNDS
    wy_min, wy_max = c.WAREHOUSE_Y_BOUNDS
    gx, gy = c.DELIVERY_GOAL

    detections: List[Tuple[int, float, float, float, float]] = []

    for box_type, ranges in HSV_RANGES.items():
        mask = np.zeros((h, w), dtype=np.uint8)
        for lo, hi in ranges:
            part = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            mask = cv2.bitwise_or(mask, part)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        box_half = float(c.BOX_SPECS[box_type]['size']) / 2.0

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < float(min_area_px):
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 6 or bh < 6:
                continue

            # Sample inner core depth to avoid background bleed at silhouette edges
            r0 = by + bh // 4
            r1 = max(r0 + 1, by + (3 * bh) // 4)
            c0 = bx + bw // 4
            c1 = max(c0 + 1, bx + (3 * bw) // 4)
            patch = depth_img[r0:r1, c0:c1]
            valid_d = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
            if valid_d.size < 4:
                continue

            z_front = float(np.median(valid_d))
            u_center = float(bx) + float(bw) * 0.5

            # Camera frame: +X forward (planar depth + box half-size), +Y left
            x_cam = z_front + box_half
            y_cam = ((cx - u_center) * z_front) / fx
            radial_dist = math.hypot(x_cam, y_cam)
            # Enforce true Euclidean radial range (prevents far off-axis detections in dark map edge)
            if radial_dist > max_depth:
                continue

            world_x = cam_wx + x_cam * cos_y - y_cam * sin_y
            world_y = cam_wy + x_cam * sin_y + y_cam * cos_y

            # Reject out-of-arena reflections or boxes already resting inside Home Base
            if not (wx_min <= world_x <= wx_max and wy_min <= world_y <= wy_max):
                continue
            if math.hypot(world_x - gx, world_y - gy) <= c.DELIVERY_COMPLETE_RADIUS:
                continue

            detections.append((box_type, round(world_x, 3), round(world_y, 3), radial_dist, area))

    detections.sort(key=lambda item: item[3])
    return detections


class CameraBoxDetector:
    """Real RGB-D visual box detector with 2-frame confirmation and spatial deduplication."""

    CONFIRM_FRAMES: int = 2
    CONFIRM_DIST_TOL: float = 0.55
    SUPPRESS_RADIUS: float = 0.95

    def __init__(
        self,
        node: Node,
        worker_id: str,
        on_box_detected_cb: Optional[Callable[[str, int, float, float], None]] = None,
        seed: Optional[int] = None,
    ):
        _ = seed  # Blind to ground-truth spawn seed; relies strictly on RGB-D camera perception
        self.node = node
        self.worker_id = worker_id
        self.on_box_detected_cb = on_box_detected_cb
        self.detection_radius = c.DETECTION_RADIUS

        # Visually discovered boxes: box_id -> (x, y, box_type, timestamp)
        self.known_boxes: Dict[str, Tuple[float, float, int, float]] = {}
        self.discovered_boxes: Set[str] = set()
        self.completed_boxes: Set[str] = set()
        self._suppressed_zones: Dict[str, Tuple[float, float]] = {}

        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_depth: Optional[np.ndarray] = None
        self._latest_map: Optional[np.ndarray] = None
        self._map_res: float = c.FOG_MAP_RESOLUTION
        self._map_ox: float = c.WAREHOUSE_X_BOUNDS[0] - 0.4
        self._map_oy: float = c.WAREHOUSE_Y_BOUNDS[0] - 0.4
        self._fx: Optional[float] = None
        self._cx: Optional[float] = None
        self._frame_seq: int = 0
        self._last_processed_seq: int = -1
        self._vis_counter: int = 0
        # Pending multi-frame confirmation: (box_type, x, y, hit_count)
        self._pending: Optional[Tuple[int, float, float, int]] = None

        self.discovery_pub = self.node.create_publisher(
            BoxDiscovery,
            c.TOPIC_BOX_DISCOVERED,
            10,
        )
        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.map_sub = self.node.create_subscription(
            OccupancyGrid,
            c.TOPIC_MAP,
            self._map_callback,
            map_qos,
        )
        self.rgb_sub = self.node.create_subscription(
            Image,
            f'/{worker_id}/camera/image',
            self._rgb_callback,
            qos_profile_sensor_data,
        )
        self.depth_sub = self.node.create_subscription(
            Image,
            f'/{worker_id}/camera/depth_image',
            self._depth_callback,
            qos_profile_sensor_data,
        )
        self.info_sub = self.node.create_subscription(
            CameraInfo,
            f'/{worker_id}/camera/camera_info',
            self._info_callback,
            qos_profile_sensor_data,
        )

    def _rgb_callback(self, msg: Image) -> None:
        img = decode_rgb_image(msg)
        if img is not None:
            self._latest_rgb = img
            self._frame_seq += 1

    def _depth_callback(self, msg: Image) -> None:
        depth = decode_depth_image(msg)
        if depth is not None:
            self._latest_depth = depth

    def _info_callback(self, msg: CameraInfo) -> None:
        if len(msg.k) >= 9 and msg.k[0] > 0.0:
            self._fx = float(msg.k[0])
            self._cx = float(msg.k[2])

    def _map_callback(self, msg: OccupancyGrid) -> None:
        w = int(msg.info.width)
        h = int(msg.info.height)
        if w <= 0 or h <= 0 or len(msg.data) != w * h:
            return
        self._latest_map = np.asarray(msg.data, dtype=np.int8).reshape(h, w)
        self._map_res = float(msg.info.resolution)
        self._map_ox = float(msg.info.origin.position.x)
        self._map_oy = float(msg.info.origin.position.y)

    def _is_location_revealed(self, wx: float, wy: float) -> bool:
        """Require box position to lie inside already-illuminated /map (never in dark UNKNOWN)."""
        if self._latest_map is None:
            return True
        h, w = self._latest_map.shape
        col = int(math.floor((wx - self._map_ox) / self._map_res))
        row = int(math.floor((wy - self._map_oy) / self._map_res))
        r0 = max(0, row - 1)
        r1 = min(h, row + 2)
        c0 = max(0, col - 1)
        c1 = min(w, col + 2)
        if r0 >= r1 or c0 >= c1:
            return False
        return bool(np.any(self._latest_map[r0:r1, c0:c1] >= 0))

    def mark_box_claimed(
        self,
        box_id: str,
        bx: Optional[float] = None,
        by: Optional[float] = None,
    ) -> None:
        """Suppress visual re-detection of a box already claimed/assigned by Queen."""
        self.discovered_boxes.add(box_id)
        if bx is not None and by is not None:
            self._suppressed_zones[box_id] = (float(bx), float(by))

    def unmark_box_discovered(self, box_id: str) -> None:
        """Release suppression lock for an uncompleted box if its waiting watchdog expires."""
        if box_id not in self.completed_boxes:
            self.discovered_boxes.discard(box_id)
            self._suppressed_zones.pop(box_id, None)

    def mark_box_completed(self, box_id: str) -> None:
        """Mark box delivered & purged so it is never re-detected."""
        self.completed_boxes.add(box_id)
        self.discovered_boxes.add(box_id)
        self.known_boxes.pop(box_id, None)
        self._suppressed_zones.pop(box_id, None)

    def _is_suppressed_location(self, wx: float, wy: float) -> bool:
        for sx, sy in self._suppressed_zones.values():
            if math.hypot(wx - sx, wy - sy) <= self.SUPPRESS_RADIUS:
                return True
        return False

    def check_nearby_boxes(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float = 0.0,
        busy_peer_poses: Optional[List[Tuple[float, float]]] = None,
    ) -> Optional[Tuple[str, int, float, float]]:
        """Process the latest RGB-D frame and emit BoxDiscovery once confirmed."""
        if self._latest_rgb is None or self._latest_depth is None:
            return None
        if self._frame_seq == self._last_processed_seq:
            return None
        self._last_processed_seq = self._frame_seq

        hits = detect_boxes_in_rgbd(
            rgb_img=self._latest_rgb,
            depth_img=self._latest_depth,
            robot_pose=(float(robot_x), float(robot_y), float(robot_yaw)),
            fx=self._fx,
            cx=self._cx,
            max_depth=self.detection_radius,
        )
        if not hits:
            self._pending = None
            return None

        # Pick closest unsuppressed visual box candidate inside illuminated map (ignore BUSY peers)
        candidate = None
        for b_type, bx, by, dist_m, area in hits:
            if not self._is_location_revealed(bx, by):
                continue
            if self._is_suppressed_location(bx, by):
                continue
            if busy_peer_poses and any(math.hypot(bx - px, by - py) <= 1.35 for px, py in busy_peer_poses):
                continue
            candidate = (b_type, bx, by, dist_m, area)
            break

        if candidate is None:
            self._pending = None
            return None

        b_type, bx, by, dist_m, area = candidate
        if self._pending is not None:
            p_type, px, py, p_cnt = self._pending
            if p_type == b_type and math.hypot(bx - px, by - py) <= self.CONFIRM_DIST_TOL:
                new_cnt = p_cnt + 1
                avg_x = round((px * p_cnt + bx) / new_cnt, 3)
                avg_y = round((py * p_cnt + by) / new_cnt, 3)
                self._pending = (b_type, avg_x, avg_y, new_cnt)
            else:
                self._pending = (b_type, bx, by, 1)
        else:
            self._pending = (b_type, bx, by, 1)

        if self._pending[3] < self.CONFIRM_FRAMES:
            return None

        conf_type, conf_x, conf_y, _ = self._pending
        self._pending = None

        self._vis_counter += 1
        vis_id = f'vis_{self.worker_id}_{self._vis_counter:03d}'
        t_now = self.node.get_clock().now().nanoseconds / 1e9
        self.known_boxes[vis_id] = (conf_x, conf_y, conf_type, t_now)
        self.discovered_boxes.add(vis_id)
        self._suppressed_zones[vis_id] = (conf_x, conf_y)

        self.node.get_logger().info(
            f'[{self.worker_id}] RGB-D CAMERA DETECTED Box Type {conf_type} ({vis_id}) '
            f'at ({conf_x:.2f}, {conf_y:.2f}), depth={dist_m:.2f}m, area={area:.0f}px^2'
        )

        disc_msg = BoxDiscovery()
        disc_msg.box_id = vis_id
        disc_msg.box_type = int(conf_type)
        disc_msg.x = float(conf_x)
        disc_msg.y = float(conf_y)
        disc_msg.discovered_by = self.worker_id
        self.discovery_pub.publish(disc_msg)

        if self.on_box_detected_cb:
            self.on_box_detected_cb(vis_id, conf_type, conf_x, conf_y)

        return vis_id, conf_type, conf_x, conf_y
