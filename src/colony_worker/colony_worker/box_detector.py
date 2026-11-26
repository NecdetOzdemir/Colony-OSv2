"""
box_detector.py - Simulates industrial RFID / proximity detection for Colony-OS workers.
"""

import math
from typing import Callable, Dict, Optional, Set, Tuple
from rclpy.node import Node
from tf2_msgs.msg import TFMessage
from colony_interfaces.msg import BoxDiscovery
from colony_config import config as c


def _segment_intersects_aabb(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> bool:
    """Return True if closed segment (x1, y1)->(x2, y2) intersects axis-aligned box."""
    dx = x2 - x1
    dy = y2 - y1
    t0 = 0.0
    t1 = 1.0
    for p, q in (
        (-dx, x1 - xmin),
        (dx, xmax - x1),
        (-dy, y1 - ymin),
        (dy, ymax - y1),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _is_blocked_by_shelf(robot_x: float, robot_y: float, bx: float, by: float) -> bool:
    """Return True if the line of sight between robot and box crosses any shelf."""
    margin = 0.05
    for shelf in c.SHELVES:
        x_min, x_max = shelf['x_bounds']
        y_min, y_max = shelf['y_bounds']
        if _segment_intersects_aabb(
            robot_x,
            robot_y,
            bx,
            by,
            x_min - margin,
            x_max + margin,
            y_min - margin,
            y_max + margin,
        ):
            return True
    return False


def _resolve_seed(node: Node, seed: Optional[int]) -> int:
    """Resolve deterministic seed from explicit arg, ROS param, or config default."""
    if seed is not None:
        return int(seed)
    if hasattr(node, 'has_parameter') and node.has_parameter('random_seed'):
        try:
            pval = node.get_parameter('random_seed').get_parameter_value()
            if pval.integer_value != 0 or not getattr(pval, 'string_value', ''):
                return int(pval.integer_value)
            return int(pval.string_value)
        except (TypeError, ValueError):
            pass
    return c.RANDOM_SEED


class BoxDetector:
    """Proximity & line-of-sight box detector seeded deterministically per run."""

    def __init__(
        self,
        node: Node,
        worker_id: str,
        on_box_detected_cb: Optional[Callable[[str, int, float, float], None]] = None,
        seed: Optional[int] = None,
    ):
        self.node = node
        self.worker_id = worker_id
        self.on_box_detected_cb = on_box_detected_cb
        self.seed = _resolve_seed(node, seed)

        self.detection_radius = c.DETECTION_RADIUS
        # box_id -> (x, y, box_type, last_seen_time)
        self.known_boxes: Dict[str, Tuple[float, float, int, float]] = {}
        # Pre-seed with deterministic ground truth positions so late-joining worker nodes
        # never miss static box models that only broadcasted on spawn.
        try:
            initial_boxes = c.get_ground_truth_box_positions(seed=self.seed)
            for b_name, (bx, by, b_type) in initial_boxes.items():
                self.known_boxes[b_name] = (bx, by, b_type, 0.0)
        except Exception as e:
            self.node.get_logger().warn(f'[{self.worker_id}] Exception seeding known boxes: {e}')

        self.discovered_boxes: Set[str] = set()
        self.completed_boxes: Set[str] = set()

        self.discovery_pub = self.node.create_publisher(
            BoxDiscovery,
            c.TOPIC_BOX_DISCOVERED,
            10,
        )

        self.pose_sub = self.node.create_subscription(
            TFMessage,
            '/world/warehouse/pose/info',
            self._pose_info_callback,
            10,
        )

    def mark_box_claimed(self, box_id: str):
        """Mark box claimed/in-transit when Queen assigns it to a coalition."""
        self.discovered_boxes.add(box_id)

    def unmark_box_discovered(self, box_id: str):
        """Release discovery lock for an uncompleted box if its waiting watchdog expires."""
        if box_id not in self.completed_boxes:
            self.discovered_boxes.discard(box_id)

    def mark_box_completed(self, box_id: str):
        """Mark box delivered & removed, purging it from local detector memory."""
        self.completed_boxes.add(box_id)
        self.discovered_boxes.add(box_id)
        self.known_boxes.pop(box_id, None)
        self.node.get_logger().info(
            f'[{self.worker_id}] Box {box_id} marked as completed & purged from local detector memory.'
        )

    def _extract_box_id_and_type(self, frame_id: str) -> Optional[Tuple[str, int]]:
        parts = frame_id.strip('/').split('/')
        for part in parts:
            if part.startswith('box_'):
                box_id = part
                if 'light' in box_id:
                    b_type = 1
                elif 'medium' in box_id:
                    b_type = 2
                elif 'heavy' in box_id:
                    b_type = 3
                else:
                    b_type = 1
                return box_id, b_type
        return None

    def _pose_info_callback(self, msg: TFMessage):
        t_now = self.node.get_clock().now().nanoseconds / 1e9
        for t in msg.transforms:
            res = self._extract_box_id_and_type(t.child_frame_id)
            if res is not None:
                box_id, box_type = res
                if box_id in self.completed_boxes or box_id in self.discovered_boxes:
                    continue

                self.known_boxes[box_id] = (
                    t.transform.translation.x,
                    t.transform.translation.y,
                    box_type,
                    t_now,
                )

    def check_nearby_boxes(self, robot_x: float, robot_y: float) -> Optional[Tuple[str, int, float, float]]:
        """Check if any undiscovered, physically present box is within detection radius."""
        for box_id, (bx, by, b_type, _last_seen) in list(self.known_boxes.items()):
            if box_id in self.completed_boxes or box_id in self.discovered_boxes:
                continue

            if _is_blocked_by_shelf(robot_x, robot_y, bx, by):
                continue

            dist = math.hypot(robot_x - bx, robot_y - by)
            if dist <= self.detection_radius:
                self.node.get_logger().info(
                    f'[{self.worker_id}] BOX DETECTED: {box_id} (Type {b_type}) '
                    f'at ({bx:.2f}, {by:.2f}), Distance: {dist:.2f} m'
                )
                self.discovered_boxes.add(box_id)

                disc_msg = BoxDiscovery()
                disc_msg.box_id = box_id
                disc_msg.box_type = b_type
                disc_msg.x = float(bx)
                disc_msg.y = float(by)
                disc_msg.discovered_by = self.worker_id
                self.discovery_pub.publish(disc_msg)

                if self.on_box_detected_cb:
                    self.on_box_detected_cb(box_id, b_type, bx, by)

                return box_id, b_type, bx, by

        return None
