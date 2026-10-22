"""
box_detector.py - Simulates industrial RFID / proximity detection for Colony-OS workers.
"""

from typing import Dict, Set, Tuple, Optional, Callable
import math
import time
from rclpy.node import Node
from tf2_msgs.msg import TFMessage
from colony_interfaces.msg import BoxDiscovery
from colony_config import config as c


class BoxDetector:
    def __init__(
        self,
        node: Node,
        worker_id: str,
        on_box_detected_cb: Optional[Callable[[str, int, float, float], None]] = None
    ):
        self.node = node
        self.worker_id = worker_id
        self.on_box_detected_cb = on_box_detected_cb

        self.detection_radius = c.DETECTION_RADIUS  # 1.5 meters
        # box_id -> (x, y, box_type, last_seen_time)
        self.known_boxes: Dict[str, Tuple[float, float, int, float]] = {}
        # Pre-seed with deterministic ground truth positions so late-joining worker nodes
        # never miss static box models that only broadcasted on spawn!
        try:
            initial_boxes = c.get_ground_truth_box_positions()
            for b_name, (bx, by, b_type) in initial_boxes.items():
                self.known_boxes[b_name] = (bx, by, b_type, 0.0)
        except Exception as e:
            self.node.get_logger().warn(f'[{self.worker_id}] Exception seeding known boxes: {e}')

        self.discovered_boxes: Set[str] = set()
        self.completed_boxes: Set[str] = set()

        # Publisher for Queen discovery notification
        self.discovery_pub = self.node.create_publisher(
            BoxDiscovery,
            c.TOPIC_BOX_DISCOVERED,
            10
        )

        # Subscriber to Gazebo ground-truth poses
        self.pose_sub = self.node.create_subscription(
            TFMessage,
            '/world/warehouse/pose/info',
            self._pose_info_callback,
            10
        )

    def mark_box_claimed(self, box_id: str):
        """Called when Queen assigns this box to a coalition (it is now claimed/in-transit)."""
        self.discovered_boxes.add(box_id)

    def mark_box_completed(self, box_id: str):
        """Called when Queen broadcasts that a box has been delivered & removed."""
        self.completed_boxes.add(box_id)
        self.discovered_boxes.add(box_id)
        self.known_boxes.pop(box_id, None)
        self.node.get_logger().info(
            f'[{self.worker_id}] 🗑️ Box {box_id} marked as completed & purged from local detector memory.'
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
                    t_now
                )

    def check_nearby_boxes(self, robot_x: float, robot_y: float) -> Optional[Tuple[str, int, float, float]]:
        """Check if any undiscovered, physically present box is within detection radius."""
        for box_id, (bx, by, b_type, last_seen) in list(self.known_boxes.items()):
            # 1. Ignore if already completed or discovered/claimed
            if box_id in self.completed_boxes or box_id in self.discovered_boxes:
                continue

            # 2. Proximity calculation with Shelf Line-of-Sight Protection:
            # An RFID/optical sensor cannot see through a 6-meter solid metal shelf!
            # If separated by a shelf (Y difference > 1.0m) within shelf X-bounds (X > -1.9m), skip.
            if abs(robot_y - by) > 1.0 and (robot_x > -1.9 and bx > -1.9):
                continue

            dist = math.hypot(robot_x - bx, robot_y - by)
            if dist <= self.detection_radius:
                self.node.get_logger().info(
                    f'[{self.worker_id}] 📦 BOX DETECTED: {box_id} (Type {b_type}) '
                    f'at ({bx:.2f}, {by:.2f}), Distance: {dist:.2f} m'
                )
                self.discovered_boxes.add(box_id)

                # Publish BoxDiscovery to Queen
                disc_msg = BoxDiscovery()
                disc_msg.box_id = box_id
                disc_msg.box_type = b_type
                disc_msg.x = float(bx)
                disc_msg.y = float(by)
                disc_msg.discovered_by = self.worker_id
                self.discovery_pub.publish(disc_msg)

                # Notify worker_node state machine
                if self.on_box_detected_cb:
                    self.on_box_detected_cb(box_id, b_type, bx, by)

                return box_id, b_type, bx, by

        return None
