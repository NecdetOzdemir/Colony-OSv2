"""
explorer.py - Regional waypoint patrol navigation for Colony-OS workers.
"""

from typing import List, Tuple, Optional, Callable
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus
from colony_config import config as c


class RegionalExplorer:
    def __init__(
        self,
        node: Node,
        worker_id: str,
        on_waypoint_reached: Optional[Callable[[int], None]] = None
    ):
        self.node = node
        self.worker_id = worker_id
        self.on_waypoint_reached = on_waypoint_reached

        self.waypoints: List[Tuple[float, float]] = c.WORKER_WAYPOINTS.get(
            worker_id,
            [(-1.5, 0.0), (5.5, 0.0)]
        )
        self.current_idx: int = 0
        self.is_active: bool = False
        self.current_goal_handle = None
        self.delay_timer = None

        action_name = f'/{worker_id}/navigate_to_pose'
        self.nav_client = ActionClient(self.node, NavigateToPose, action_name)

    def start_patrol(self):
        """Start or resume regional patrol."""
        self.is_active = True
        self.send_next_waypoint()

    def stop_patrol(self):
        """Stop patrol and cancel active Nav2 goal."""
        self.is_active = False
        if self.delay_timer is not None:
            self.delay_timer.cancel()
            self.delay_timer = None
        if self.current_goal_handle is not None:
            self.node.get_logger().info(f'[{self.worker_id}] Cancelling active patrol goal...')
            try:
                self.current_goal_handle.cancel_goal_async()
            except Exception as e:
                self.node.get_logger().warn(f'[{self.worker_id}] Exception cancelling goal: {e}')
            self.current_goal_handle = None

    def send_next_waypoint(self):
        if not self.is_active:
            return

        target_x, target_y = self.waypoints[self.current_idx]
        self.node.get_logger().info(
            f'[{self.worker_id}] Patrol WP #{self.current_idx + 1}/{len(self.waypoints)} -> ({target_x:.2f}, {target_y:.2f})'
        )

        if not self.nav_client.wait_for_server(timeout_sec=5.0):
            self.node.get_logger().warn(f'[{self.worker_id}] Nav2 action server not ready yet. Retrying in 2s...')
            if self.is_active:
                self.delay_timer = self.node.create_timer(2.0, self._on_delay_send_next)
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = 'map'
        # Crucial: sec=0, nanosec=0 (Time(0)) instructs TF to use latest available transform
        goal_msg.pose.pose.position.x = float(target_x)
        goal_msg.pose.pose.position.y = float(target_y)
        goal_msg.pose.pose.position.z = 0.0
        goal_msg.pose.pose.orientation.w = 1.0

        send_future = self.nav_client.send_goal_async(goal_msg)
        send_future.add_done_callback(self._goal_response_callback)

    def _goal_response_callback(self, future):
        if not self.is_active:
            return

        goal_handle = future.result()
        if not goal_handle.accepted:
            self.node.get_logger().warn(
                f'[{self.worker_id}] Patrol goal was rejected (Nav2 initializing)! Retrying WP #{self.current_idx + 1} in 2.0s...'
            )
            if self.is_active:
                self.delay_timer = self.node.create_timer(2.0, self._on_delay_send_next)
            return

        self.current_goal_handle = goal_handle
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._result_callback)

    def _result_callback(self, future):
        if not self.is_active:
            return

        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.node.get_logger().info(
                f'[{self.worker_id}] Reached WP #{self.current_idx + 1} successfully.'
            )
            if self.on_waypoint_reached:
                self.on_waypoint_reached(self.current_idx)
        else:
            self.node.get_logger().warn(
                f'[{self.worker_id}] Patrol goal ended with status: {status}'
            )

        self._advance_waypoint()
        if self.is_active:
            # 1.0 second pause between waypoints gives Nav2 and costmaps time to settle
            self.delay_timer = self.node.create_timer(1.0, self._on_delay_send_next)

    def _on_delay_send_next(self):
        if self.delay_timer is not None:
            self.delay_timer.cancel()
            self.delay_timer = None
        if self.is_active:
            self.send_next_waypoint()

    def _advance_waypoint(self):
        self.current_idx = (self.current_idx + 1) % len(self.waypoints)
