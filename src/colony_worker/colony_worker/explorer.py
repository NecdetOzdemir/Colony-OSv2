"""
explorer.py - Regional waypoint patrol navigation for Colony-OS workers.
"""

import math
from typing import Callable, List, Optional, Tuple
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus
from colony_config import config as c


def pick_least_visited_waypoint(
    waypoints: List[Tuple[float, float]],
    visit_attempts: List[int],
    x: float,
    y: float,
    exclude_idx: Optional[int] = None,
) -> int:
    """Pick the least-attempted waypoint index, breaking ties by proximity to (x, y)."""
    if not waypoints:
        return 0
    indices = [
        idx for idx in range(len(waypoints))
        if exclude_idx is None or idx != exclude_idx or len(waypoints) == 1
    ]
    min_visits = min(visit_attempts[idx] for idx in indices)
    candidates = [idx for idx in indices if visit_attempts[idx] == min_visits]
    return min(
        candidates,
        key=lambda idx: math.hypot(waypoints[idx][0] - x, waypoints[idx][1] - y),
    )


class RegionalExplorer:
    """Cyclically dispatches NavigateToPose goals along a worker's patrol waypoints."""

    def __init__(
        self,
        node: Node,
        worker_id: str,
        on_waypoint_reached: Optional[Callable[[int], None]] = None,
    ):
        self.node = node
        self.worker_id = worker_id
        self.on_waypoint_reached = on_waypoint_reached

        self.waypoints: List[Tuple[float, float]] = list(
            c.WORKER_WAYPOINTS.get(
                worker_id,
                [(-1.5, 0.0), (5.5, 0.0)],
            )
        )
        self.current_idx: int = 0
        self.visit_attempts: List[int] = [0] * len(self.waypoints)
        self._expanded_to_global: bool = False
        self.is_active: bool = False
        self.current_goal_handle = None
        self.delay_timer = None

        action_name = f'/{worker_id}/navigate_to_pose'
        self.nav_client = ActionClient(self.node, NavigateToPose, action_name)

    def _cancel_delay_timer(self):
        if self.delay_timer is not None:
            self.delay_timer.cancel()
            self.delay_timer = None

    def _schedule_next(self, delay_sec: float):
        self._cancel_delay_timer()
        if self.is_active:
            self.delay_timer = self.node.create_timer(delay_sec, self._on_delay_send_next)

    def _maybe_expand_global_waypoints(self):
        """After covering every primary sector waypoint, sweep remaining warehouse corridors."""
        if not self._expanded_to_global and self.visit_attempts and min(self.visit_attempts) >= 1:
            self._expanded_to_global = True
            seen = set(self.waypoints)
            for wid in c.WORKER_IDS:
                for wp in c.WORKER_WAYPOINTS.get(wid, ()):
                    if wp not in seen:
                        seen.add(wp)
                        self.waypoints.append(wp)
                        self.visit_attempts.append(0)

    def select_least_visited_waypoint(
        self, x: float, y: float, exclude_idx: Optional[int] = None
    ) -> int:
        """Pick the least-attempted waypoint, breaking ties by proximity to (x, y)."""
        self._maybe_expand_global_waypoints()
        self.current_idx = pick_least_visited_waypoint(
            self.waypoints, self.visit_attempts, x, y, exclude_idx=exclude_idx
        )
        return self.current_idx

    def start_patrol(self, resume_pose: Optional[Tuple[float, float]] = None):
        """Start or resume regional patrol."""
        self.is_active = True
        if resume_pose is not None:
            self.select_least_visited_waypoint(resume_pose[0], resume_pose[1])
        self.send_next_waypoint()

    def stop_patrol(self):
        """Stop patrol and cancel active Nav2 goal."""
        self.is_active = False
        self._cancel_delay_timer()
        if self.current_goal_handle is not None:
            self.node.get_logger().info(f'[{self.worker_id}] Cancelling active patrol goal...')
            try:
                self.current_goal_handle.cancel_goal_async()
            except Exception as e:
                self.node.get_logger().warn(f'[{self.worker_id}] Exception cancelling goal: {e}')
            self.current_goal_handle = None

    def send_next_waypoint(self):
        """Dispatch Nav2 goal for the current patrol waypoint if server is ready."""
        if not self.is_active:
            return

        target_x, target_y = self.waypoints[self.current_idx]
        self.node.get_logger().info(
            f'[{self.worker_id}] Patrol WP #{self.current_idx + 1}/{len(self.waypoints)} '
            f'-> ({target_x:.2f}, {target_y:.2f})'
        )

        if not self.nav_client.server_is_ready():
            self.node.get_logger().warn(f'[{self.worker_id}] Nav2 action server not ready yet. Retrying in 2s...')
            self._schedule_next(2.0)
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
                f'[{self.worker_id}] Patrol goal was rejected (Nav2 initializing)! '
                f'Retrying WP #{self.current_idx + 1} in 2.0s...'
            )
            self._schedule_next(2.0)
            return

        self.current_goal_handle = goal_handle
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._result_callback)

    def _result_callback(self, future):
        self.current_goal_handle = None
        if not self.is_active:
            return

        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            if 0 <= self.current_idx < len(self.visit_attempts):
                self.visit_attempts[self.current_idx] += 1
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
        # 1.0 second pause between waypoints gives Nav2 and costmaps time to settle
        self._schedule_next(1.0)

    def _on_delay_send_next(self):
        self._cancel_delay_timer()
        if self.is_active:
            self.send_next_waypoint()

    def _advance_waypoint(self):
        if not self.waypoints:
            return
        wx, wy = self.waypoints[self.current_idx]
        self.select_least_visited_waypoint(wx, wy, exclude_idx=self.current_idx)
