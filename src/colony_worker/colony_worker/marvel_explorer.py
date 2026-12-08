"""
marvel_explorer.py - Constrained-FoV MARVEL exploration controller for Colony-OS workers.

Performs an initial 360-degree camera sweep at startup to open the dark map around
Home Base, then executes cooperative (x, y, heading) goals from marvel_planner_node
using Nav2 NavigateToPose followed by a brief camera heading alignment sweep.
"""

import math
from typing import Callable, Optional, Tuple

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class MarvelExplorer:
    """Executes MARVEL cooperative frontier & heading goals via Nav2 + camera sweeps."""

    INITIAL_SWEEP_DURATION_SEC: float = 5.8
    HEADING_ALIGN_MAX_SEC: float = 1.8
    HEADING_TOL_RAD: float = 0.20

    def __init__(
        self,
        node: Node,
        worker_id: str,
        on_waypoint_reached: Optional[Callable[[int], None]] = None,
        get_pose_cb: Optional[Callable[[], Tuple[float, float, float]]] = None,
        publish_vel_cb: Optional[Callable[[Twist], None]] = None,
    ):
        self.node = node
        self.worker_id = worker_id
        self.on_waypoint_reached = on_waypoint_reached
        self.get_pose_cb = get_pose_cb
        self.publish_vel_cb = publish_vel_cb

        self.is_active: bool = False
        self.current_goal_handle = None
        self._goal_seq: int = 0
        self._wp_counter: int = 0

        self._initial_sweep_done: bool = False
        self._sweep_timer = None
        self._sweep_start_t: float = 0.0
        self._sweep_mode: str = ''
        self._target_heading_rad: float = 0.0

        self._latest_marvel_goal: Optional[Tuple[float, float, float]] = None
        self._dispatched_goal: Optional[Tuple[float, float, float]] = None
        self._sweeping_goal: Optional[Tuple[float, float, float]] = None
        self._completed_goal: Optional[Tuple[float, float, float]] = None
        self._delay_timer = None

        self.nav_client = ActionClient(self.node, NavigateToPose, f'/{worker_id}/navigate_to_pose')
        self.goal_sub = self.node.create_subscription(
            PoseStamped,
            f'/{worker_id}/marvel_goal',
            self._marvel_goal_callback,
            10,
        )

    def _now_sec(self) -> float:
        return self.node.get_clock().now().nanoseconds / 1e9

    def _cancel_delay_timer(self) -> None:
        if self._delay_timer is not None:
            self._delay_timer.cancel()
            self._delay_timer = None

    def _cancel_sweep_timer(self) -> None:
        if self._sweep_timer is not None:
            self._sweep_timer.cancel()
            self._sweep_timer = None
        self._sweep_mode = ''
        self._sweeping_goal = None

    def _publish_zero(self) -> None:
        if self.publish_vel_cb is not None:
            self.publish_vel_cb(Twist())

    def _marvel_goal_callback(self, msg: PoseStamped) -> None:
        q = msg.pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        new_goal = (float(msg.pose.position.x), float(msg.pose.position.y), float(yaw))
        self._latest_marvel_goal = new_goal

        if self._completed_goal is not None:
            if (
                math.hypot(new_goal[0] - self._completed_goal[0], new_goal[1] - self._completed_goal[1]) >= 0.40
                or abs(_wrap_angle(new_goal[2] - self._completed_goal[2])) >= 0.35
            ):
                self._completed_goal = None

        if not self.is_active or not self._initial_sweep_done or self._sweep_mode:
            return

        if self.current_goal_handle is None:
            self.send_next_waypoint()
        elif self._dispatched_goal is not None:
            # Immediately redirect when planner invalidates an already-explored target
            dx = new_goal[0] - self._dispatched_goal[0]
            dy = new_goal[1] - self._dispatched_goal[1]
            if math.hypot(dx, dy) >= 1.2:
                self.send_next_waypoint(preempt=False)

    def start_patrol(self, resume_pose: Optional[Tuple[float, float]] = None) -> None:
        """Start or resume MARVEL camera exploration."""
        _ = resume_pose
        self.is_active = True
        self._completed_goal = None
        self._cancel_delay_timer()
        if not self._initial_sweep_done:
            self._start_initial_360_sweep()
            return
        self.send_next_waypoint()

    def stop_patrol(self) -> None:
        """Stop MARVEL exploration and cancel any active Nav2 goal or sweep."""
        self.is_active = False
        self._cancel_delay_timer()
        self._cancel_sweep_timer()
        self._goal_seq += 1
        if self.current_goal_handle is not None:
            try:
                self.current_goal_handle.cancel_goal_async()
            except Exception as exc:
                self.node.get_logger().warn(f'[{self.worker_id}] Error cancelling MARVEL goal: {exc}')
            self.current_goal_handle = None

    def _advance_waypoint(self) -> None:
        """Clear stale dispatched goal so the next fresh MARVEL target is requested."""
        self._dispatched_goal = None

    def _start_initial_360_sweep(self) -> None:
        """Rotate in place at spawn so the 120-deg camera reveals the surrounding dark map."""
        self._cancel_sweep_timer()
        self._sweep_mode = 'initial_360'
        self._sweep_start_t = self._now_sec()
        self.node.get_logger().info(
            f'[{self.worker_id}] Performing initial 360-deg RGB-D camera sweep to open dark map...'
        )
        self._sweep_timer = self.node.create_timer(0.1, self._sweep_tick)

    def _start_heading_align_sweep(
        self,
        target_yaw: float,
        goal: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        """Turn toward MARVEL's chosen camera heading upon waypoint arrival."""
        self._cancel_sweep_timer()
        self._sweep_mode = 'align_heading'
        self._sweeping_goal = goal
        self._target_heading_rad = float(target_yaw)
        self._sweep_start_t = self._now_sec()
        self._sweep_timer = self.node.create_timer(0.1, self._sweep_tick)

    def _sweep_tick(self) -> None:
        if not self.is_active:
            self._cancel_sweep_timer()
            return

        elapsed = self._now_sec() - self._sweep_start_t
        if self._sweep_mode == 'initial_360':
            if elapsed >= self.INITIAL_SWEEP_DURATION_SEC:
                self._cancel_sweep_timer()
                self._publish_zero()
                self._initial_sweep_done = True
                self.node.get_logger().info(
                    f'[{self.worker_id}] Initial camera sweep complete -> starting MARVEL exploration.'
                )
                self.send_next_waypoint()
                return
            twist = Twist()
            # Smooth sweep angular rate (< 0.70 rad/s gate) so depth frames map crisp walls
            turn_sign = -1.0 if self.worker_id.endswith('3') else 1.0
            twist.angular.z = turn_sign * 0.65
            if self.publish_vel_cb is not None:
                self.publish_vel_cb(twist)
            return

        if self._sweep_mode == 'align_heading':
            if elapsed >= self.HEADING_ALIGN_MAX_SEC or self.get_pose_cb is None:
                finished_goal = self._sweeping_goal
                self._cancel_sweep_timer()
                self._publish_zero()
                self._completed_goal = finished_goal
                self._dispatched_goal = None
                self._schedule_next(0.25)
                return

            _, _, cur_yaw = self.get_pose_cb()
            err = _wrap_angle(self._target_heading_rad - cur_yaw)
            if abs(err) <= self.HEADING_TOL_RAD:
                finished_goal = self._sweeping_goal
                self._cancel_sweep_timer()
                self._publish_zero()
                self._completed_goal = finished_goal
                self._dispatched_goal = None
                self._schedule_next(0.25)
                return

            twist = Twist()
            # Keep yaw rate under fog_of_war_mapper's 0.70 rad/s wall-mapping gate for crisp scans
            twist.angular.z = max(-0.68, min(0.68, 1.5 * err))
            if self.publish_vel_cb is not None:
                self.publish_vel_cb(twist)

    def _schedule_next(self, delay_sec: float) -> None:
        self._cancel_delay_timer()
        if self.is_active:
            self._delay_timer = self.node.create_timer(delay_sec, self._on_delay_send)

    def _on_delay_send(self) -> None:
        self._cancel_delay_timer()
        if self.is_active:
            self.send_next_waypoint()

    def send_next_waypoint(self, preempt: bool = False) -> None:
        """Dispatch the latest MARVEL (x, y, heading) target to Nav2."""
        if not self.is_active or self._sweep_mode:
            return

        if not self.nav_client.server_is_ready():
            self._schedule_next(1.5)
            return

        if self._latest_marvel_goal is None:
            self._schedule_next(0.6)
            return

        tx, ty, tyaw = self._latest_marvel_goal
        dist_to_target = float('inf')
        if self.get_pose_cb is not None:
            rx, ry, _ = self.get_pose_cb()
            dist_to_target = math.hypot(tx - rx, ty - ry)

        if self._completed_goal is not None:
            matches_completed = (
                math.hypot(tx - self._completed_goal[0], ty - self._completed_goal[1]) < 0.20
                and abs(_wrap_angle(tyaw - self._completed_goal[2])) < 0.20
            )
            if matches_completed and dist_to_target < 0.45:
                self._schedule_next(0.4)
                return
            if matches_completed and dist_to_target >= 0.45:
                self._completed_goal = None

        if dist_to_target < 0.35:
            # Already on the selected node; align camera toward MARVEL's chosen heading
            self._start_heading_align_sweep(tyaw, goal=(tx, ty, tyaw))
            return

        goal_tuple = (tx, ty, tyaw)
        self._dispatched_goal = goal_tuple
        self._goal_seq += 1
        seq = self._goal_seq
        if not preempt and self.current_goal_handle is not None:
            try:
                self.current_goal_handle.cancel_goal_async()
            except Exception:
                pass
            self.current_goal_handle = None

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.pose.position.x = float(tx)
        goal_msg.pose.pose.position.y = float(ty)
        goal_msg.pose.pose.position.z = 0.0
        goal_msg.pose.pose.orientation.z = math.sin(tyaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(tyaw / 2.0)

        self.node.get_logger().info(
            f'[{self.worker_id}] MARVEL goal -> ({tx:.2f}, {ty:.2f}, yaw={math.degrees(tyaw):.0f} deg)'
        )
        fut = self.nav_client.send_goal_async(goal_msg)
        fut.add_done_callback(
            lambda f, s=seq, heading=tyaw, gt=goal_tuple: self._goal_response_cb(s, heading, f, goal=gt)
        )

    def _goal_response_cb(
        self,
        seq: int,
        target_yaw: float,
        future,
        goal: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        if not self.is_active or seq != self._goal_seq:
            return
        goal_handle = future.result()
        if not goal_handle.accepted:
            self._schedule_next(1.5)
            return
        self.current_goal_handle = goal_handle
        res_fut = goal_handle.get_result_async()
        res_fut.add_done_callback(
            lambda f, s=seq, heading=target_yaw, gt=goal: self._result_cb(s, heading, f, goal=gt)
        )

    def _result_cb(
        self,
        seq: int,
        target_yaw: float,
        future,
        goal: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        if seq != self._goal_seq:
            return
        self.current_goal_handle = None
        if not self.is_active:
            return

        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self._wp_counter += 1
            if self.on_waypoint_reached is not None:
                self.on_waypoint_reached(self._wp_counter)
            self._start_heading_align_sweep(target_yaw, goal=goal or self._dispatched_goal)
            return

        self.node.get_logger().warn(
            f'[{self.worker_id}] MARVEL goal ended with status={status}; awaiting next MARVEL target.'
        )
        self._schedule_next(0.8)
