"""
worker_node.py - Worker state machine, exploration coordinator, and status reporter.
"""

import math
import sys
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import String as StringMsg
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus
from colony_interfaces.msg import WorkerStatus, TaskAssignment
from colony_config import config as c
from colony_worker.explorer import RegionalExplorer
from colony_worker.box_detector import BoxDetector


class WorkerNode(Node):
    def __init__(self):
        super().__init__('worker_node')

        # Declare parameters
        self.declare_parameter('worker_id', 'worker_1')
        self.worker_id = self.get_parameter('worker_id').get_parameter_value().string_value

        self.state = c.WorkerState.EXPLORING
        start_x, start_y, _ = c.ROBOT_START_POSITIONS.get(self.worker_id, (-5.0, 0.0, 0.0))
        self.current_x = start_x
        self.current_y = start_y
        self.has_valid_pose = False
        self.waiting_start_time = 0.0
        self.delivery_idle_start_time = 0.0
        self.current_task_id = ''
        self.active_box_id = ''
        self.current_phase = ''

        # AMCL pose subscriber (primary map-frame position)
        self.amcl_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            f'/{self.worker_id}/amcl_pose',
            self._amcl_callback,
            10
        )

        # Odometry subscriber (fallback position)
        self.odom_sub = self.create_subscription(
            Odometry,
            f'/{self.worker_id}/odom',
            self._odom_callback,
            10
        )

        # cmd_vel publisher (to stop robot immediately on detection or nudge into delivery zone)
        self.cmd_vel_pub = self.create_publisher(
            Twist,
            f'/{self.worker_id}/cmd_vel',
            10
        )

        # Worker status publisher (2 Hz per specification)
        self.status_pub = self.create_publisher(
            WorkerStatus,
            c.TOPIC_WORKER_STATUS,
            10
        )
        self.status_timer = self.create_timer(0.5, self._publish_status)

        # Detection check timer (5 Hz)
        self.detect_timer = self.create_timer(0.2, self._check_detection)

        # Task assignment subscriber (for Phase 5 coalition dispatch)
        self.task_sub = self.create_subscription(
            TaskAssignment,
            c.TOPIC_TASK_ASSIGNMENT,
            self._task_assignment_callback,
            10
        )

        # Global box completed subscriber to purge delivered boxes
        self.box_completed_sub = self.create_subscription(
            StringMsg,
            '/box_completed',
            self._box_completed_callback,
            10
        )

        # Sub-modules
        self.detector = BoxDetector(
            node=self,
            worker_id=self.worker_id,
            on_box_detected_cb=self._on_box_detected
        )
        self.explorer = RegionalExplorer(
            node=self,
            worker_id=self.worker_id,
            on_waypoint_reached=self._on_wp_reached
        )

        # Task Navigation Action Client (for GATHER and DELIVER targets)
        self.task_nav_client = ActionClient(
            self,
            NavigateToPose,
            f'/{self.worker_id}/navigate_to_pose'
        )
        self.task_goal_handle = None
        self.resume_timer = None
        self.task_retry_timer = None

        # Stuck & Escape Recovery state
        self.last_progress_pos = (0.0, 0.0)
        self.last_progress_time = 0.0
        self.is_recovering = False
        self.consecutive_stuck_count = 0
        self._last_target = (0.0, 0.0)
        self._last_phase = ''
        self.recovery_timer = None

        self.get_logger().info(f'[{self.worker_id}] Worker Node online in initial state: {self.state}.')

        # Check readiness every 1.0s until Nav2 and AMCL are confirmed ready
        self.init_timer = self.create_timer(1.0, self._check_nav_ready)

    def _check_nav_ready(self):
        if not self.has_valid_pose:
            return
        if not self.explorer.nav_client.wait_for_server(timeout_sec=0.2):
            return

        self.init_timer.cancel()
        if self.state == c.WorkerState.EXPLORING:
            self.get_logger().info(
                f'[{self.worker_id}] Nav2 action server & AMCL localized! Starting regional exploration.'
            )
            self.explorer.start_patrol()

    def _on_wp_reached(self, wp_idx: int):
        self.last_progress_time = self.get_clock().now().nanoseconds / 1e9
        self.last_progress_pos = (self.current_x, self.current_y)
        self.consecutive_stuck_count = 0

    def _amcl_callback(self, msg: PoseWithCovarianceStamped):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        self.has_valid_pose = True

    def _odom_callback(self, msg: Odometry):
        if not self.has_valid_pose:
            start_x, start_y, _ = c.ROBOT_START_POSITIONS.get(self.worker_id, (-5.0, 0.0, 0.0))
            self.current_x = start_x + msg.pose.pose.position.x
            self.current_y = start_y + msg.pose.pose.position.y
            self.has_valid_pose = True

    def _check_detection(self):
        if self.state in (c.WorkerState.EXPLORING, c.WorkerState.IDLE) and self.has_valid_pose:
            self.detector.check_nearby_boxes(self.current_x, self.current_y)

    def _on_box_detected(self, box_id: str, box_type: int, bx: float, by: float):
        """Callback from BoxDetector when a box is within 1.5m."""
        if self.state == c.WorkerState.EXPLORING:
            self.get_logger().info(
                f'[{self.worker_id}] Transitioning to WAITING beside {box_id}. Halting patrol.'
            )
            self.state = c.WorkerState.WAITING
            self.active_box_id = box_id
            self.waiting_start_time = self.get_clock().now().nanoseconds / 1e9

            # Stop patrol navigation
            self.explorer.stop_patrol()

            # Actively zero out cmd_vel to brake instantly
            stop_twist = Twist()
            self.cmd_vel_pub.publish(stop_twist)

            # Publish updated status immediately
            self._publish_status()

    def _box_completed_callback(self, msg: StringMsg):
        completed_id = msg.data
        self.detector.mark_box_completed(completed_id)
        self.delivery_idle_start_time = 0.0
        self.waiting_start_time = 0.0

        # If this worker was assigned to this box or waiting beside it, resume exploration
        if self.active_box_id == completed_id:
            self.get_logger().info(
                f'[{self.worker_id}] Box {completed_id} officially completed by Queen! '
                f'Waiting {c.IDLE_RESUME_DELAY}s (K3) then resuming patrol.'
            )
            # Cancel active navigation or retry if still active
            if self.task_goal_handle is not None:
                try:
                    self.task_goal_handle.cancel_goal_async()
                except Exception:
                    pass
                self.task_goal_handle = None

            if self.task_retry_timer is not None:
                self.task_retry_timer.cancel()
                self.task_retry_timer = None

            # Synchronized departure: start K3 timer so all coalition members resume together
            if self.resume_timer is not None:
                self.resume_timer.cancel()
            self.resume_timer = self.create_timer(c.IDLE_RESUME_DELAY, self._on_resume_timer)

    def _publish_status(self):
        t_now = self.get_clock().now().nanoseconds / 1e9

        # 1. Waiting Watchdog: If waiting for > 6.0s without receiving task assignment, auto-resume exploration!
        if self.state == c.WorkerState.WAITING and self.waiting_start_time > 0.0:
            if (t_now - self.waiting_start_time) > 6.0:
                self.get_logger().warn(
                    f'[{self.worker_id}] ⏱️ Waiting watchdog expired (6s) for {self.active_box_id}. '
                    f'Queen did not dispatch task to me. Resuming patrol.'
                )
                self.state = c.WorkerState.EXPLORING
                self.active_box_id = ''
                self.waiting_start_time = 0.0
                self.explorer.start_patrol()

        # 2. Delivery Zone Nudge Watchdog: If IDLE at delivery zone for > 3.0s and box not cleared, nudge forward!
        if self.state == c.WorkerState.IDLE and self.current_phase == c.TaskPhase.DELIVER and self.active_box_id:
            if self.delivery_idle_start_time > 0.0 and (t_now - self.delivery_idle_start_time) > 3.0:
                self.get_logger().info(
                    f'[{self.worker_id}] Still IDLE at delivery zone awaiting Queen confirmation for {self.active_box_id}. '
                    f'Applying gentle forward nudge toward DELIVERY_GOAL.'
                )
                self.delivery_idle_start_time = t_now
                nudge = Twist()
                nudge.linear.x = 0.10
                self.cmd_vel_pub.publish(nudge)
                # Auto-stop after 0.5s so the robot does not drift uncontrollably
                self.create_timer(0.5, lambda: self.cmd_vel_pub.publish(Twist()))

        # 3. Active Stuck & Escape Watchdog: If navigating and moved < 0.08m for > 4.0s
        # Crucial: Only detect stuck if a navigation goal is actively being executed by Nav2!
        is_navigating = (
            (self.state == c.WorkerState.BUSY and self.task_goal_handle is not None) or
            (self.state == c.WorkerState.EXPLORING and getattr(self.explorer, 'current_goal_handle', None) is not None)
        )
        if is_navigating and not self.is_recovering:
            # Check proximity to target/delivery area to avoid false-positive stuck detection
            tx, ty = self._last_target
            dist_curr_target = math.hypot(self.current_x - tx, self.current_y - ty)
            dist_curr_goal = math.hypot(self.current_x - c.DELIVERY_GOAL[0], self.current_y - c.DELIVERY_GOAL[1])
            near_destination = (
                dist_curr_target < 0.40 or
                (self.current_phase == c.TaskPhase.DELIVER and (dist_curr_goal < 2.0 or self.current_x <= -3.6))
            )

            if self.state == c.WorkerState.BUSY and near_destination:
                self.last_progress_time = t_now
                self.last_progress_pos = (self.current_x, self.current_y)
            else:
                dist_moved = math.hypot(
                    self.current_x - self.last_progress_pos[0],
                    self.current_y - self.last_progress_pos[1]
                )
                if dist_moved < 0.08:
                    if self.last_progress_time == 0.0:
                        self.last_progress_time = t_now
                    elif (t_now - self.last_progress_time) > 4.0:
                        self.get_logger().warn(
                            f'[{self.worker_id}] ⚠️ STUCK DETECTED! Robot has moved < 8cm in 4.0s while {self.state}. '
                            f'Executing backward escape maneuver to allow Nav2 alternative re-routing...'
                        )
                        self.last_progress_time = 0.0
                        self._execute_escape_backup()
                else:
                    self.last_progress_time = t_now
                    self.last_progress_pos = (self.current_x, self.current_y)
                    self.consecutive_stuck_count = 0

        status_msg = WorkerStatus()
        status_msg.worker_id = self.worker_id
        status_msg.state = self.state
        status_msg.current_x = float(self.current_x)
        status_msg.current_y = float(self.current_y)
        self.status_pub.publish(status_msg)

    def _task_assignment_callback(self, msg: TaskAssignment):
        # Global Fleet Awareness: Any box assigned to a coalition is marked claimed locally
        self.detector.mark_box_claimed(msg.box_id)

        if self.worker_id in msg.assigned_workers:
            idx = msg.assigned_workers.index(self.worker_id)
            if idx < len(msg.target_x_list) and idx < len(msg.target_y_list):
                target_x = msg.target_x_list[idx]
                target_y = msg.target_y_list[idx]
            else:
                self.get_logger().error(f'[{self.worker_id}] TaskAssignment targets list too short! Using current pose.')
                target_x = float(self.current_x)
                target_y = float(self.current_y)

            self.get_logger().info(
                f'[{self.worker_id}] Task Assignment received: task={msg.task_id}, box={msg.box_id}, '
                f'phase={msg.phase} -> Target: ({target_x:.2f}, {target_y:.2f})'
            )
            self.current_task_id = msg.task_id
            self.current_phase = msg.phase
            self.active_box_id = msg.box_id
            self.waiting_start_time = 0.0
            self.state = c.WorkerState.BUSY
            t_now = self.get_clock().now().nanoseconds / 1e9
            self.last_progress_time = t_now
            self.last_progress_pos = (self.current_x, self.current_y)
            self._publish_status()

            # Halt exploration patrol if running
            self.explorer.stop_patrol()

            # Cancel any active recovery maneuver from previous state
            if self.recovery_timer is not None:
                self.recovery_timer.cancel()
                self.recovery_timer = None
                self.is_recovering = False

            # Cancel any lingering retry timer or resume timer from previous phase/task
            if self.resume_timer is not None:
                self.resume_timer.cancel()
                self.resume_timer = None

            if self.task_retry_timer is not None:
                self.task_retry_timer.cancel()
                self.task_retry_timer = None

            # Navigate to assigned task offset target
            self._navigate_to_target(target_x, target_y, msg.phase)
        elif self.state == c.WorkerState.WAITING and self.active_box_id == msg.box_id:
            self.get_logger().info(
                f'[{self.worker_id}] Box {msg.box_id} assigned to other coalition {msg.assigned_workers}. '
                f'Releasing WAITING lock and resuming exploration patrol.'
            )
            self.state = c.WorkerState.EXPLORING
            self.active_box_id = ''
            self.waiting_start_time = 0.0
            self._publish_status()
            self.explorer.start_patrol()

    def _execute_escape_backup(self):
        """Execute a short reverse maneuver to back away from an unpassable box/obstacle."""
        if self.is_recovering:
            return
        self.is_recovering = True

        if self.task_retry_timer is not None:
            self.task_retry_timer.cancel()
            self.task_retry_timer = None

        if self.task_goal_handle is not None:
            try:
                self.task_goal_handle.cancel_goal_async()
            except Exception:
                pass
            self.task_goal_handle = None

        # If stuck during EXPLORING, also stop active patrol Nav2 goal
        if self.state == c.WorkerState.EXPLORING:
            self.explorer.stop_patrol()

        # Adaptive escape maneuver:
        # First 2 times: Short straight reverse (0.8s at -0.12 m/s) along corridor axis.
        # 3+ times: Steer forward towards nearest corridor center to unwedge from shelf corners.
        self.consecutive_stuck_count += 1
        nearest_corridor_y = round(self.current_y / 2.0) * 2.0
        dy = nearest_corridor_y - self.current_y

        backup = Twist()
        if self.consecutive_stuck_count <= 2:
            backup.linear.x = -0.12
            backup.angular.z = 0.0
            duration = 0.8
        else:
            backup.linear.x = 0.08
            backup.angular.z = 0.35 if dy >= 0 else -0.35
            duration = 1.0
            self.consecutive_stuck_count = 0

        self.cmd_vel_pub.publish(backup)

        if self.recovery_timer is not None:
            self.recovery_timer.cancel()
            self.recovery_timer = None

        def _finish_recovery():
            if self.recovery_timer is not None:
                self.recovery_timer.cancel()
                self.recovery_timer = None
            stop_twist = Twist()
            self.cmd_vel_pub.publish(stop_twist)
            self.is_recovering = False
            self.last_progress_time = 0.0
            self.last_progress_pos = (self.current_x, self.current_y)

            if self.state == c.WorkerState.BUSY and self._last_phase:
                tx, ty = self._last_target
                self.get_logger().info(
                    f'[{self.worker_id}] Escape backup completed. Re-routing to ({tx:.2f}, {ty:.2f}) with updated global costmap!'
                )
                self._navigate_to_target(tx, ty, self._last_phase)
            elif self.state == c.WorkerState.EXPLORING:
                self.get_logger().info(
                    f'[{self.worker_id}] Escape backup completed in EXPLORING. Advancing to next patrol waypoint!'
                )
                self.explorer._advance_waypoint()
                self.explorer.start_patrol()
            else:
                self.get_logger().info(
                    f'[{self.worker_id}] Escape backup completed while in {self.state}. Holding position in IDLE.'
                )
                self.cmd_vel_pub.publish(Twist())

        self.recovery_timer = self.create_timer(duration, _finish_recovery)

    def _navigate_to_target(self, target_x: float, target_y: float, phase: str):
        self._last_target = (float(target_x), float(target_y))
        self._last_phase = phase
        if self.task_retry_timer is not None:
            self.task_retry_timer.cancel()
            self.task_retry_timer = None

        if self.task_goal_handle is not None:
            try:
                self.task_goal_handle.cancel_goal_async()
            except Exception:
                pass
            self.task_goal_handle = None

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = 'map'
        # Crucial: sec=0, nanosec=0 (Time(0)) tells TF to use latest available transform
        goal_msg.pose.pose.position.x = float(target_x)
        goal_msg.pose.pose.position.y = float(target_y)
        goal_msg.pose.pose.position.z = 0.0
        goal_msg.pose.pose.orientation.w = 1.0

        if not self.task_nav_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().warn(f'[{self.worker_id}] Task nav action server not ready. Retrying in 2s...')
            self.task_retry_timer = self.create_timer(
                2.0, lambda: self._navigate_to_target(target_x, target_y, phase)
            )
            return

        future = self.task_nav_client.send_goal_async(goal_msg)
        future.add_done_callback(
            lambda fut, p=phase, tx=target_x, ty=target_y: self._task_goal_response(p, tx, ty, fut)
        )

    def _task_goal_response(self, phase: str, target_x: float, target_y: float, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn(
                f'[{self.worker_id}] Task goal for {phase} to ({target_x:.2f}, {target_y:.2f}) REJECTED! Retrying in 1.5s...'
            )
            self.task_retry_timer = self.create_timer(
                1.5, lambda: self._navigate_to_target(target_x, target_y, phase)
            )
            return
        self.task_goal_handle = goal_handle
        res_future = goal_handle.get_result_async()
        res_future.add_done_callback(
            lambda fut, p=phase, tx=target_x, ty=target_y: self._task_result_callback(p, tx, ty, fut)
        )

    def _task_result_callback(self, phase: str, target_x: float, target_y: float, future):
        status = future.result().status
        self.task_goal_handle = None

        # STALE GOAL PROTECTION:
        # If the robot is already EXPLORING or WAITING, or the phase has changed/cleared,
        # ignore this callback so preempted goals do not overwrite EXPLORING to IDLE!
        if self.state != c.WorkerState.BUSY or self.current_phase != phase:
            self.get_logger().info(
                f'[{self.worker_id}] Ignoring stale task result for {phase} with status {status} '
                f'(current state: {self.state}, current phase: {self.current_phase}).'
            )
            return

        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(f'[{self.worker_id}] Successfully arrived at {phase} target!')
            self.state = c.WorkerState.IDLE
            self.cmd_vel_pub.publish(Twist())
            if self.recovery_timer is not None:
                self.recovery_timer.cancel()
                self.recovery_timer = None
                self.is_recovering = False
            self.last_progress_time = 0.0
            if phase == c.TaskPhase.DELIVER:
                self.delivery_idle_start_time = self.get_clock().now().nanoseconds / 1e9
            self._publish_status()

            if phase == c.TaskPhase.DELIVER:
                # Arrived at delivery zone.
                # Do NOT start resume_timer here! Await Queen's official /box_completed broadcast
                # so that all coalition members depart synchronously once the box is cleared.
                self.get_logger().info(
                    f'[{self.worker_id}] Arrived at DELIVER target for {self.active_box_id}. '
                    f'Waiting in IDLE for Queen box_completed confirmation.'
                )
        else:
            dist_to_target = math.hypot(self.current_x - target_x, self.current_y - target_y)
            if phase == c.TaskPhase.GATHER and dist_to_target <= 1.25:
                # Robot reached proximity of gather point but was halted by obstacle or partner footprint
                self.get_logger().info(
                    f'[{self.worker_id}] Reached rendezvous proximity for GATHER (dist: {dist_to_target:.2f}m <= 1.25m). Marking arrived!'
                )
                self.state = c.WorkerState.IDLE
                self.cmd_vel_pub.publish(Twist())
                if self.recovery_timer is not None:
                    self.recovery_timer.cancel()
                    self.recovery_timer = None
                    self.is_recovering = False
                self.last_progress_time = 0.0
                self._publish_status()
                return

            dist_goal = math.hypot(self.current_x - (-6.0), self.current_y - 0.0)
            in_delivery_proximity = (
                dist_to_target <= 1.6 or
                dist_goal <= 2.2 or
                (self.current_x <= -3.8 and abs(self.current_y) <= 2.5)
            )
            if phase == c.TaskPhase.DELIVER and in_delivery_proximity:
                # Robot reached proximity of delivery target
                self.get_logger().info(
                    f'[{self.worker_id}] Reached proximity for DELIVER (dist_target: {dist_to_target:.2f}m, dist_goal: {dist_goal:.2f}m). Marking arrived!'
                )
                self.state = c.WorkerState.IDLE
                self.cmd_vel_pub.publish(Twist())
                if self.recovery_timer is not None:
                    self.recovery_timer.cancel()
                    self.recovery_timer = None
                    self.is_recovering = False
                self.last_progress_time = 0.0
                self.delivery_idle_start_time = self.get_clock().now().nanoseconds / 1e9
                self._publish_status()
                return

            if not self.is_recovering:
                # Never reverse escape away if already inside or near delivery approach zone
                if phase == c.TaskPhase.DELIVER and (self.current_x <= -3.5 or dist_goal <= 2.4):
                    self.get_logger().info(
                        f'[{self.worker_id}] Near delivery zone with goal status {status}. Holding position in IDLE.'
                    )
                    self.state = c.WorkerState.IDLE
                    self.cmd_vel_pub.publish(Twist())
                    if self.recovery_timer is not None:
                        self.recovery_timer.cancel()
                        self.recovery_timer = None
                        self.is_recovering = False
                    self.last_progress_time = 0.0
                    self.delivery_idle_start_time = self.get_clock().now().nanoseconds / 1e9
                    self._publish_status()
                    return

                self.get_logger().warn(
                    f'[{self.worker_id}] Task goal for {phase} ended with status: {status}. '
                    f'Executing escape backup to trigger alternative path re-planning...'
                )
                self._execute_escape_backup()

    def _on_resume_timer(self):
        if self.resume_timer is not None:
            self.resume_timer.cancel()
            self.resume_timer = None
        self.resume_exploration()

    def resume_exploration(self):
        """Resume exploring after task completion (K3 rule)."""
        if self.recovery_timer is not None:
            self.recovery_timer.cancel()
            self.recovery_timer = None
            self.is_recovering = False
        if self.task_retry_timer is not None:
            self.task_retry_timer.cancel()
            self.task_retry_timer = None
        self.cmd_vel_pub.publish(Twist())
        self.get_logger().info(f'[{self.worker_id}] Resuming exploration patrol.')
        self.state = c.WorkerState.EXPLORING
        self.active_box_id = ''
        self.current_task_id = ''
        self.current_phase = ''
        if self.task_goal_handle is not None:
            try:
                self.task_goal_handle.cancel_goal_async()
            except Exception:
                pass
            self.task_goal_handle = None
        self.explorer.start_patrol()
        self._publish_status()


def main(args=None):
    rclpy.init(args=args)
    node = WorkerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
