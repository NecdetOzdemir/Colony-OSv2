"""
worker_node.py - Worker state machine, exploration coordinator, and status reporter.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String as StringMsg
from tf2_msgs.msg import TFMessage
from nav2_msgs.action import NavigateToPose, ComputePathToPose
from nav2_msgs.msg import SpeedLimit
from nav2_msgs.srv import ClearEntireCostmap
from action_msgs.msg import GoalStatus
from colony_interfaces.msg import WorkerStatus, TaskAssignment, BidRequest, BidResponse
from colony_config import config as c
from colony_worker.convoy_controller import (
    LeaderTrail,
    compute_follower_cmd,
    compute_leader_speed_limit,
    compute_non_peer_lidar_clearance,
)
from colony_worker.explorer import RegionalExplorer
from colony_worker.box_detector import BoxDetector

WAITING_WATCHDOG_TIMEOUT: float = 45.0
CORRIDOR_EXIT_X: float = -2.15
STAGING_CLEAR_X: float = -2.75
STAGING_TARGET_X: float = -3.10


def compute_path_length(poses) -> float:
    """Compute cumulative Euclidean path length in meters from Nav2 Path poses."""
    if not poses:
        return -1.0
    if len(poses) == 1:
        return 0.0
    total = 0.0
    for prev, curr in zip(poses, poses[1:]):
        dx = curr.pose.position.x - prev.pose.position.x
        dy = curr.pose.position.y - prev.pose.position.y
        total += math.hypot(dx, dy)
    return total


def delivery_progress_remaining(
    x: float,
    y: float,
    gx: float,
    gy: float,
    corridor_y: float,
) -> float:
    """Scalar remaining distance along corridor then open Western staging to goal.

    Monotonic in -x inside corridors (immune to lateral Y jitter) and continuous
    into Euclidean distance to (gx, gy) once west of CORRIDOR_EXIT_X.
    """
    if x > CORRIDOR_EXIT_X:
        return (x - CORRIDOR_EXIT_X) + math.hypot(CORRIDOR_EXIT_X - gx, corridor_y - gy)
    return math.hypot(x - gx, y - gy)


def evaluate_convoy_pacing(
    worker_id: str,
    coalition_workers: Sequence[str],
    poses: Dict[str, Tuple[float, float]],
    delivery_goal: Tuple[float, float],
    corridor_y: float,
    is_holding: bool,
    hold_elapsed: float,
    in_cooldown: bool,
    hold_sep: float = 0.78,
    release_sep: float = 0.58,
    max_hold_sec: float = 1.6,
) -> Tuple[str, float]:
    """Decide convoy pacing action ('HOLD', 'RESUME', 'RESUME_TIMEOUT', or 'NONE').

    Only robots strictly ahead of a lagging peer (peer_rem > my_rem + 0.12) ever
    hold, guaranteeing the rearmost robot always moves and preventing mutual deadlock.
    """
    if len(coalition_workers) < 2 or worker_id not in poses:
        return ('RESUME', 0.0) if is_holding else ('NONE', 0.0)

    mx, my = poses[worker_id]
    gx, gy = delivery_goal
    if mx <= -4.1 or math.hypot(mx - gx, my - gy) <= 1.3:
        return ('RESUME', 0.0) if is_holding else ('NONE', 0.0)

    my_rem = delivery_progress_remaining(mx, my, gx, gy, corridor_y)
    max_lagging_sep = 0.0
    for peer in coalition_workers:
        if peer == worker_id or peer not in poses:
            continue
        px, py = poses[peer]
        if mx > CORRIDOR_EXIT_X - 0.20 and px <= mx - 0.10:
            continue
        peer_rem = delivery_progress_remaining(px, py, gx, gy, corridor_y)
        if peer_rem > my_rem + 0.12:
            sep = math.hypot(mx - px, my - py)
            if sep > max_lagging_sep:
                max_lagging_sep = sep

    if not is_holding:
        if not in_cooldown and max_lagging_sep > hold_sep:
            return ('HOLD', max_lagging_sep)
        return ('NONE', max_lagging_sep)

    if max_lagging_sep <= release_sep:
        return ('RESUME', max_lagging_sep)
    if hold_elapsed >= max_hold_sec:
        return ('RESUME_TIMEOUT', max_lagging_sep)
    return ('NONE', max_lagging_sep)


class WorkerNode(Node):
    """Autonomous worker node managing exploration, detection, auction bidding, and coalition transport."""

    def __init__(self):
        super().__init__('worker_node')

        self.declare_parameter('worker_id', 'worker_1')
        self.worker_id = self.get_parameter('worker_id').get_parameter_value().string_value
        self.declare_parameter('random_seed', c.RANDOM_SEED)
        seed_pval = self.get_parameter('random_seed').get_parameter_value()
        if seed_pval.integer_value != 0 or not getattr(seed_pval, 'string_value', ''):
            self.random_seed = int(seed_pval.integer_value)
        else:
            try:
                self.random_seed = int(seed_pval.string_value)
            except (TypeError, ValueError):
                self.random_seed = c.RANDOM_SEED

        self.state = c.WorkerState.EXPLORING
        start_x, start_y, start_yaw = c.ROBOT_START_POSITIONS.get(self.worker_id, (-5.0, 0.0, 0.0))
        self.current_x = start_x
        self.current_y = start_y
        self.current_yaw = start_yaw
        self.has_valid_pose = False
        self.waiting_start_time = 0.0
        self.delivery_idle_start_time = 0.0
        self.current_task_id = ''
        self.active_box_id = ''
        self.current_phase = ''
        self.coalition_workers: List[str] = []
        self.peer_poses: Dict[str, Tuple[float, float]] = {
            w: (pos[0], pos[1]) for w, pos in c.ROBOT_START_POSITIONS.items()
        }
        self._gz_poses: Dict[str, Tuple[float, float]] = {}
        self._gz_poses_full: Dict[str, Tuple[float, float, float]] = {}
        self._latest_scan: Optional[LaserScan] = None
        self._deliver_staging_active: bool = False
        self._deliver_corridor_y: float = 0.0
        self._final_deliver_target: Tuple[float, float] = c.DELIVERY_GOAL
        self._convoy_rank: int = -1
        self._convoy_follower_active: bool = False
        self._convoy_direct_final: bool = False
        self._convoy_leader_id: str = ''
        self._convoy_predecessor_id: str = ''
        self._convoy_trail = LeaderTrail()
        self._convoy_follower_stuck_escapes: int = 0
        self._leader_speed_limit_last: float = -1.0
        self._convoy_tick_count: int = 0

        self.amcl_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            f'/{self.worker_id}/amcl_pose',
            self._amcl_callback,
            10,
        )
        self.odom_sub = self.create_subscription(
            Odometry,
            f'/{self.worker_id}/odom',
            self._odom_callback,
            10,
        )
        self.scan_sub = self.create_subscription(
            LaserScan,
            f'/{self.worker_id}/scan',
            self._scan_callback,
            qos_profile_sensor_data,
        )
        self.pose_info_sub = self.create_subscription(
            TFMessage,
            '/world/warehouse/pose/info',
            self._pose_info_callback,
            10,
        )
        self.peer_status_sub = self.create_subscription(
            WorkerStatus,
            c.TOPIC_WORKER_STATUS,
            self._peer_status_callback,
            10,
        )

        self.cmd_vel_pub = self.create_publisher(
            Twist,
            f'/{self.worker_id}/cmd_vel',
            10,
        )
        self.cmd_vel_nav_pub = self.create_publisher(
            Twist,
            f'/{self.worker_id}/cmd_vel_nav',
            10,
        )
        self.speed_limit_pub = self.create_publisher(
            SpeedLimit,
            f'/{self.worker_id}/speed_limit',
            10,
        )
        self.status_pub = self.create_publisher(
            WorkerStatus,
            c.TOPIC_WORKER_STATUS,
            10,
        )
        self.status_timer = self.create_timer(0.5, self._publish_status)

        # Detection + staging check timer (5 Hz) and smooth convoy trail control (20 Hz)
        self.detect_timer = self.create_timer(0.2, self._check_detection)
        self.convoy_timer = self.create_timer(0.05, self._convoy_control_tick)

        self.task_sub = self.create_subscription(
            TaskAssignment,
            c.TOPIC_TASK_ASSIGNMENT,
            self._task_assignment_callback,
            10,
        )
        self.bid_req_sub = self.create_subscription(
            BidRequest,
            c.TOPIC_BID_REQUEST,
            self._bid_request_callback,
            10,
        )
        self.bid_res_pub = self.create_publisher(
            BidResponse,
            c.TOPIC_BID_RESPONSE,
            10,
        )
        self.path_client = ActionClient(
            self,
            ComputePathToPose,
            f'/{self.worker_id}/compute_path_to_pose',
        )
        self.box_completed_sub = self.create_subscription(
            StringMsg,
            '/box_completed',
            self._box_completed_callback,
            10,
        )

        self.detector = BoxDetector(
            node=self,
            worker_id=self.worker_id,
            on_box_detected_cb=self._on_box_detected,
            seed=self.random_seed,
        )
        self.explorer = RegionalExplorer(
            node=self,
            worker_id=self.worker_id,
            on_waypoint_reached=self._on_wp_reached,
        )

        self.task_nav_client = ActionClient(
            self,
            NavigateToPose,
            f'/{self.worker_id}/navigate_to_pose',
        )
        self._clear_local_costmap_client = self.create_client(
            ClearEntireCostmap,
            f'/{self.worker_id}/local_costmap/clear_entirely_local_costmap',
        )
        self._clear_global_costmap_client = self.create_client(
            ClearEntireCostmap,
            f'/{self.worker_id}/global_costmap/clear_entirely_global_costmap',
        )
        self.task_goal_handle = None
        self._nav_goal_seq: int = 0
        self.resume_timer = None
        self.task_retry_timer = None
        self.nudge_stop_timer = None

        # Stuck & Escape Recovery state
        self.last_progress_pos = (0.0, 0.0)
        self.last_progress_time = 0.0
        self.is_recovering = False
        self.consecutive_stuck_count = 0
        self._last_target = (0.0, 0.0)
        self._last_phase = ''
        self.recovery_timer = None
        self.recovery_pulse_timer = None

        self.get_logger().info(
            f'[{self.worker_id}] Worker Node online in initial state: {self.state} (seed={self.random_seed}).'
        )
        self.init_timer = self.create_timer(1.0, self._check_nav_ready)

    def _cancel_timer(self, attr_name: str):
        timer = getattr(self, attr_name, None)
        if timer is not None:
            timer.cancel()
            setattr(self, attr_name, None)

    def _cancel_recovery_timers(self):
        self._cancel_timer('recovery_pulse_timer')
        self._cancel_timer('recovery_timer')
        self.is_recovering = False

    def _cancel_task_goal(self):
        self._nav_goal_seq += 1
        if self.task_goal_handle is not None:
            try:
                self.task_goal_handle.cancel_goal_async()
            except Exception:
                pass
            self.task_goal_handle = None

    def _publish_velocity(self, twist: Twist):
        """Publish velocity through Nav2 velocity_smoother when active to avoid /cmd_vel fighting."""
        if self.cmd_vel_nav_pub.get_subscription_count() > 0:
            self.cmd_vel_nav_pub.publish(twist)
        else:
            self.cmd_vel_pub.publish(twist)

    def _stop_motion(self):
        zero = Twist()
        self.cmd_vel_nav_pub.publish(zero)
        self.cmd_vel_pub.publish(zero)

    def _set_leader_speed_limit(self, limit_mps: float):
        if abs(limit_mps - self._leader_speed_limit_last) < 0.015:
            return
        self._leader_speed_limit_last = float(limit_mps)
        msg = SpeedLimit()
        msg.percentage = False
        msg.speed_limit = float(limit_mps)
        self.speed_limit_pub.publish(msg)

    def _reset_convoy_state(self):
        if self._convoy_follower_active:
            self._stop_motion()
        self._convoy_rank = -1
        self._convoy_follower_active = False
        self._convoy_direct_final = False
        self._convoy_leader_id = ''
        self._convoy_predecessor_id = ''
        self._convoy_follower_stuck_escapes = 0
        if self._leader_speed_limit_last > 0.0:
            self._set_leader_speed_limit(0.0)

    def _enter_idle(self, is_delivery: bool = False):
        """Transition worker cleanly to IDLE, stopping velocity and recovery timers."""
        self._cancel_timer('nudge_stop_timer')
        self._cancel_recovery_timers()
        self._reset_convoy_state()
        self._deliver_staging_active = False
        self.state = c.WorkerState.IDLE
        self._stop_motion()
        self.last_progress_time = 0.0
        if is_delivery:
            self.delivery_idle_start_time = self.get_clock().now().nanoseconds / 1e9
        self._publish_status()

    def _stop_delivery_nudge(self):
        """Single-shot timer callback to stop the gentle delivery nudge."""
        self._cancel_timer('nudge_stop_timer')
        self.cmd_vel_pub.publish(Twist())

    def _check_nav_ready(self):
        if not self.has_valid_pose:
            return
        if not self.explorer.nav_client.server_is_ready():
            return

        self.init_timer.cancel()
        if self.state == c.WorkerState.EXPLORING:
            self.get_logger().info(
                f'[{self.worker_id}] Nav2 action server & AMCL localized! Starting regional exploration.'
            )
            self.explorer.start_patrol()

    def _on_wp_reached(self, _wp_idx: int):
        self.last_progress_time = self.get_clock().now().nanoseconds / 1e9
        self.last_progress_pos = (self.current_x, self.current_y)
        self.consecutive_stuck_count = 0

    def _amcl_callback(self, msg: PoseWithCovarianceStamped):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.current_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        self.has_valid_pose = True
        self.peer_poses[self.worker_id] = (self.current_x, self.current_y)

    def _odom_callback(self, msg: Odometry):
        if not self.has_valid_pose:
            start_x, start_y, _ = c.ROBOT_START_POSITIONS.get(self.worker_id, (-5.0, 0.0, 0.0))
            self.current_x = start_x + msg.pose.pose.position.x
            self.current_y = start_y + msg.pose.pose.position.y
            q = msg.pose.pose.orientation
            self.current_yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            )
            self.has_valid_pose = True
            self.peer_poses[self.worker_id] = (self.current_x, self.current_y)

    def _scan_callback(self, msg: LaserScan):
        self._latest_scan = msg

    def _pose_info_callback(self, msg: TFMessage):
        for t in msg.transforms:
            name = t.child_frame_id.strip('/')
            if name in c.WORKER_IDS:
                x = float(t.transform.translation.x)
                y = float(t.transform.translation.y)
                q = t.transform.rotation
                yaw = math.atan2(
                    2.0 * (q.w * q.z + q.x * q.y),
                    1.0 - 2.0 * (q.y * q.y + q.z * q.z),
                )
                self._gz_poses[name] = (x, y)
                self._gz_poses_full[name] = (x, y, yaw)

    def _peer_status_callback(self, msg: WorkerStatus):
        if msg.worker_id in c.WORKER_IDS:
            self.peer_poses[msg.worker_id] = (float(msg.current_x), float(msg.current_y))

    def _get_consistent_coalition_poses(self) -> Dict[str, Tuple[float, float]]:
        """Return coalition poses from a single coordinate frame (Gazebo truth or AMCL)."""
        if self.coalition_workers and all(w in self._gz_poses for w in self.coalition_workers):
            return {w: self._gz_poses[w] for w in self.coalition_workers}
        poses = dict(self.peer_poses)
        poses[self.worker_id] = (float(self.current_x), float(self.current_y))
        return poses

    def _select_deliver_corridor_y(self, poses: Dict[str, Tuple[float, float]]) -> float:
        """Select the shared warehouse corridor Y for multi-robot DELIVER transit."""
        if self.active_box_id in self.detector.known_boxes:
            ref_y = float(self.detector.known_boxes[self.active_box_id][1])
        else:
            pts = [poses[w] for w in self.coalition_workers if w in poses]
            ref_y = (sum(p[1] for p in pts) / len(pts)) if pts else float(self.current_y)
        return float(min(c.CORRIDORS_Y, key=lambda cy: abs(cy - ref_y)))

    def _advance_deliver_staging(self):
        """Switch from corridor-exit staging to final delivery offset once past shelves."""
        if (
            self.state != c.WorkerState.BUSY
            or self.current_phase != c.TaskPhase.DELIVER
            or not self._deliver_staging_active
            or not self.has_valid_pose
        ):
            return
        dist_staging = math.hypot(
            self.current_x - STAGING_TARGET_X,
            self.current_y - self._deliver_corridor_y,
        )
        if self.current_x <= STAGING_CLEAR_X or (self.current_x <= -2.45 and dist_staging <= 0.45):
            self._deliver_staging_active = False
            tx, ty = self._final_deliver_target
            self.get_logger().info(
                f'[{self.worker_id}] Cleared corridor staging -> final DELIVER target ({tx:.2f}, {ty:.2f})'
            )
            if self.is_recovering:
                self._last_target = (float(tx), float(ty))
            else:
                self._navigate_to_target(tx, ty, c.TaskPhase.DELIVER, preempt=True)

    def _get_self_pose_for_convoy(self) -> Tuple[float, float, float]:
        """Return (x, y, yaw) in the same coordinate frame as the leader's trail."""
        if self._convoy_leader_id in self._gz_poses_full and self.worker_id in self._gz_poses_full:
            return self._gz_poses_full[self.worker_id]
        return (float(self.current_x), float(self.current_y), float(self.current_yaw))

    def _check_detection(self):
        if self.state in (c.WorkerState.EXPLORING, c.WorkerState.IDLE) and self.has_valid_pose:
            self.detector.check_nearby_boxes(self.current_x, self.current_y)
        self._advance_deliver_staging()

    def _convoy_control_tick(self):
        """Run at 20 Hz for cohesive multi-robot DELIVER: Leader SpeedLimit & Follower Pure-Pursuit."""
        if (
            self.state != c.WorkerState.BUSY
            or self.current_phase != c.TaskPhase.DELIVER
            or len(self.coalition_workers) < 2
            or self.is_recovering
            or not self.has_valid_pose
        ):
            return

        t_now = self.get_clock().now().nanoseconds / 1e9
        self._convoy_tick_count += 1
        poses = self._get_consistent_coalition_poses()

        if self._convoy_rank == 0:
            if (self._convoy_tick_count % 4) != 0:
                return
            leader_pose = poses.get(self.worker_id, (float(self.current_x), float(self.current_y)))
            follower_poses = [poses[w] for w in self.coalition_workers[1:] if w in poses]
            limit = compute_leader_speed_limit(
                leader_pose=leader_pose,
                follower_poses=follower_poses,
                delivery_goal=c.DELIVERY_GOAL,
                coalition_size=len(self.coalition_workers),
            )
            self._set_leader_speed_limit(limit)
            return

        if not self._convoy_follower_active:
            return

        leader_pose = poses.get(self._convoy_leader_id)
        if leader_pose is None:
            return

        self._convoy_trail.update(leader_pose[0], leader_pose[1], t_now)
        mx, my, myaw = self._get_self_pose_for_convoy()

        coalition_peer_poses = {
            w: poses[w] for w in self.coalition_workers if w != self.worker_id and w in poses
        }

        if self._latest_scan is not None:
            scan = self._latest_scan
            lidar_clearances = compute_non_peer_lidar_clearance(
                ranges=scan.ranges,
                angle_min=scan.angle_min,
                angle_increment=scan.angle_increment,
                range_min=scan.range_min,
                range_max=scan.range_max,
                robot_pose=(mx, my, myaw),
                coalition_peer_poses=list(coalition_peer_poses.values()),
            )
        else:
            lidar_clearances = (3.5, 3.5, 3.5)

        leader_in_delivery_zone = (
            leader_pose[0] <= -4.1
            or math.hypot(leader_pose[0] - c.DELIVERY_GOAL[0], leader_pose[1] - c.DELIVERY_GOAL[1]) <= 1.5
        )

        vx, wz, reached_final, is_direct = compute_follower_cmd(
            mx=mx,
            my=my,
            myaw=myaw,
            rank=self._convoy_rank,
            coalition_size=len(self.coalition_workers),
            trail=self._convoy_trail,
            coalition_peer_poses=coalition_peer_poses,
            predecessor_id=self._convoy_predecessor_id,
            final_target=self._final_deliver_target,
            leader_pose=leader_pose,
            leader_in_delivery_zone=leader_in_delivery_zone,
            lidar_clearances=lidar_clearances,
            is_direct_final=self._convoy_direct_final,
        )

        if is_direct and not self._convoy_direct_final:
            fx, fy = self._final_deliver_target
            self.get_logger().info(
                f'[{self.worker_id}] Convoy follower cleared shelves -> final DELIVER ({fx:.2f}, {fy:.2f})'
            )
        self._convoy_direct_final = is_direct

        if reached_final:
            self.get_logger().info(
                f'[{self.worker_id}] Convoy follower arrived at DELIVER target for {self.active_box_id}. '
                f'Holding IDLE.'
            )
            self._enter_idle(is_delivery=True)
            return

        cmd = Twist()
        cmd.linear.x = float(vx)
        cmd.angular.z = float(wz)
        self._publish_velocity(cmd)

    def _on_box_detected(self, box_id: str, _box_type: int, _bx: float, _by: float):
        """Handle BoxDetector hit by entering WAITING beside the discovered box."""
        if self.state == c.WorkerState.EXPLORING:
            self.get_logger().info(
                f'[{self.worker_id}] Transitioning to WAITING beside {box_id}. Halting patrol.'
            )
            self.state = c.WorkerState.WAITING
            self.active_box_id = box_id
            self.waiting_start_time = self.get_clock().now().nanoseconds / 1e9
            self.explorer.stop_patrol()
            self.cmd_vel_pub.publish(Twist())
            self._publish_status()

    def _box_completed_callback(self, msg: StringMsg):
        completed_id = msg.data
        self.detector.mark_box_completed(completed_id)
        self.delivery_idle_start_time = 0.0
        self.waiting_start_time = 0.0

        if self.active_box_id == completed_id:
            self.get_logger().info(
                f'[{self.worker_id}] Box {completed_id} officially completed by Queen! '
                f'Waiting {c.IDLE_RESUME_DELAY}s (K3) then resuming patrol.'
            )
            self._cancel_task_goal()
            self._cancel_timer('task_retry_timer')
            self._cancel_timer('nudge_stop_timer')
            self._cancel_recovery_timers()
            self._reset_convoy_state()
            self._deliver_staging_active = False
            self.coalition_workers = []

            self._cancel_timer('resume_timer')
            self.resume_timer = self.create_timer(c.IDLE_RESUME_DELAY, self._on_resume_timer)

    def _publish_status(self):
        t_now = self.get_clock().now().nanoseconds / 1e9

        # 1. Waiting Watchdog: Auto-resume patrol only if Queen could not dispatch for a long time
        if self.state == c.WorkerState.WAITING and self.waiting_start_time > 0.0:
            if (t_now - self.waiting_start_time) > WAITING_WATCHDOG_TIMEOUT:
                expired_box = self.active_box_id
                self.get_logger().warn(
                    f'[{self.worker_id}] Waiting watchdog expired ({WAITING_WATCHDOG_TIMEOUT:.0f}s) '
                    f'for {expired_box}. Releasing discovery lock and resuming patrol.'
                )
                self.detector.unmark_box_discovered(expired_box)
                self.state = c.WorkerState.EXPLORING
                self.active_box_id = ''
                self.waiting_start_time = 0.0
                self.explorer.start_patrol()

        # 2. Delivery Zone Nudge Watchdog: only nudge if IDLE short of delivery zone
        if self.state == c.WorkerState.IDLE and self.current_phase == c.TaskPhase.DELIVER and self.active_box_id:
            gx, gy = c.DELIVERY_GOAL
            in_zone = (
                (self.current_x <= -3.6 and abs(self.current_y) <= 2.8)
                or math.hypot(self.current_x - gx, self.current_y - gy) <= 2.4
            )
            if (
                not in_zone
                and self.delivery_idle_start_time > 0.0
                and (t_now - self.delivery_idle_start_time) > 3.0
            ):
                self.get_logger().info(
                    f'[{self.worker_id}] Still IDLE outside delivery zone awaiting Queen confirmation '
                    f'for {self.active_box_id}. Applying gentle forward nudge toward DELIVERY_GOAL.'
                )
                self.delivery_idle_start_time = t_now
                nudge = Twist()
                nudge.linear.x = 0.10
                self.cmd_vel_pub.publish(nudge)
                self._cancel_timer('nudge_stop_timer')
                self.nudge_stop_timer = self.create_timer(0.5, self._stop_delivery_nudge)

        # 3. Active Stuck & Escape Watchdog
        follower_expects_motion = False
        if self.state == c.WorkerState.BUSY and self._convoy_follower_active:
            if self._convoy_direct_final:
                follower_expects_motion = True
            else:
                poses = self._get_consistent_coalition_poses()
                pred_pose = poses.get(self._convoy_predecessor_id)
                if pred_pose is not None:
                    my_pose = poses.get(self.worker_id, (self.current_x, self.current_y))
                    follower_expects_motion = (
                        math.hypot(pred_pose[0] - my_pose[0], pred_pose[1] - my_pose[1]) > 0.58
                    )
        is_navigating = (
            (self.state == c.WorkerState.BUSY and (self.task_goal_handle is not None or follower_expects_motion))
            or (
                self.state == c.WorkerState.EXPLORING
                and getattr(self.explorer, 'current_goal_handle', None) is not None
            )
        )
        if is_navigating and not self.is_recovering:
            tx, ty = self._last_target
            dist_curr_target = math.hypot(self.current_x - tx, self.current_y - ty)
            dist_curr_goal = math.hypot(self.current_x - c.DELIVERY_GOAL[0], self.current_y - c.DELIVERY_GOAL[1])
            near_destination = (
                dist_curr_target < 0.55
                or (
                    self.current_phase == c.TaskPhase.DELIVER
                    and (dist_curr_goal < 1.2 or (self.current_x <= -4.4 and abs(self.current_y) <= 1.5))
                )
            )

            if self.state == c.WorkerState.BUSY and near_destination:
                self.last_progress_time = t_now
                self.last_progress_pos = (self.current_x, self.current_y)
            else:
                dist_moved = math.hypot(
                    self.current_x - self.last_progress_pos[0],
                    self.current_y - self.last_progress_pos[1],
                )
                if dist_moved < 0.08:
                    if self.last_progress_time == 0.0:
                        self.last_progress_time = t_now
                    elif (t_now - self.last_progress_time) > 7.5:
                        self.get_logger().warn(
                            f'[{self.worker_id}] STUCK DETECTED! Moved < 8cm in 7.5s while {self.state}. '
                            f'Executing escape maneuver...'
                        )
                        self.last_progress_time = 0.0
                        self._execute_escape_backup()
                else:
                    self.last_progress_time = t_now
                    self.last_progress_pos = (self.current_x, self.current_y)
                    self.consecutive_stuck_count = 0
        elif self.state == c.WorkerState.BUSY and self._convoy_follower_active and not self.is_recovering:
            # Follower is intentionally waiting close behind predecessor; keep progress timer fresh
            self.last_progress_time = t_now
            self.last_progress_pos = (self.current_x, self.current_y)

        status_msg = WorkerStatus()
        status_msg.worker_id = self.worker_id
        status_msg.state = self.state
        status_msg.current_x = float(self.current_x)
        status_msg.current_y = float(self.current_y)
        self.status_pub.publish(status_msg)

    def _task_assignment_callback(self, msg: TaskAssignment):
        self.detector.mark_box_claimed(msg.box_id)

        if self.worker_id in msg.assigned_workers:
            idx = msg.assigned_workers.index(self.worker_id)
            if idx < len(msg.target_x_list) and idx < len(msg.target_y_list):
                target_x = msg.target_x_list[idx]
                target_y = msg.target_y_list[idx]
            else:
                self.get_logger().error(
                    f'[{self.worker_id}] TaskAssignment targets list too short! Using current pose.'
                )
                target_x = float(self.current_x)
                target_y = float(self.current_y)

            self.get_logger().info(
                f'[{self.worker_id}] Task Assignment received: task={msg.task_id}, box={msg.box_id}, '
                f'phase={msg.phase} -> Target: ({target_x:.2f}, {target_y:.2f})'
            )
            self.current_task_id = msg.task_id
            self.current_phase = msg.phase
            self.active_box_id = msg.box_id
            self.coalition_workers = list(msg.assigned_workers)
            self._deliver_staging_active = False
            self.waiting_start_time = 0.0
            self.state = c.WorkerState.BUSY
            t_now = self.get_clock().now().nanoseconds / 1e9
            self.last_progress_time = t_now
            self.last_progress_pos = (self.current_x, self.current_y)
            self._publish_status()

            self.explorer.stop_patrol()
            self._cancel_recovery_timers()
            self._reset_convoy_state()
            self._cancel_timer('resume_timer')
            self._cancel_timer('task_retry_timer')
            self._cancel_timer('nudge_stop_timer')

            nav_x, nav_y = float(target_x), float(target_y)
            if msg.phase == c.TaskPhase.DELIVER and len(self.coalition_workers) >= 2:
                self._final_deliver_target = (nav_x, nav_y)
                poses = self._get_consistent_coalition_poses()
                self._deliver_corridor_y = self._select_deliver_corridor_y(poses)
                self._convoy_rank = self.coalition_workers.index(self.worker_id)
                self._convoy_leader_id = self.coalition_workers[0]

                if self._convoy_rank == 0:
                    self._set_leader_speed_limit(0.0)
                    if self.current_x > STAGING_CLEAR_X:
                        self._deliver_staging_active = True
                        nav_x = STAGING_TARGET_X
                        nav_y = self._deliver_corridor_y
                    self.get_logger().info(
                        f'[{self.worker_id}] Convoy LEADER for {msg.box_id} (chain={self.coalition_workers}) '
                        f'-> Target ({nav_x:.2f}, {nav_y:.2f})'
                    )
                else:
                    self._convoy_predecessor_id = self.coalition_workers[self._convoy_rank - 1]
                    self._convoy_follower_active = True
                    self._convoy_direct_final = False
                    self._last_target = (nav_x, nav_y)
                    self._last_phase = msg.phase
                    leader_pose = poses.get(self._convoy_leader_id, (float(self.current_x), float(self.current_y)))
                    self._convoy_trail.reset(leader_pose[0], leader_pose[1], t_now)
                    self._cancel_task_goal()
                    self.get_logger().info(
                        f'[{self.worker_id}] Convoy FOLLOWER #{self._convoy_rank} tracking '
                        f'{self._convoy_leader_id} trail (pred={self._convoy_predecessor_id}) for {msg.box_id}'
                    )
                    return

            self._navigate_to_target(nav_x, nav_y, msg.phase)
        elif self.state == c.WorkerState.WAITING and self.active_box_id == msg.box_id:
            self.get_logger().info(
                f'[{self.worker_id}] Box {msg.box_id} assigned to other coalition {msg.assigned_workers}. '
                f'Releasing WAITING lock and resuming exploration patrol.'
            )
            self.state = c.WorkerState.EXPLORING
            self.active_box_id = ''
            self.coalition_workers = []
            self.waiting_start_time = 0.0
            self._publish_status()
            self.explorer.start_patrol()

    def _bid_request_callback(self, msg: BidRequest):
        """Compute true Nav2 path length to requested box center and publish BidResponse."""
        if not self.has_valid_pose:
            return
        if self.state == c.WorkerState.BUSY:
            return
        if self.state == c.WorkerState.WAITING and self.active_box_id == msg.box_id:
            return
        if not self.path_client.server_is_ready():
            self.get_logger().warn(
                f'[{self.worker_id}] compute_path_to_pose server not ready; skipping bid for {msg.task_id}.'
            )
            return

        self._send_bid_path_goal(msg.task_id, msg.box_id, msg.target_x, msg.target_y, retries_left=1)

    def _send_bid_path_goal(
        self, task_id: str, box_id: str, target_x: float, target_y: float, retries_left: int
    ):
        goal_msg = ComputePathToPose.Goal()
        goal_msg.goal = PoseStamped()
        goal_msg.goal.header.frame_id = 'map'
        goal_msg.goal.pose.position.x = float(target_x)
        goal_msg.goal.pose.position.y = float(target_y)
        goal_msg.goal.pose.position.z = 0.0
        goal_msg.goal.pose.orientation.w = 1.0
        goal_msg.planner_id = ''
        goal_msg.use_start = False

        future = self.path_client.send_goal_async(goal_msg)
        future.add_done_callback(
            lambda fut, tid=task_id, bid=box_id, tx=target_x, ty=target_y, r=retries_left:
                self._bid_path_goal_response(tid, bid, tx, ty, r, fut)
        )

    def _bid_path_goal_response(
        self, task_id: str, box_id: str, target_x: float, target_y: float, retries_left: int, future
    ):
        try:
            goal_handle = future.result()
        except Exception as exc:
            self.get_logger().warn(f'[{self.worker_id}] Path bid goal error for {task_id}: {exc}')
            return

        if not goal_handle or not goal_handle.accepted:
            self.get_logger().info(
                f'[{self.worker_id}] Path planning goal rejected for {task_id} ({box_id}); no bid sent.'
            )
            return

        res_future = goal_handle.get_result_async()
        res_future.add_done_callback(
            lambda fut, tid=task_id, bid=box_id, tx=target_x, ty=target_y, r=retries_left:
                self._bid_path_result_callback(tid, bid, tx, ty, r, fut)
        )

    def _bid_path_result_callback(
        self, task_id: str, box_id: str, target_x: float, target_y: float, retries_left: int, future
    ):
        if self.state == c.WorkerState.BUSY:
            return

        try:
            wrapped = future.result()
        except Exception as exc:
            self.get_logger().warn(f'[{self.worker_id}] Path bid result error for {task_id}: {exc}')
            return

        if wrapped.status == GoalStatus.STATUS_CANCELED and retries_left > 0:
            self._send_bid_path_goal(task_id, box_id, target_x, target_y, retries_left - 1)
            return

        if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(
                f'[{self.worker_id}] Nav2 path planning failed (status={wrapped.status}) '
                f'for {task_id} ({box_id}); submitting no bid.'
            )
            return

        cost_distance = compute_path_length(wrapped.result.path.poses)
        if cost_distance < 0.0 or not math.isfinite(cost_distance):
            self.get_logger().info(
                f'[{self.worker_id}] Empty/invalid path for {task_id} ({box_id}); submitting no bid.'
            )
            return

        bid_msg = BidResponse()
        bid_msg.task_id = task_id
        bid_msg.worker_id = self.worker_id
        bid_msg.cost_distance = float(cost_distance)
        self.bid_res_pub.publish(bid_msg)
        self.get_logger().info(
            f'[{self.worker_id}] Submitted bid for {task_id} ({box_id}): '
            f'cost_distance={cost_distance:.2f}m'
        )

    def _clear_nav2_costmaps(self):
        """Asynchronously clear local and global costmaps to purge stale obstacle cells."""
        for client in (self._clear_local_costmap_client, self._clear_global_costmap_client):
            try:
                if client.service_is_ready():
                    client.call_async(ClearEntireCostmap.Request())
            except Exception:
                pass

    def _execute_escape_backup(self):
        """Execute a smooth velocity-pulsed reverse/unwedge maneuver from obstacles."""
        if self.is_recovering:
            return
        self.is_recovering = True

        self._cancel_timer('task_retry_timer')
        self._cancel_task_goal()
        if self.state == c.WorkerState.EXPLORING:
            self.explorer.stop_patrol()
        self._clear_nav2_costmaps()

        self.consecutive_stuck_count += 1
        nearest_corridor_y = min(c.CORRIDORS_Y, key=lambda cy: abs(cy - self.current_y))
        dy = nearest_corridor_y - self.current_y

        backup = Twist()
        facing_corridor = abs(dy) > 0.15 and (math.sin(self.current_yaw) * dy) > 0.05
        if self.consecutive_stuck_count == 1:
            backup.linear.x = 0.14 if facing_corridor else -0.18
            backup.angular.z = 0.45 if dy >= 0 else -0.45
            duration = 1.2
        elif self.consecutive_stuck_count == 2:
            backup.linear.x = -0.18
            backup.angular.z = -0.55 if dy >= 0 else 0.55
            duration = 1.4
        else:
            backup.linear.x = -0.16
            backup.angular.z = 0.80 if dy >= 0 else -0.80
            duration = 1.6
            self.consecutive_stuck_count = 0

        self._publish_velocity(backup)
        self._cancel_timer('recovery_pulse_timer')
        self._cancel_timer('recovery_timer')
        self.recovery_pulse_timer = self.create_timer(
            0.1, lambda msg=backup: self._publish_velocity(msg)
        )

        def _finish_recovery():
            self._cancel_recovery_timers()
            self._stop_motion()
            self.last_progress_time = 0.0
            self.last_progress_pos = (self.current_x, self.current_y)

            if self.state == c.WorkerState.BUSY and self._convoy_follower_active:
                self._convoy_follower_stuck_escapes += 1
                if self._convoy_follower_stuck_escapes < 2:
                    self.get_logger().info(
                        f'[{self.worker_id}] Escape backup completed in convoy follower mode; resuming trail tracking.'
                    )
                    return
                self._convoy_follower_active = False
                self._convoy_direct_final = False
                tx, ty = self._final_deliver_target
                if self.current_x > STAGING_CLEAR_X:
                    self._deliver_staging_active = True
                    tx, ty = STAGING_TARGET_X, self._deliver_corridor_y
                self.get_logger().warn(
                    f'[{self.worker_id}] Follower stuck twice; falling back to Nav2 toward ({tx:.2f}, {ty:.2f}).'
                )
                self._navigate_to_target(tx, ty, c.TaskPhase.DELIVER)
            elif self.state == c.WorkerState.BUSY and self._last_phase:
                tx, ty = self._last_target
                self.get_logger().info(
                    f'[{self.worker_id}] Escape backup completed. Re-routing to ({tx:.2f}, {ty:.2f})'
                )
                self._navigate_to_target(tx, ty, self._last_phase)
            elif self.state == c.WorkerState.EXPLORING:
                self.get_logger().info(
                    f'[{self.worker_id}] Escape backup completed in EXPLORING. Advancing waypoint!'
                )
                self.explorer._advance_waypoint()
                self.explorer.start_patrol()
            else:
                self.get_logger().info(
                    f'[{self.worker_id}] Escape backup completed while in {self.state}. Holding position in IDLE.'
                )
                self._stop_motion()

        self.recovery_timer = self.create_timer(duration, _finish_recovery)

    def _navigate_to_target(self, target_x: float, target_y: float, phase: str, preempt: bool = False):
        self._last_target = (float(target_x), float(target_y))
        self._last_phase = phase
        self._cancel_timer('task_retry_timer')
        if preempt:
            # Let Nav2 BT Navigator preempt smoothly without a cancel/halt abort race
            self._nav_goal_seq += 1
            self.task_goal_handle = None
        else:
            self._cancel_task_goal()
        self._nav_goal_seq += 1
        seq = self._nav_goal_seq

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.pose.position.x = float(target_x)
        goal_msg.pose.pose.position.y = float(target_y)
        goal_msg.pose.pose.position.z = 0.0
        goal_msg.pose.pose.orientation.w = 1.0

        if not self.task_nav_client.server_is_ready():
            self.get_logger().warn(f'[{self.worker_id}] Task nav action server not ready. Retrying in 2s...')
            self.task_retry_timer = self.create_timer(
                2.0, lambda tx=target_x, ty=target_y, p=phase: self._navigate_to_target(tx, ty, p)
            )
            return

        future = self.task_nav_client.send_goal_async(goal_msg)
        future.add_done_callback(
            lambda fut, p=phase, tx=target_x, ty=target_y, s=seq:
                self._task_goal_response(p, tx, ty, s, fut)
        )

    def _task_goal_response(self, phase: str, target_x: float, target_y: float, seq: int, future):
        if seq != self._nav_goal_seq:
            return
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn(
                f'[{self.worker_id}] Task goal for {phase} to ({target_x:.2f}, {target_y:.2f}) '
                f'REJECTED! Retrying in 1.5s...'
            )
            self._cancel_timer('task_retry_timer')
            self.task_retry_timer = self.create_timer(
                1.5, lambda tx=target_x, ty=target_y, p=phase: self._navigate_to_target(tx, ty, p)
            )
            return
        self.task_goal_handle = goal_handle
        res_future = goal_handle.get_result_async()
        res_future.add_done_callback(
            lambda fut, p=phase, tx=target_x, ty=target_y, s=seq:
                self._task_result_callback(p, tx, ty, s, fut)
        )

    def _task_result_callback(self, phase: str, target_x: float, target_y: float, seq: int, future):
        if seq != self._nav_goal_seq:
            return
        status = future.result().status
        self.task_goal_handle = None

        if self.state != c.WorkerState.BUSY or self.current_phase != phase:
            self.get_logger().info(
                f'[{self.worker_id}] Ignoring stale task result for {phase} with status {status} '
                f'(current state: {self.state}, current phase: {self.current_phase}).'
            )
            return

        dist_to_target = math.hypot(self.current_x - target_x, self.current_y - target_y)
        dist_goal = math.hypot(self.current_x - c.DELIVERY_GOAL[0], self.current_y - c.DELIVERY_GOAL[1])

        if phase == c.TaskPhase.DELIVER and self._deliver_staging_active:
            if (
                status == GoalStatus.STATUS_SUCCEEDED
                or self.current_x <= STAGING_CLEAR_X
                or (self.current_x <= -2.45 and dist_to_target <= 0.45)
            ):
                self._deliver_staging_active = False
                fx, fy = self._final_deliver_target
                self.get_logger().info(
                    f'[{self.worker_id}] Staging result (status={status}); '
                    f'advancing to final DELIVER ({fx:.2f}, {fy:.2f})'
                )
                self._navigate_to_target(fx, fy, c.TaskPhase.DELIVER)
                return
            if not self.is_recovering:
                self.get_logger().warn(
                    f'[{self.worker_id}] Corridor staging goal ended with status: {status}. '
                    f'Executing escape backup to re-plan...'
                )
                self._execute_escape_backup()
            return

        if status == GoalStatus.STATUS_SUCCEEDED:
            if phase == c.TaskPhase.GATHER and dist_to_target > 0.70:
                self.get_logger().warn(
                    f'[{self.worker_id}] Premature Nav2 STATUS_SUCCEEDED for GATHER at '
                    f'dist={dist_to_target:.2f}m; re-dispatching!'
                )
                self._cancel_timer('task_retry_timer')
                self.task_retry_timer = self.create_timer(
                    0.5, lambda tx=target_x, ty=target_y, p=phase: self._navigate_to_target(tx, ty, p)
                )
                return
            if phase == c.TaskPhase.DELIVER and dist_to_target > 1.6 and dist_goal > 2.2 and self.current_x > -3.6:
                self.get_logger().warn(
                    f'[{self.worker_id}] Premature Nav2 STATUS_SUCCEEDED for DELIVER at '
                    f'dist={dist_to_target:.2f}m; re-dispatching!'
                )
                self._cancel_timer('task_retry_timer')
                self.task_retry_timer = self.create_timer(
                    0.5, lambda tx=target_x, ty=target_y, p=phase: self._navigate_to_target(tx, ty, p)
                )
                return

            self.get_logger().info(f'[{self.worker_id}] Successfully arrived at {phase} target!')
            self._enter_idle(is_delivery=(phase == c.TaskPhase.DELIVER))
            if phase == c.TaskPhase.DELIVER:
                self.get_logger().info(
                    f'[{self.worker_id}] Arrived at DELIVER target for {self.active_box_id}. '
                    f'Waiting in IDLE for Queen box_completed confirmation.'
                )
            return

        if phase == c.TaskPhase.GATHER and dist_to_target <= 0.85:
            self.get_logger().info(
                f'[{self.worker_id}] Reached rendezvous proximity for GATHER '
                f'(dist: {dist_to_target:.2f}m <= 0.85m). Marking arrived!'
            )
            self._enter_idle(is_delivery=False)
            return

        in_delivery_proximity = (
            dist_to_target <= 1.6
            or dist_goal <= 2.2
            or (self.current_x <= -3.8 and abs(self.current_y) <= 2.5)
        )
        if phase == c.TaskPhase.DELIVER and (
            in_delivery_proximity or self.current_x <= -3.5 or dist_goal <= 2.4
        ):
            self.get_logger().info(
                f'[{self.worker_id}] Reached/near delivery zone for DELIVER '
                f'(dist_target: {dist_to_target:.2f}m, dist_goal: {dist_goal:.2f}m). Holding IDLE.'
            )
            self._enter_idle(is_delivery=True)
            return

        if not self.is_recovering:
            self.get_logger().warn(
                f'[{self.worker_id}] Task goal for {phase} ended with status: {status}. '
                f'Executing escape backup to trigger alternative path re-planning...'
            )
            self._execute_escape_backup()

    def _on_resume_timer(self):
        self._cancel_timer('resume_timer')
        self.resume_exploration()

    def resume_exploration(self):
        """Resume exploring after task completion (K3 rule)."""
        self._cancel_recovery_timers()
        self._reset_convoy_state()
        self._cancel_timer('task_retry_timer')
        self._cancel_timer('nudge_stop_timer')
        self._deliver_staging_active = False
        self.coalition_workers = []
        self._stop_motion()
        self.get_logger().info(f'[{self.worker_id}] Resuming exploration patrol.')
        self.state = c.WorkerState.EXPLORING
        self.active_box_id = ''
        self.current_task_id = ''
        self.current_phase = ''
        self._cancel_task_goal()
        self.explorer.start_patrol(
            resume_pose=(self.current_x, self.current_y) if self.has_valid_pose else None
        )
        self._publish_status()


def main(args=None):
    rclpy.init(args=args)
    node = WorkerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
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
