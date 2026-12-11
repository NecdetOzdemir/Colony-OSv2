"""
worker_node.py - Autonomous MARVEL camera worker FSM, RGB-D detection, auction bidding, and convoy transport.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

from action_msgs.msg import GoalStatus
from colony_config import config as c
from colony_interfaces.msg import BidRequest, BidResponse, TaskAssignment, WorkerStatus
from colony_worker.camera_box_detector import CameraBoxDetector
from colony_worker.convoy_controller import (
    LeaderTrail,
    compute_follower_cmd,
    compute_leader_speed_limit,
    compute_non_peer_lidar_clearance,
    should_fallback_convoy_to_nav2,
)
from colony_worker.marvel_explorer import MarvelExplorer
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav2_msgs.msg import SpeedLimit
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String as StringMsg
from tf2_msgs.msg import TFMessage

WAITING_WATCHDOG_TIMEOUT: float = 45.0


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
    corridor_y: float = 0.0,
) -> float:
    """Scalar remaining Euclidean distance to Home Base delivery goal."""
    _ = corridor_y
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
    """Decide convoy pacing action ('HOLD', 'RESUME', 'RESUME_TIMEOUT', or 'NONE')."""
    if len(coalition_workers) < 2 or worker_id not in poses:
        return ('RESUME', 0.0) if is_holding else ('NONE', 0.0)

    mx, my = poses[worker_id]
    gx, gy = delivery_goal
    if math.hypot(mx - gx, my - gy) <= c.DELIVERY_COMPLETE_RADIUS:
        return ('RESUME', 0.0) if is_holding else ('NONE', 0.0)

    my_rem = delivery_progress_remaining(mx, my, gx, gy, corridor_y)
    max_lagging_sep = 0.0
    for peer in coalition_workers:
        if peer == worker_id or peer not in poses:
            continue
        px, py = poses[peer]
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
    """Autonomous worker node managing MARVEL camera exploration, RGB-D detection, and coalition transport."""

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
        start_x, start_y, start_yaw = c.ROBOT_START_POSITIONS.get(self.worker_id, (-14.0, 0.0, 0.0))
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
        self.peer_states: Dict[str, str] = {w: c.WorkerState.EXPLORING for w in c.WORKER_IDS}
        self._gz_poses: Dict[str, Tuple[float, float]] = {}
        self._gz_poses_full: Dict[str, Tuple[float, float, float]] = {}
        self._latest_scan: Optional[LaserScan] = None
        self._final_deliver_target: Tuple[float, float] = c.DELIVERY_GOAL
        self._convoy_rank: int = -1
        self._convoy_follower_active: bool = False
        self._convoy_direct_final: bool = False
        self._convoy_leader_id: str = ''
        self._convoy_predecessor_id: str = ''
        self._convoy_trail = LeaderTrail()
        self._convoy_follower_stuck_escapes: int = 0
        self._convoy_progress_anchor_pos: Optional[Tuple[float, float]] = None
        self._convoy_progress_anchor_time: float = 0.0
        self._leader_speed_limit_last: float = -1.0
        self._convoy_tick_count: int = 0

        self.odom_sub = self.create_subscription(
            Odometry,
            f'/{self.worker_id}/odom',
            self._odom_callback,
            10,
        )
        self.scan_sub = self.create_subscription(
            LaserScan,
            f'/{self.worker_id}/depth_scan',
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

        # RGB-D visual box check (5 Hz) & smooth convoy control (20 Hz)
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

        self.detector = CameraBoxDetector(
            node=self,
            worker_id=self.worker_id,
            on_box_detected_cb=self._on_box_detected,
            seed=self.random_seed,
        )
        self.explorer = MarvelExplorer(
            node=self,
            worker_id=self.worker_id,
            on_waypoint_reached=self._on_wp_reached,
            get_pose_cb=lambda: (float(self.current_x), float(self.current_y), float(self.current_yaw)),
            publish_vel_cb=self._publish_velocity,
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
        self.last_progress_pos = (start_x, start_y)
        self.last_progress_time = 0.0
        self.is_recovering = False
        self.consecutive_stuck_count = 0
        self._last_target = (start_x, start_y)
        self._last_phase = ''
        self.recovery_timer = None
        self.recovery_pulse_timer = None

        self.exploration_complete: bool = False
        self.is_returning_home: bool = False
        self.is_parked_home: bool = False
        complete_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.explore_complete_sub = self.create_subscription(
            Bool,
            c.TOPIC_EXPLORATION_COMPLETE,
            self._exploration_complete_callback,
            complete_qos,
        )

        self.get_logger().info(
            f'[{self.worker_id}] MARVEL Camera Worker online in state: {self.state} (seed={self.random_seed}).'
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
        self._convoy_progress_anchor_pos = None
        self._convoy_progress_anchor_time = 0.0
        if self._leader_speed_limit_last > 0.0:
            self._set_leader_speed_limit(0.0)

    def _enter_idle(self, is_delivery: bool = False):
        """Transition worker cleanly to IDLE, stopping velocity and recovery timers."""
        self._cancel_timer('nudge_stop_timer')
        self._cancel_recovery_timers()
        self._reset_convoy_state()
        self.state = c.WorkerState.IDLE
        self._stop_motion()
        self.last_progress_time = 0.0
        if is_delivery:
            self.delivery_idle_start_time = self.get_clock().now().nanoseconds / 1e9
        self._publish_status()

    def _stop_delivery_nudge(self):
        self._cancel_timer('nudge_stop_timer')
        self.cmd_vel_pub.publish(Twist())

    def _check_nav_ready(self):
        if not self.has_valid_pose:
            return
        if not self.explorer.nav_client.server_is_ready():
            return

        self.init_timer.cancel()
        if self.exploration_complete:
            self._start_return_home()
        elif self.state == c.WorkerState.EXPLORING:
            self.get_logger().info(
                f'[{self.worker_id}] Nav2 ready & Fog-of-War TF active! Starting MARVEL camera exploration.'
            )
            self.explorer.start_patrol()

    def _exploration_complete_callback(self, msg: Bool):
        if not msg.data:
            return
        self.exploration_complete = True
        if (
            self.has_valid_pose
            and self.state == c.WorkerState.EXPLORING
            and not self.is_returning_home
            and not self.is_parked_home
        ):
            self._start_return_home()

    def _start_return_home(self):
        """Navigate back to configured start pose and park cleanly when exploration finishes."""
        self.explorer.stop_patrol()
        self._cancel_recovery_timers()
        self._reset_convoy_state()
        self._cancel_timer('task_retry_timer')
        self._cancel_timer('resume_timer')
        self._cancel_timer('nudge_stop_timer')

        self.state = c.WorkerState.EXPLORING
        self.is_returning_home = True
        self.is_parked_home = False
        self.active_box_id = ''
        self.current_task_id = ''
        self.current_phase = 'RETURN_HOME'

        hx, hy, hyaw = c.ROBOT_START_POSITIONS.get(self.worker_id, (-14.0, 0.0, 0.0))
        if self.has_valid_pose and math.hypot(self.current_x - hx, self.current_y - hy) <= 0.35:
            self._finish_park_home()
            return

        self.get_logger().info(
            f'[{self.worker_id}] Exploration complete! Returning to start position ({hx:.2f}, {hy:.2f}) to park.'
        )
        t_now = self.get_clock().now().nanoseconds / 1e9
        self.last_progress_time = t_now
        self.last_progress_pos = (self.current_x, self.current_y)
        self._navigate_to_target(hx, hy, 'RETURN_HOME', target_yaw=hyaw)
        self._publish_status()

    def _finish_park_home(self):
        """Stop at Home Base start position and transition into parked IDLE state."""
        self.is_returning_home = False
        self.is_parked_home = True
        self.current_phase = ''
        self.active_box_id = ''
        self._cancel_task_goal()
        self._enter_idle(is_delivery=False)
        self.get_logger().info(f'[{self.worker_id}] Parked cleanly at Home Base start position.')

    def _on_wp_reached(self, _wp_idx: int):
        self.last_progress_time = self.get_clock().now().nanoseconds / 1e9
        self.last_progress_pos = (self.current_x, self.current_y)
        self.consecutive_stuck_count = 0

    def _odom_callback(self, msg: Odometry):
        if not self.has_valid_pose:
            start_x, start_y, _ = c.ROBOT_START_POSITIONS.get(self.worker_id, (-14.0, 0.0, 0.0))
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
                if name == self.worker_id:
                    self.current_x = x
                    self.current_y = y
                    self.current_yaw = yaw
                    self.has_valid_pose = True
                    self.peer_poses[self.worker_id] = (x, y)

    def _peer_status_callback(self, msg: WorkerStatus):
        if msg.worker_id in c.WORKER_IDS and msg.worker_id != self.worker_id:
            self.peer_poses[msg.worker_id] = (float(msg.current_x), float(msg.current_y))
            self.peer_states[msg.worker_id] = msg.state

    def _get_consistent_coalition_poses(self) -> Dict[str, Tuple[float, float]]:
        if self.coalition_workers and all(w in self._gz_poses for w in self.coalition_workers):
            return {w: self._gz_poses[w] for w in self.coalition_workers}
        poses = dict(self.peer_poses)
        poses[self.worker_id] = (float(self.current_x), float(self.current_y))
        return poses

    def _get_self_pose_for_convoy(self) -> Tuple[float, float, float]:
        if self._convoy_leader_id in self._gz_poses_full and self.worker_id in self._gz_poses_full:
            return self._gz_poses_full[self.worker_id]
        return (float(self.current_x), float(self.current_y), float(self.current_yaw))

    def _check_detection(self):
        if self.state == c.WorkerState.EXPLORING and self.has_valid_pose:
            busy_peers = [
                self._gz_poses.get(w, self.peer_poses[w])
                for w, st in self.peer_states.items()
                if w != self.worker_id and st == c.WorkerState.BUSY and w in self.peer_poses
            ]
            self.detector.check_nearby_boxes(
                self.current_x, self.current_y, self.current_yaw, busy_peer_poses=busy_peers
            )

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
            lidar_clearances = (c.CAMERA_MAX_RANGE, c.CAMERA_MAX_RANGE, c.CAMERA_MAX_RANGE)

        gx, gy = c.DELIVERY_GOAL
        leader_in_delivery_zone = (
            math.hypot(leader_pose[0] - gx, leader_pose[1] - gy) <= c.DELIVERY_COMPLETE_RADIUS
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
                f'[{self.worker_id}] Convoy follower entered Home Base bay -> final DELIVER ({fx:.2f}, {fy:.2f})'
            )
        self._convoy_direct_final = is_direct

        if reached_final:
            self.get_logger().info(
                f'[{self.worker_id}] Convoy follower arrived at DELIVER target for {self.active_box_id}. Holding IDLE.'
            )
            self._enter_idle(is_delivery=True)
            return

        cmd = Twist()
        cmd.linear.x = float(vx)
        cmd.angular.z = float(wz)
        self._publish_velocity(cmd)

    def _on_box_detected(self, box_id: str, _box_type: int, _bx: float, _by: float):
        """Handle RGB-D BoxDetector hit by entering WAITING beside the discovered box."""
        if self.state == c.WorkerState.EXPLORING:
            self.get_logger().info(
                f'[{self.worker_id}] Transitioning to WAITING for visually discovered {box_id}. Halting exploration.'
            )
            self.is_returning_home = False
            self.is_parked_home = False
            self._cancel_task_goal()
            self._cancel_timer('task_retry_timer')
            self.state = c.WorkerState.WAITING
            self.active_box_id = box_id
            self.waiting_start_time = self.get_clock().now().nanoseconds / 1e9
            self.explorer.stop_patrol()
            self._stop_motion()
            self._publish_status()

    def _box_completed_callback(self, msg: StringMsg):
        completed_id = msg.data
        self.detector.mark_box_completed(completed_id)
        self.delivery_idle_start_time = 0.0
        self.waiting_start_time = 0.0

        if self.active_box_id == completed_id or (
            self.state == c.WorkerState.IDLE and self.current_phase == c.TaskPhase.DELIVER
        ):
            self.get_logger().info(
                f'[{self.worker_id}] Box {completed_id} officially completed by Queen! '
                f'Waiting {c.IDLE_RESUME_DELAY}s (K3) then resuming MARVEL exploration.'
            )
            self._cancel_task_goal()
            self._cancel_timer('task_retry_timer')
            self._cancel_timer('nudge_stop_timer')
            self._cancel_recovery_timers()
            self._reset_convoy_state()
            self.coalition_workers = []

            self._cancel_timer('resume_timer')
            self.resume_timer = self.create_timer(c.IDLE_RESUME_DELAY, self._on_resume_timer)

    def _publish_status(self):
        t_now = self.get_clock().now().nanoseconds / 1e9
        gx, gy = c.DELIVERY_GOAL

        # 1. Waiting Watchdog
        if self.state == c.WorkerState.WAITING and self.waiting_start_time > 0.0:
            if (t_now - self.waiting_start_time) > WAITING_WATCHDOG_TIMEOUT:
                expired_box = self.active_box_id
                self.get_logger().warn(
                    f'[{self.worker_id}] Waiting watchdog expired ({WAITING_WATCHDOG_TIMEOUT:.0f}s) '
                    f'for {expired_box}. Resuming MARVEL exploration.'
                )
                self.detector.unmark_box_discovered(expired_box)
                self.state = c.WorkerState.EXPLORING
                self.active_box_id = ''
                self.waiting_start_time = 0.0
                if self.exploration_complete:
                    self._start_return_home()
                else:
                    self.explorer.start_patrol()

        # 2. Delivery Zone Nudge Watchdog
        if self.state == c.WorkerState.IDLE and self.current_phase == c.TaskPhase.DELIVER and self.active_box_id:
            in_zone = math.hypot(self.current_x - gx, self.current_y - gy) <= c.DELIVERY_COMPLETE_RADIUS
            if (
                not in_zone
                and self.delivery_idle_start_time > 0.0
                and (t_now - self.delivery_idle_start_time) > 3.0
            ):
                self.delivery_idle_start_time = t_now
                nudge = Twist()
                nudge.linear.x = 0.12
                self.cmd_vel_pub.publish(nudge)
                self._cancel_timer('nudge_stop_timer')
                self.nudge_stop_timer = self.create_timer(0.5, self._stop_delivery_nudge)

        # 3. Active Stuck & Escape Watchdog
        follower_expects_motion = False
        if self.state == c.WorkerState.BUSY and self._convoy_follower_active:
            poses = self._get_consistent_coalition_poses()
            leader_pose = poses.get(self._convoy_leader_id)
            leader_in_delivery = (
                leader_pose is not None
                and math.hypot(leader_pose[0] - gx, leader_pose[1] - gy) <= c.DELIVERY_COMPLETE_RADIUS
            )
            pred_pose = poses.get(self._convoy_predecessor_id)
            my_pose = poses.get(self.worker_id, (self.current_x, self.current_y))
            pred_dist = (
                math.hypot(pred_pose[0] - my_pose[0], pred_pose[1] - my_pose[1])
                if pred_pose is not None
                else 0.0
            )
            follower_expects_motion = self._convoy_direct_final or leader_in_delivery or (pred_dist > 0.78)

            if not self.is_recovering:
                elapsed = (
                    (t_now - self._convoy_progress_anchor_time)
                    if self._convoy_progress_anchor_pos is not None
                    else 0.0
                )
                fallback_nav2, reset_anchor = should_fallback_convoy_to_nav2(
                    cur_pos=(self.current_x, self.current_y),
                    anchor_pos=self._convoy_progress_anchor_pos,
                    elapsed_sec=elapsed,
                    expects_motion=follower_expects_motion,
                )
                if fallback_nav2:
                    tx, ty = self._final_deliver_target
                    self.get_logger().warn(
                        f'[{self.worker_id}] Convoy follower stalled (<0.45m net progress in 15s) '
                        f'for {self.active_box_id}. Falling back to Nav2 DELIVER -> ({tx:.2f}, {ty:.2f}).'
                    )
                    self._convoy_follower_active = False
                    self._convoy_direct_final = False
                    self._convoy_progress_anchor_pos = None
                    self._convoy_progress_anchor_time = 0.0
                    self._stop_motion()
                    self._navigate_to_target(tx, ty, c.TaskPhase.DELIVER)
                    follower_expects_motion = False
                elif reset_anchor:
                    self._convoy_progress_anchor_pos = (self.current_x, self.current_y)
                    self._convoy_progress_anchor_time = t_now
        is_navigating = (
            (self.state == c.WorkerState.BUSY and (self.task_goal_handle is not None or follower_expects_motion))
            or (self.is_returning_home and self.task_goal_handle is not None)
            or (
                self.state == c.WorkerState.EXPLORING
                and not self.is_returning_home
                and getattr(self.explorer, 'current_goal_handle', None) is not None
            )
        )
        if is_navigating and not self.is_recovering:
            tx, ty = self._last_target
            dist_curr_target = math.hypot(self.current_x - tx, self.current_y - ty)
            dist_curr_goal = math.hypot(self.current_x - gx, self.current_y - gy)
            near_destination = (
                (self.current_phase == c.TaskPhase.GATHER and dist_curr_target < 0.30)
                or (self.is_returning_home and dist_curr_target < 0.35)
                or (
                    self.current_phase != c.TaskPhase.GATHER
                    and not self.is_returning_home
                    and dist_curr_target < 0.55
                )
                or (self.current_phase == c.TaskPhase.DELIVER and dist_curr_goal < 1.6)
            )

            if (self.state == c.WorkerState.BUSY or self.is_returning_home) and near_destination:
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
            self.last_progress_time = t_now
            self.last_progress_pos = (self.current_x, self.current_y)

        status_msg = WorkerStatus()
        status_msg.worker_id = self.worker_id
        status_msg.state = self.state
        status_msg.current_x = float(self.current_x)
        status_msg.current_y = float(self.current_y)
        self.status_pub.publish(status_msg)

    def _task_assignment_callback(self, msg: TaskAssignment):
        # Suppress visual re-detection of any box claimed by Queen
        if msg.phase == c.TaskPhase.GATHER and msg.target_x_list and msg.target_y_list:
            cx = sum(msg.target_x_list) / len(msg.target_x_list)
            cy = sum(msg.target_y_list) / len(msg.target_y_list)
            self.detector.mark_box_claimed(msg.box_id, cx, cy)
        else:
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
            self.waiting_start_time = 0.0
            self.is_returning_home = False
            self.is_parked_home = False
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
                self._convoy_rank = self.coalition_workers.index(self.worker_id)
                self._convoy_leader_id = self.coalition_workers[0]

                if self._convoy_rank == 0:
                    self._set_leader_speed_limit(0.0)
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
                        f'{self._convoy_leader_id} trail for {msg.box_id}'
                    )
                    return

            self._navigate_to_target(nav_x, nav_y, msg.phase)
        elif self.state == c.WorkerState.WAITING:
            same_box = self.active_box_id == msg.box_id
            if not same_box and self.active_box_id in self.detector.known_boxes and msg.target_x_list:
                kx, ky, _, _ = self.detector.known_boxes[self.active_box_id]
                cx = sum(msg.target_x_list) / len(msg.target_x_list)
                cy = sum(msg.target_y_list) / len(msg.target_y_list)
                same_box = math.hypot(kx - cx, ky - cy) <= 1.6
            if same_box:
                self.get_logger().info(
                    f'[{self.worker_id}] Box {msg.box_id} assigned to {msg.assigned_workers}. '
                    f'Releasing WAITING lock and resuming MARVEL exploration.'
                )
                self.state = c.WorkerState.EXPLORING
                self.active_box_id = ''
                self.coalition_workers = []
                self.waiting_start_time = 0.0
                self._publish_status()
                if self.exploration_complete:
                    self._start_return_home()
                else:
                    self.explorer.start_patrol()

    def _bid_request_callback(self, msg: BidRequest):
        """Compute true Nav2 path length to requested box center and publish BidResponse.

        Note: Queen's AuctionAllocator rejects bids from the auction's own finder, so
        WAITING workers that independently spotted the same box still submit valid bids.
        """
        if not self.has_valid_pose or self.state == c.WorkerState.BUSY:
            return
        if self.state == c.WorkerState.WAITING and self.active_box_id == msg.box_id:
            return
        if not self.path_client.server_is_ready():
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
        except Exception:
            return
        if not goal_handle or not goal_handle.accepted:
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
        except Exception:
            return

        if wrapped.status == GoalStatus.STATUS_CANCELED and retries_left > 0:
            self._send_bid_path_goal(task_id, box_id, target_x, target_y, retries_left - 1)
            return

        if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            # In a partially dark map, fall back to penalized Euclidean estimate so distant
            # exploring helpers can still join multi-robot coalitions cleanly
            cost_distance = math.hypot(target_x - self.current_x, target_y - self.current_y) * 1.35
        else:
            cost_distance = compute_path_length(wrapped.result.path.poses)
            if cost_distance < 0.0 or not math.isfinite(cost_distance):
                return

        bid_msg = BidResponse()
        bid_msg.task_id = task_id
        bid_msg.worker_id = self.worker_id
        bid_msg.cost_distance = float(cost_distance)
        self.bid_res_pub.publish(bid_msg)
        self.get_logger().info(
            f'[{self.worker_id}] Submitted bid for {task_id} ({box_id}): cost_distance={cost_distance:.2f}m'
        )

    def _clear_nav2_costmaps(self):
        for client in (self._clear_local_costmap_client, self._clear_global_costmap_client):
            try:
                if client.service_is_ready():
                    client.call_async(ClearEntireCostmap.Request())
            except Exception:
                pass

    def _execute_escape_backup(self):
        """Execute a smooth reverse/turn unwedge maneuver away from frontal camera obstacles."""
        if self.is_recovering:
            return
        self.is_recovering = True

        self._cancel_timer('task_retry_timer')
        self._cancel_task_goal()
        if self.state == c.WorkerState.EXPLORING:
            self.explorer.stop_patrol()
        self._clear_nav2_costmaps()

        self.consecutive_stuck_count += 1
        w_idx = c.WORKER_IDS.index(self.worker_id) if self.worker_id in c.WORKER_IDS else 0
        turn_sign = 1.0 if ((w_idx + self.consecutive_stuck_count) % 2 == 0) else -1.0
        if self._latest_scan is not None:
            scan = self._latest_scan
            _, d_left, d_right = compute_non_peer_lidar_clearance(
                ranges=scan.ranges,
                angle_min=scan.angle_min,
                angle_increment=scan.angle_increment,
                range_min=scan.range_min,
                range_max=scan.range_max,
                robot_pose=(self.current_x, self.current_y, self.current_yaw),
                coalition_peer_poses=[],
            )
            if abs(d_left - d_right) >= 0.15:
                turn_sign = 1.0 if d_left > d_right else -1.0

        backup = Twist()
        backup.linear.x = -0.20
        backup.angular.z = turn_sign * (0.65 if self.consecutive_stuck_count <= 2 else 0.95)
        base_dur = 1.1 if self.consecutive_stuck_count == 1 else 1.4
        duration = base_dur + 0.20 * w_idx
        if self.consecutive_stuck_count >= 3:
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

            if self.is_returning_home:
                hx, hy, hyaw = c.ROBOT_START_POSITIONS.get(self.worker_id, (-14.0, 0.0, 0.0))
                self._navigate_to_target(hx, hy, 'RETURN_HOME', target_yaw=hyaw)
            elif self.state == c.WorkerState.BUSY and self._convoy_follower_active:
                self._convoy_follower_stuck_escapes += 1
                if self._convoy_follower_stuck_escapes < 2:
                    return
                self._convoy_follower_active = False
                self._convoy_direct_final = False
                tx, ty = self._final_deliver_target
                self._navigate_to_target(tx, ty, c.TaskPhase.DELIVER)
            elif self.state == c.WorkerState.BUSY and self._last_phase:
                tx, ty = self._last_target
                self._navigate_to_target(tx, ty, self._last_phase)
            elif self.state == c.WorkerState.EXPLORING:
                self.explorer._advance_waypoint()
                self.explorer.start_patrol()
            else:
                self._stop_motion()

        self.recovery_timer = self.create_timer(duration, _finish_recovery)

    def _navigate_to_target(
        self,
        target_x: float,
        target_y: float,
        phase: str,
        preempt: bool = False,
        target_yaw: float = 0.0,
    ):
        self._last_target = (float(target_x), float(target_y))
        self._last_phase = phase
        self._cancel_timer('task_retry_timer')
        if preempt:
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
        goal_msg.pose.pose.orientation.z = math.sin(float(target_yaw) / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(float(target_yaw) / 2.0)

        if not self.task_nav_client.server_is_ready():
            self.task_retry_timer = self.create_timer(
                2.0,
                lambda tx=target_x, ty=target_y, p=phase, y=target_yaw:
                    self._navigate_to_target(tx, ty, p, target_yaw=y),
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

        gx, gy = c.DELIVERY_GOAL
        dist_to_target = math.hypot(self.current_x - target_x, self.current_y - target_y)
        dist_goal = math.hypot(self.current_x - gx, self.current_y - gy)

        if phase == 'RETURN_HOME':
            if not self.is_returning_home:
                return
            if status == GoalStatus.STATUS_SUCCEEDED or dist_to_target <= 0.45:
                self._finish_park_home()
            elif not self.is_recovering:
                self.get_logger().warn(
                    f'[{self.worker_id}] RETURN_HOME goal ended with status={status}. Retrying via escape backup...'
                )
                self._execute_escape_backup()
            return

        if self.state != c.WorkerState.BUSY or self.current_phase != phase:
            return

        if status == GoalStatus.STATUS_SUCCEEDED:
            if phase == c.TaskPhase.GATHER and dist_to_target > 0.75:
                self._cancel_timer('task_retry_timer')
                self.task_retry_timer = self.create_timer(
                    0.5, lambda tx=target_x, ty=target_y, p=phase: self._navigate_to_target(tx, ty, p)
                )
                return
            if phase == c.TaskPhase.DELIVER and dist_to_target > 1.8 and dist_goal > c.DELIVERY_COMPLETE_RADIUS:
                self._cancel_timer('task_retry_timer')
                self.task_retry_timer = self.create_timer(
                    0.5, lambda tx=target_x, ty=target_y, p=phase: self._navigate_to_target(tx, ty, p)
                )
                return

            self.get_logger().info(f'[{self.worker_id}] Successfully arrived at {phase} target!')
            self._enter_idle(is_delivery=(phase == c.TaskPhase.DELIVER))
            return

        if phase == c.TaskPhase.GATHER and dist_to_target <= 0.65:
            self._enter_idle(is_delivery=False)
            return

        if phase == c.TaskPhase.DELIVER and (
            dist_to_target <= 1.6 or dist_goal <= c.DELIVERY_COMPLETE_RADIUS
        ):
            self._enter_idle(is_delivery=True)
            return

        if not self.is_recovering:
            self.get_logger().warn(
                f'[{self.worker_id}] Task goal for {phase} ended with status={status}. Executing escape backup...'
            )
            self._execute_escape_backup()

    def _on_resume_timer(self):
        self._cancel_timer('resume_timer')
        self.resume_exploration()

    def resume_exploration(self):
        """Resume MARVEL camera exploration after task completion (K3 rule)."""
        self._cancel_recovery_timers()
        self._reset_convoy_state()
        self._cancel_timer('task_retry_timer')
        self._cancel_timer('nudge_stop_timer')
        self.coalition_workers = []
        self._stop_motion()
        self.get_logger().info(f'[{self.worker_id}] Resuming MARVEL camera exploration.')
        self.state = c.WorkerState.EXPLORING
        self.active_box_id = ''
        self.current_task_id = ''
        self.current_phase = ''
        self._cancel_task_goal()
        if self.exploration_complete:
            self._start_return_home()
            return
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
