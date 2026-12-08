#!/usr/bin/env python3
"""Centralized MARVEL Multi-Robot Exploration Planner ROS 2 Node.

Loads the pretrained MARVEL PolicyNet once (GPU if available, else CPU),
subscribes to the live Fog-of-War /map, robot poses, and worker FSM states,
plans deconflicted cooperative exploration goals (x, y, heading) for all
EXPLORING workers, and publishes RViz graph/frontier/arrow markers.
"""

from collections import deque
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

from ament_index_python.packages import get_package_share_directory
from colony_config import config as c
from colony_interfaces.msg import WorkerStatus
from colony_worker.marvel.graph_manager import MarvelMultiRobotPlanner
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray


def resolve_default_checkpoint_path() -> str:
    """Locate fine-tuned MARVEL weights first, falling back to pretrained marvel_checkpoint.pth."""
    candidates = []
    filenames = ('marvel_finetuned.pth', 'marvel_checkpoint.pth')
    try:
        share = get_package_share_directory('colony_worker')
        for fname in filenames:
            candidates.append(os.path.join(share, 'models', fname))
    except Exception:
        pass
    here = os.path.dirname(os.path.realpath(__file__))
    for fname in filenames:
        candidates.append(os.path.abspath(os.path.join(here, '..', '..', 'models', fname)))
        candidates.append(os.path.join('/home/necdet/Colony-OSv2/src/colony_worker/models', fname))

    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) > 1024:
            return path
    return candidates[0] if candidates else ''


def is_goal_oscillating(history: Sequence[Tuple[float, float]]) -> bool:
    """Detect A<->B ping-pong or tight looping in recent exploration waypoints."""
    if len(history) >= 4:
        last4 = [(round(float(x), 1), round(float(y), 1)) for x, y in history[-4:]]
        if len(set(last4)) <= 2:
            return True
    if len(history) >= 6:
        xs = [float(pt[0]) for pt in history[-6:]]
        ys = [float(pt[1]) for pt in history[-6:]]
        if (max(xs) - min(xs)) <= 2.6 and (max(ys) - min(ys)) <= 2.6:
            return True
    return False


def compute_goal_commit_timeout(initial_dist_m: float) -> float:
    """Compute distance-proportional Nav2 commit timeout so 2-hop diagonals are never cut short."""
    return max(14.0, 6.0 + float(initial_dist_m) / 0.25)


def should_replan_worker(
    dist_to_goal: float,
    yaw_err_rad: float,
    dwell_sec: float,
    elapsed_sec: float,
    prev_utility: float,
    live_utility: float,
    has_global_frontiers: bool,
    commit_timeout_sec: float = 24.0,
    no_progress_sec: float = 0.0,
    stall_timeout_sec: float = 8.0,
) -> bool:
    """Decide whether an exploring worker should receive a fresh MARVEL waypoint."""
    arrived_and_swept = (
        (dist_to_goal <= 0.42 and yaw_err_rad <= 0.35 and dwell_sec >= 0.4)
        or (dwell_sec >= 2.2)
    )
    goal_already_explored = (
        prev_utility > 0.0 and live_utility <= 0.0 and has_global_frontiers and elapsed_sec >= 2.0
    )
    stalled = no_progress_sec >= stall_timeout_sec
    return bool(arrived_and_swept or stalled or elapsed_sec >= commit_timeout_sec or goal_already_explored)


class ExplorationCompletionTracker:
    """Box-count-agnostic detector for autonomous completion of arena exploration."""

    def __init__(
        self,
        min_elapsed_sec: float = 15.0,
        min_explored_cells: int = 2500,
        zero_frontier_hold_sec: float = 4.0,
        plateau_hold_sec: float = 25.0,
        plateau_min_ratio: float = 0.85,
        plateau_max_utility: float = 3.0,
    ):
        self.min_elapsed_sec = float(min_elapsed_sec)
        self.min_explored_cells = int(min_explored_cells)
        self.zero_frontier_hold_sec = float(zero_frontier_hold_sec)
        self.plateau_hold_sec = float(plateau_hold_sec)
        self.plateau_min_ratio = float(plateau_min_ratio)
        self.plateau_max_utility = float(plateau_max_utility)

        self.completed: bool = False
        self._no_frontier_since: Optional[float] = None
        self._plateau_since: Optional[float] = None
        self._plateau_ref_cells: int = 0

    def update(
        self,
        t_now: float,
        first_seen_t: float,
        explored_cells: int,
        arena_total_cells: int,
        frontier_count: int,
        max_utility: float,
        active_exploring_count: int,
    ) -> bool:
        """Update exploration saturation state; return True once exploration is genuinely done."""
        if self.completed:
            return True

        t_now = float(t_now)
        if (t_now - float(first_seen_t)) < self.min_elapsed_sec or int(explored_cells) < self.min_explored_cells:
            self._no_frontier_since = None
            self._plateau_since = None
            self._plateau_ref_cells = int(explored_cells)
            return False

        if int(frontier_count) == 0 or float(max_utility) <= 0.0:
            if self._no_frontier_since is None:
                self._no_frontier_since = t_now
            elif (t_now - self._no_frontier_since) >= self.zero_frontier_hold_sec:
                self.completed = True
                return True
        else:
            self._no_frontier_since = None

        ratio = float(explored_cells) / max(1, int(arena_total_cells))
        if (
            ratio >= self.plateau_min_ratio
            and float(max_utility) <= self.plateau_max_utility
            and int(active_exploring_count) >= 1
        ):
            growth_thresh = max(20, int(0.003 * max(1, int(arena_total_cells))))
            if self._plateau_since is None or (int(explored_cells) - self._plateau_ref_cells) >= growth_thresh:
                self._plateau_since = t_now
                self._plateau_ref_cells = int(explored_cells)
            elif (t_now - self._plateau_since) >= self.plateau_hold_sec:
                self.completed = True
                return True
        else:
            self._plateau_since = None
            self._plateau_ref_cells = int(explored_cells)

        return False


class MarvelPlannerNode(Node):
    """Coordinates MARVEL PolicyNet frontier & heading planning across the worker fleet."""

    def __init__(self):
        super().__init__('marvel_planner_node')

        default_ckpt = resolve_default_checkpoint_path()
        self.declare_parameter('checkpoint_path', default_ckpt)
        self.declare_parameter('greedy', True)
        self.declare_parameter('plan_period_sec', 0.8)
        # Pure verbatim MARVEL PolicyNet parameters (ZERO hand-crafted logit override!)
        self.declare_parameter('edge_hop_radius', 2.90)
        self.declare_parameter('mask_peer_fov_frontiers', True)
        self.declare_parameter('fast_guidepost_commute', True)
        self.declare_parameter('utility_prior_weight', 0.0)
        self.declare_parameter('guidepost_prior_weight', 0.0)
        self.declare_parameter('min_utility', 2)

        ckpt_path = self.get_parameter('checkpoint_path').get_parameter_value().string_value
        self.greedy = self.get_parameter('greedy').get_parameter_value().bool_value
        plan_period = self.get_parameter('plan_period_sec').get_parameter_value().double_value
        edge_hop_radius = self.get_parameter('edge_hop_radius').get_parameter_value().double_value
        mask_peer_fov = self.get_parameter('mask_peer_fov_frontiers').get_parameter_value().bool_value
        fast_commute = self.get_parameter('fast_guidepost_commute').get_parameter_value().bool_value
        u_prior = self.get_parameter('utility_prior_weight').get_parameter_value().double_value
        g_prior = self.get_parameter('guidepost_prior_weight').get_parameter_value().double_value
        min_utility = self.get_parameter('min_utility').get_parameter_value().integer_value

        self.planner = MarvelMultiRobotPlanner(
            checkpoint_path=ckpt_path,
            edge_hop_radius=edge_hop_radius,
            mask_peer_fov_frontiers=mask_peer_fov,
            fast_guidepost_commute=fast_commute,
            utility_prior_weight=u_prior,
            guidepost_prior_weight=g_prior,
            min_utility=min_utility,
        )

        self.latest_grid: Optional[np.ndarray] = None
        self.map_resolution: float = c.FOG_MAP_RESOLUTION
        self.map_origin_x: float = c.WAREHOUSE_X_BOUNDS[0] - 0.4
        self.map_origin_y: float = c.WAREHOUSE_Y_BOUNDS[0] - 0.4

        self.worker_poses: Dict[str, Tuple[float, float, float]] = {}
        self.worker_states: Dict[str, str] = {w: c.WorkerState.EXPLORING for w in c.WORKER_IDS}
        # worker_id -> (x, y, yaw, assigned_time_sec, assigned_utility)
        self._active_goals: Dict[str, Tuple[float, float, float, float, float]] = {}
        self._worker_first_seen_t: Dict[str, float] = {}
        self._goal_arrived_t: Dict[str, float] = {}
        self._goal_progress: Dict[str, Tuple[float, float, float]] = {}
        self._goal_history: Dict[str, deque] = {w: deque(maxlen=6) for w in c.WORKER_IDS}
        self._visited_history: Dict[str, deque] = {w: deque(maxlen=6) for w in c.WORKER_IDS}
        self._committed_branch: Dict[str, Tuple[float, float, float]] = {}
        self.stall_timeout_sec: float = 8.0
        self.initial_sweep_grace_sec: float = 6.0

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(OccupancyGrid, c.TOPIC_MAP, self._map_callback, map_qos)
        self.create_subscription(WorkerStatus, c.TOPIC_WORKER_STATUS, self._status_callback, 20)
        self.create_subscription(TFMessage, '/world/warehouse/pose/info', self._pose_info_callback, 10)

        self.goal_pubs = {
            w: self.create_publisher(PoseStamped, f'/{w}/marvel_goal', 10)
            for w in c.WORKER_IDS
        }
        self.marker_pub = self.create_publisher(MarkerArray, c.TOPIC_MARVEL_MARKERS, 10)
        complete_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.complete_pub = self.create_publisher(Bool, c.TOPIC_EXPLORATION_COMPLETE, complete_qos)
        self.complete_pub.publish(Bool(data=False))
        self.completion_tracker = ExplorationCompletionTracker()
        self._exploration_complete: bool = False

        self.plan_timer = self.create_timer(max(0.25, float(plan_period)), self._plan_tick)

        self.get_logger().info(
            f'[MARVEL] Planner online | weights_loaded={self.planner.weights_loaded} '
            f'| device={self.planner.device_str} | hop={edge_hop_radius:.2f} '
            f'| prior=({u_prior:.1f},{g_prior:.1f}) | ckpt={os.path.basename(ckpt_path)}'
        )

    @staticmethod
    def _quat_to_yaw(q) -> float:
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    def _map_callback(self, msg: OccupancyGrid) -> None:
        w = int(msg.info.width)
        h = int(msg.info.height)
        if w <= 0 or h <= 0 or len(msg.data) != w * h:
            return
        self.latest_grid = np.asarray(msg.data, dtype=np.int8).reshape(h, w)
        self.map_resolution = float(msg.info.resolution)
        self.map_origin_x = float(msg.info.origin.position.x)
        self.map_origin_y = float(msg.info.origin.position.y)

    def _status_callback(self, msg: WorkerStatus) -> None:
        if msg.worker_id in c.WORKER_IDS:
            self.worker_states[msg.worker_id] = msg.state
            if msg.state != c.WorkerState.EXPLORING:
                self._active_goals.pop(msg.worker_id, None)
                self._goal_arrived_t.pop(msg.worker_id, None)
                self._goal_progress.pop(msg.worker_id, None)
                self._committed_branch.pop(msg.worker_id, None)
                self._goal_history[msg.worker_id].clear()
                self._visited_history[msg.worker_id].clear()

    def _pose_info_callback(self, msg: TFMessage) -> None:
        t_now = self.get_clock().now().nanoseconds / 1e9
        for t in msg.transforms:
            name = t.child_frame_id.strip('/')
            if name in c.WORKER_IDS:
                x = float(t.transform.translation.x)
                y = float(t.transform.translation.y)
                yaw = self._quat_to_yaw(t.transform.rotation)
                self.worker_poses[name] = (x, y, yaw)
                if name not in self._worker_first_seen_t:
                    self._worker_first_seen_t[name] = t_now
                self.planner.mark_robot_observation(x, y, yaw)

    def _plan_tick(self) -> None:
        if self.latest_grid is None or not self.worker_poses:
            return

        exploring = [
            w for w in c.WORKER_IDS
            if self.worker_states.get(w) == c.WorkerState.EXPLORING and w in self.worker_poses
        ]
        if not exploring:
            return

        now = self.get_clock().now().to_msg()
        t_now = self.get_clock().now().nanoseconds / 1e9

        if self._exploration_complete:
            self._active_goals.clear()
            self._publish_markers(now, [])
            return

        # Decide WHICH exploring workers actually need a fresh MARVEL goal right now:
        #   - no active goal yet, OR still in initial 360-deg startup sweep (never lock pre-sweep targets),
        #   - arrived near active goal (<= 0.75m),
        #   - active goal was a frontier target whose utility dropped to 0 (already explored by self/peer!),
        #   - commit timeout elapsed.
        needs_replan = []
        reserved_targets: Dict[str, Tuple[float, float, float]] = {}
        has_global_frontiers = (
            self.planner.last_utilities.size > 0 and float(np.max(self.planner.last_utilities)) > 0.0
        )

        for wid in exploring:
            rx, ry, ryaw = self.worker_poses[wid]
            if wid in self._committed_branch:
                bx, by, expire_t = self._committed_branch[wid]
                branch_u = self.planner.get_utility_near_world(bx, by)
                if (
                    t_now >= expire_t
                    or math.hypot(rx - bx, ry - by) <= 1.2
                    or branch_u <= 0.0
                    or not has_global_frontiers
                ):
                    self._committed_branch.pop(wid, None)

            first_t = self._worker_first_seen_t.get(wid, t_now)
            in_startup_sweep = (t_now - first_t) < self.initial_sweep_grace_sec
            prev = self._active_goals.get(wid)
            if prev is None or in_startup_sweep:
                needs_replan.append(wid)
                continue

            px, py, pyaw, t_set, prev_u = prev
            dist_to_prev = math.hypot(rx - px, ry - py)
            best_d, best_t, init_d = self._goal_progress.get(
                wid, (dist_to_prev, t_set, max(dist_to_prev, 2.0))
            )
            if dist_to_prev <= 0.55:
                arr_t = self._goal_arrived_t.setdefault(wid, t_now)
                dwell = t_now - arr_t
                no_progress_sec = 0.0
                self._goal_progress[wid] = (min(best_d, dist_to_prev), t_now, init_d)
            else:
                self._goal_arrived_t.pop(wid, None)
                dwell = 0.0
                if dist_to_prev <= best_d - 0.25:
                    self._goal_progress[wid] = (dist_to_prev, t_now, init_d)
                    no_progress_sec = 0.0
                else:
                    no_progress_sec = max(0.0, t_now - best_t)
            yaw_err = abs(math.atan2(math.sin(ryaw - pyaw), math.cos(ryaw - pyaw)))
            elapsed = t_now - t_set
            live_u = self.planner.get_utility_near_world(px, py)
            dynamic_timeout = compute_goal_commit_timeout(init_d)
            if should_replan_worker(
                dist_to_goal=dist_to_prev,
                yaw_err_rad=yaw_err,
                dwell_sec=dwell,
                elapsed_sec=elapsed,
                prev_utility=prev_u,
                live_utility=live_u,
                has_global_frontiers=has_global_frontiers,
                commit_timeout_sec=dynamic_timeout,
                no_progress_sec=no_progress_sec,
                stall_timeout_sec=self.stall_timeout_sec,
            ):
                if dist_to_prev <= 0.75:
                    self._visited_history[wid].append((round(px, 1), round(py, 1)))
                needs_replan.append(wid)
            else:
                reserved_targets[wid] = (px, py, pyaw)

        avoid_nodes_world: Dict[str, List[Tuple[float, float]]] = {}
        peer_pose_list = [
            (self.worker_poses[w][0], self.worker_poses[w][1])
            for w in exploring if w in self.worker_poses
        ]
        for wid in needs_replan:
            first_t = self._worker_first_seen_t.get(wid, t_now)
            if (t_now - first_t) < self.initial_sweep_grace_sec:
                continue
            if wid not in self._committed_branch and has_global_frontiers:
                if is_goal_oscillating(list(self._goal_history[wid])):
                    other_peers = [
                        (self.worker_poses[w][0], self.worker_poses[w][1])
                        for w in exploring if w != wid and w in self.worker_poses
                    ]
                    target = self.planner.pick_branch_target_world(
                        self.worker_poses[wid],
                        reserved_targets_world=reserved_targets,
                        peer_poses_world=other_peers or peer_pose_list,
                    )
                    if target is not None:
                        self._committed_branch[wid] = (target[0], target[1], t_now + 30.0)
                        self._goal_history[wid].clear()
                        self.get_logger().info(
                            f'[MARVEL:branch_lock] {wid} oscillation detected -> '
                            f'committing to frontier ({target[0]:.2f}, {target[1]:.2f})'
                        )
            if wid not in self._committed_branch:
                rx, ry, _ = self.worker_poses[wid]
                recent: List[Tuple[float, float]] = []
                for hx, hy in reversed(self._visited_history[wid]):
                    if math.hypot(hx - rx, hy - ry) >= 0.7:
                        pt = (hx, hy)
                        if pt not in recent:
                            recent.append(pt)
                        if len(recent) >= 2:
                            break
                if recent:
                    avoid_nodes_world[wid] = recent

        committed_targets_world = {
            w: (b[0], b[1]) for w, b in self._committed_branch.items() if w in needs_replan
        }

        # Refresh graph & run pure MARVEL PolicyNet ONLY for workers needing a goal,
        # while feeding teammates' committed goals via reserved_targets so peers never collide on targets.
        plan_targets = needs_replan if needs_replan else [exploring[0]]
        plans = self.planner.plan_for_workers(
            ros_grid=self.latest_grid,
            resolution=self.map_resolution,
            origin_x=self.map_origin_x,
            origin_y=self.map_origin_y,
            robot_poses_world=self.worker_poses,
            exploring_workers=plan_targets,
            greedy=self.greedy,
            reserved_targets_world=reserved_targets,
            avoid_nodes_world=avoid_nodes_world,
            committed_targets_world=committed_targets_world,
        )

        for wid in needs_replan:
            if wid not in plans:
                continue
            tx, ty, tyaw, util, mode = plans[wid]
            first_t = self._worker_first_seen_t.get(wid, t_now)
            if (t_now - first_t) >= self.initial_sweep_grace_sec:
                rx, ry, _ = self.worker_poses[wid]
                init_d = math.hypot(tx - rx, ty - ry)
                self._active_goals[wid] = (tx, ty, tyaw, t_now, util)
                self._goal_progress[wid] = (init_d, t_now, init_d)
                self._goal_arrived_t.pop(wid, None)
                self._goal_history[wid].append((round(tx, 1), round(ty, 1)))
            goal_msg = PoseStamped()
            goal_msg.header.stamp = now
            goal_msg.header.frame_id = 'map'
            goal_msg.pose.position.x = float(tx)
            goal_msg.pose.position.y = float(ty)
            goal_msg.pose.position.z = 0.0
            goal_msg.pose.orientation.z = math.sin(tyaw / 2.0)
            goal_msg.pose.orientation.w = math.cos(tyaw / 2.0)
            self.goal_pubs[wid].publish(goal_msg)
            prob = self.planner.last_action_probs.get(wid, 0.0)
            self.get_logger().info(
                f'[MARVEL:{mode}] {wid} -> ({tx:.2f}, {ty:.2f}, yaw={math.degrees(tyaw):.0f} deg) '
                f'utility={util:.1f} nn_p={prob:.2f}',
                throttle_duration_sec=1.2,
            )

        self._publish_markers(now, exploring)

        explored_cells = int(np.count_nonzero(self.latest_grid >= 0))
        res_m = max(1e-3, float(self.map_resolution))
        arena_total_cells = int(round((c.WAREHOUSE_WIDTH * c.WAREHOUSE_HEIGHT) / (res_m * res_m)))
        frontier_count = int(self.planner.last_frontiers_world.shape[0])
        max_u = (
            float(np.max(self.planner.last_utilities))
            if self.planner.last_utilities.size > 0
            else 0.0
        )
        earliest_t = min(self._worker_first_seen_t.values()) if self._worker_first_seen_t else t_now
        if self.completion_tracker.update(
            t_now=t_now,
            first_seen_t=earliest_t,
            explored_cells=explored_cells,
            arena_total_cells=arena_total_cells,
            frontier_count=frontier_count,
            max_utility=max_u,
            active_exploring_count=len(exploring),
        ):
            self._exploration_complete = True
            self._active_goals.clear()
            self.complete_pub.publish(Bool(data=True))
            self.get_logger().info(
                f'[MARVEL] Exploration complete (frontiers={frontier_count}, max_u={max_u:.1f}, '
                f'explored_cells={explored_cells}) -> signaling fleet to return to start positions and park!'
            )
            self._publish_markers(now, [])

    def _publish_markers(self, stamp, exploring_workers) -> None:
        arr = MarkerArray()

        # 1. Graph edges
        edge_m = Marker()
        edge_m.header.frame_id = 'map'
        edge_m.header.stamp = stamp
        edge_m.ns = 'marvel_edges'
        edge_m.id = 0
        edge_m.type = Marker.LINE_LIST
        edge_m.action = Marker.ADD
        edge_m.scale.x = 0.03
        edge_m.color.r = 0.35
        edge_m.color.g = 0.55
        edge_m.color.b = 0.85
        edge_m.color.a = 0.35
        for (x0, y0), (x1, y1) in self.planner.last_edges_world:
            edge_m.points.append(Point(x=float(x0), y=float(y0), z=0.06))
            edge_m.points.append(Point(x=float(x1), y=float(y1), z=0.06))
        arr.markers.append(edge_m)

        # 2. Graph nodes (blue = explored, bright orange = frontier utility > 0)
        nodes = self.planner.last_nodes_world
        utils = self.planner.last_utilities
        node_m = Marker()
        node_m.header.frame_id = 'map'
        node_m.header.stamp = stamp
        node_m.ns = 'marvel_nodes'
        node_m.id = 1
        node_m.type = Marker.SPHERE_LIST
        node_m.action = Marker.ADD
        node_m.scale.x = 0.18
        node_m.scale.y = 0.18
        node_m.scale.z = 0.18
        for idx in range(nodes.shape[0]):
            node_m.points.append(Point(x=float(nodes[idx, 0]), y=float(nodes[idx, 1]), z=0.08))
            col = Marker().color
            if idx < utils.shape[0] and utils[idx] > 0.0:
                col.r, col.g, col.b, col.a = 1.0, 0.55, 0.05, 0.90
            else:
                col.r, col.g, col.b, col.a = 0.30, 0.55, 0.85, 0.55
            node_m.colors.append(col)
        arr.markers.append(node_m)

        # 3. Active frontier points (magenta)
        frontiers = self.planner.last_frontiers_world
        fr_m = Marker()
        fr_m.header.frame_id = 'map'
        fr_m.header.stamp = stamp
        fr_m.ns = 'marvel_frontiers'
        fr_m.id = 2
        fr_m.type = Marker.POINTS
        fr_m.action = Marker.ADD
        fr_m.scale.x = 0.14
        fr_m.scale.y = 0.14
        fr_m.color.r = 1.0
        fr_m.color.g = 0.15
        fr_m.color.b = 0.85
        fr_m.color.a = 0.85
        for idx in range(frontiers.shape[0]):
            fr_m.points.append(Point(x=float(frontiers[idx, 0]), y=float(frontiers[idx, 1]), z=0.07))
        arr.markers.append(fr_m)

        # 4. Selected MARVEL goal heading arrows per worker
        worker_colors = {
            'worker_1': (0.1, 1.0, 0.25),
            'worker_2': (1.0, 0.85, 0.05),
            'worker_3': (0.0, 0.85, 1.0),
        }
        for idx, wid in enumerate(c.WORKER_IDS):
            goal = self._active_goals.get(wid)
            arrow = Marker()
            arrow.header.frame_id = 'map'
            arrow.header.stamp = stamp
            arrow.ns = 'marvel_goals'
            arrow.id = 10 + idx
            if goal is None or wid not in exploring_workers:
                arrow.action = Marker.DELETE
                arr.markers.append(arrow)
                continue
            tx, ty, tyaw, _t_set, _u = goal
            r_col, g_col, b_col = worker_colors.get(wid, (1.0, 1.0, 1.0))
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.pose.position.x = float(tx)
            arrow.pose.position.y = float(ty)
            arrow.pose.position.z = 0.15
            arrow.pose.orientation.z = math.sin(tyaw / 2.0)
            arrow.pose.orientation.w = math.cos(tyaw / 2.0)
            arrow.scale.x = 0.95
            arrow.scale.y = 0.14
            arrow.scale.z = 0.14
            arrow.color.r = r_col
            arrow.color.g = g_col
            arrow.color.b = b_col
            arrow.color.a = 0.95
            arr.markers.append(arrow)

        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = MarvelPlannerNode()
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
