"""In-process ROS 2 telemetry observer and action/service helper.

Uses use_sim_time=False on the observer node so wall-clock deadlines remain
responsive even if Gazebo /clock pauses or stalls, while capturing /clock
sim-time values alongside all telemetry samples.
"""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from tests.e2e.helpers.telemetry_checks import OdomSample, PoseSample


@dataclass(frozen=True)
class RecordedEvent:
    wall_t: float
    sim_t: float
    payload: Dict[str, Any]


class RosTelemetryObserver:
    """Thread-safe background rclpy observer for opaque-box E2E tests."""

    def __init__(self, worker_ids: Sequence[str] = (
        "worker_1", "worker_2", "worker_3"
    )):
        self.worker_ids = tuple(worker_ids)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._owns_rclpy_init = False

        self._node = None
        self._executor = None

        # Telemetry buffers
        self.sim_time_sec: float = 0.0
        self.clock_samples: List[Tuple[float, float]] = []
        self.box_discoveries: List[RecordedEvent] = []
        self.worker_statuses: Dict[str, List[RecordedEvent]] = {
            w: [] for w in self.worker_ids
        }
        self.bid_requests: List[RecordedEvent] = []
        self.bid_responses: List[RecordedEvent] = []
        self.task_assignments: List[RecordedEvent] = []
        self.box_completed: List[RecordedEvent] = []
        self.marker_events: List[RecordedEvent] = []
        self.entity_poses: Dict[str, List[PoseSample]] = {}
        self.latest_entity_poses: Dict[str, PoseSample] = {}
        self.odom_samples: Dict[str, List[OdomSample]] = {
            w: [] for w in self.worker_ids
        }
        self.amcl_samples: Dict[str, List[PoseSample]] = {
            w: [] for w in self.worker_ids
        }
        self.cmd_vel_samples: Dict[str, List[Tuple[float, float, float]]] = {
            w: [] for w in self.worker_ids
        }
        self.scan_counts: Dict[str, int] = {w: 0 for w in self.worker_ids}
        self.last_scan_len: Dict[str, int] = {w: 0 for w in self.worker_ids}
        self.tf_edges: Set[Tuple[str, str]] = set()
        self.tf_static_edges: Set[Tuple[str, str]] = set()

        self._cmd_vel_pubs: Dict[str, Any] = {}
        self._task_assign_pub: Any = None
        self._nav_clients: Dict[str, Any] = {}
        self._path_clients: Dict[str, Any] = {}

    def __enter__(self) -> "RosTelemetryObserver":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def start(self) -> None:
        """Lazily initialize rclpy, subscribe to topics, and spin in thread."""
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import (
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from rclpy.action import ActionClient
        from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
        from nav_msgs.msg import Odometry
        from nav2_msgs.action import ComputePathToPose, NavigateToPose
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import LaserScan
        from std_msgs.msg import String as StringMsg
        from tf2_msgs.msg import TFMessage
        from visualization_msgs.msg import MarkerArray
        from colony_interfaces.msg import (
            BidRequest,
            BidResponse,
            BoxDiscovery,
            TaskAssignment,
            WorkerStatus,
        )

        fastdds_xml = (
            Path(__file__).resolve().parents[3]
            / "src"
            / "colony_bringup"
            / "config"
            / "fastdds_shm.xml"
        )
        if fastdds_xml.is_file():
            os.environ.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE", str(fastdds_xml))
        os.environ.setdefault("ROS_LOCALHOST_ONLY", "1")
        os.environ.setdefault("IGN_IP", "127.0.0.1")
        os.environ.setdefault("GZ_IP", "127.0.0.1")

        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy_init = True

        node_name = f"e2e_observer_{int(time.time() * 1000) % 1000000}"
        self._node = Node(
            node_name,
            parameter_overrides=[
                Parameter("use_sim_time", Parameter.Type.BOOL, False)
            ],
        )

        qos_static = QoSProfile(
            depth=100,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )

        self._node.create_subscription(
            Clock, "/clock", self._on_clock, 10
        )
        self._node.create_subscription(
            BoxDiscovery, "/box_discovered", self._on_box_discovered, 50
        )
        self._node.create_subscription(
            WorkerStatus, "/worker_status", self._on_worker_status, 50
        )
        self._node.create_subscription(
            BidRequest, "/bid_request", self._on_bid_request, 50
        )
        self._node.create_subscription(
            BidResponse, "/bid_response", self._on_bid_response, 50
        )
        self._node.create_subscription(
            TaskAssignment, "/task_assignment", self._on_task_assignment, 50
        )
        self._node.create_subscription(
            StringMsg, "/box_completed", self._on_box_completed, 50
        )
        self._node.create_subscription(
            MarkerArray, "/discovered_boxes_markers", self._on_markers, 50
        )
        self._node.create_subscription(
            TFMessage, "/world/warehouse/pose/info", self._on_pose_info, 50
        )
        self._node.create_subscription(
            TFMessage, "/tf", self._on_tf, 100
        )
        self._node.create_subscription(
            TFMessage, "/tf_static", self._on_tf_static, qos_static
        )
        self._task_assign_pub = self._node.create_publisher(
            TaskAssignment, "/task_assignment", 10
        )

        for wid in self.worker_ids:
            self._node.create_subscription(
                Odometry,
                f"/{wid}/odom",
                lambda msg, w=wid: self._on_odom(w, msg),
                50,
            )
            self._node.create_subscription(
                PoseWithCovarianceStamped,
                f"/{wid}/amcl_pose",
                lambda msg, w=wid: self._on_amcl(w, msg),
                20,
            )
            self._node.create_subscription(
                LaserScan,
                f"/{wid}/scan",
                lambda msg, w=wid: self._on_scan(w, msg),
                20,
            )
            self._node.create_subscription(
                Twist,
                f"/{wid}/cmd_vel",
                lambda msg, w=wid: self._on_cmd_vel(w, msg),
                50,
            )
            self._cmd_vel_pubs[wid] = self._node.create_publisher(
                Twist, f"/{wid}/cmd_vel", 10
            )
            self._nav_clients[wid] = ActionClient(
                self._node, NavigateToPose, f"/{wid}/navigate_to_pose"
            )
            self._path_clients[wid] = ActionClient(
                self._node, ComputePathToPose, f"/{wid}/compute_path_to_pose"
            )

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._spin_loop, daemon=True
        )
        self._thread.start()

    def _spin_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._executor.spin_once(timeout_sec=0.05)
            except Exception:
                if self._stop_event.is_set():
                    break

    def stop(self) -> None:
        """Stop background executor thread and clean up ROS 2 node."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._executor is not None and self._node is not None:
            try:
                self._executor.remove_node(self._node)
            except Exception:
                pass
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        self._executor = None
        if self._owns_rclpy_init:
            import rclpy
            if rclpy.ok():
                try:
                    rclpy.shutdown()
                except Exception:
                    pass
            self._owns_rclpy_init = False

    def _current_sim_time(self) -> float:
        return self.sim_time_sec

    def _on_clock(self, msg) -> None:
        sim_t = float(msg.clock.sec) + float(msg.clock.nanosec) / 1e9
        wall_t = time.monotonic()
        with self._lock:
            self.sim_time_sec = sim_t
            self.clock_samples.append((wall_t, sim_t))

    def _on_box_discovered(self, msg) -> None:
        wall_t = time.monotonic()
        with self._lock:
            self.box_discoveries.append(RecordedEvent(
                wall_t=wall_t,
                sim_t=self.sim_time_sec,
                payload={
                    "box_id": msg.box_id,
                    "box_type": int(msg.box_type),
                    "x": float(msg.x),
                    "y": float(msg.y),
                    "discovered_by": msg.discovered_by,
                },
            ))

    def _on_worker_status(self, msg) -> None:
        wall_t = time.monotonic()
        with self._lock:
            self.worker_statuses.setdefault(msg.worker_id, []).append(
                RecordedEvent(
                    wall_t=wall_t,
                    sim_t=self.sim_time_sec,
                    payload={
                        "worker_id": msg.worker_id,
                        "state": msg.state,
                        "x": float(msg.current_x),
                        "y": float(msg.current_y),
                    },
                )
            )

    def _on_bid_request(self, msg) -> None:
        wall_t = time.monotonic()
        with self._lock:
            self.bid_requests.append(RecordedEvent(
                wall_t=wall_t,
                sim_t=self.sim_time_sec,
                payload={
                    "task_id": msg.task_id,
                    "box_id": msg.box_id,
                    "target_x": float(msg.target_x),
                    "target_y": float(msg.target_y),
                },
            ))

    def _on_bid_response(self, msg) -> None:
        wall_t = time.monotonic()
        with self._lock:
            self.bid_responses.append(RecordedEvent(
                wall_t=wall_t,
                sim_t=self.sim_time_sec,
                payload={
                    "task_id": msg.task_id,
                    "worker_id": msg.worker_id,
                    "cost_distance": float(msg.cost_distance),
                },
            ))

    def _on_task_assignment(self, msg) -> None:
        wall_t = time.monotonic()
        with self._lock:
            self.task_assignments.append(RecordedEvent(
                wall_t=wall_t,
                sim_t=self.sim_time_sec,
                payload={
                    "task_id": msg.task_id,
                    "box_id": msg.box_id,
                    "box_type": int(msg.box_type),
                    "phase": msg.phase,
                    "assigned_workers": list(msg.assigned_workers),
                    "target_x_list": list(msg.target_x_list),
                    "target_y_list": list(msg.target_y_list),
                },
            ))

    def _on_box_completed(self, msg) -> None:
        wall_t = time.monotonic()
        with self._lock:
            self.box_completed.append(RecordedEvent(
                wall_t=wall_t,
                sim_t=self.sim_time_sec,
                payload={"box_id": msg.data},
            ))

    def _on_markers(self, msg) -> None:
        wall_t = time.monotonic()
        markers = [
            {"ns": m.ns, "id": int(m.id), "action": int(m.action)}
            for m in msg.markers
        ]
        with self._lock:
            self.marker_events.append(RecordedEvent(
                wall_t=wall_t,
                sim_t=self.sim_time_sec,
                payload={"markers": markers},
            ))

    def _on_pose_info(self, msg) -> None:
        with self._lock:
            t_sim = self.sim_time_sec
            for tf_msg in msg.transforms:
                name = tf_msg.child_frame_id.strip("/").split("/")[-1]
                if not (
                    name.startswith("worker_") or name.startswith("box_")
                ):
                    continue
                tr = tf_msg.transform.translation
                rot = tf_msg.transform.rotation
                sample = PoseSample(
                    t=t_sim,
                    x=float(tr.x),
                    y=float(tr.y),
                    z=float(tr.z),
                    qx=float(rot.x),
                    qy=float(rot.y),
                    qz=float(rot.z),
                    qw=float(rot.w),
                )
                self.entity_poses.setdefault(name, []).append(sample)
                self.latest_entity_poses[name] = sample

    def _on_tf(self, msg) -> None:
        with self._lock:
            for t in msg.transforms:
                self.tf_edges.add(
                    (t.header.frame_id.strip("/"), t.child_frame_id.strip("/"))
                )

    def _on_tf_static(self, msg) -> None:
        with self._lock:
            for t in msg.transforms:
                self.tf_static_edges.add(
                    (t.header.frame_id.strip("/"), t.child_frame_id.strip("/"))
                )

    def _on_odom(self, worker_id: str, msg) -> None:
        with self._lock:
            t_sim = self.sim_time_sec
            pos = msg.pose.pose.position
            tw = msg.twist.twist
            self.odom_samples.setdefault(worker_id, []).append(OdomSample(
                t=t_sim,
                x=float(pos.x),
                y=float(pos.y),
                vx=float(tw.linear.x),
                wz=float(tw.angular.z),
            ))

    def _on_amcl(self, worker_id: str, msg) -> None:
        with self._lock:
            t_sim = self.sim_time_sec
            pos = msg.pose.pose.position
            rot = msg.pose.pose.orientation
            self.amcl_samples.setdefault(worker_id, []).append(PoseSample(
                t=t_sim,
                x=float(pos.x),
                y=float(pos.y),
                z=float(pos.z),
                qx=float(rot.x),
                qy=float(rot.y),
                qz=float(rot.z),
                qw=float(rot.w),
            ))

    def _on_scan(self, worker_id: str, msg) -> None:
        with self._lock:
            self.scan_counts[worker_id] = (
                self.scan_counts.get(worker_id, 0) + 1
            )
            self.last_scan_len[worker_id] = len(msg.ranges)

    def _on_cmd_vel(self, worker_id: str, msg) -> None:
        with self._lock:
            t_sim = self.sim_time_sec
            self.cmd_vel_samples.setdefault(worker_id, []).append(
                (t_sim, float(msg.linear.x), float(msg.angular.z))
            )

    def get_sim_time(self) -> float:
        with self._lock:
            return self.sim_time_sec

    def wait_until(
        self,
        predicate: Callable[[], bool],
        timeout_sec: float,
        poll_interval: float = 0.1,
    ) -> bool:
        """Poll predicate until True or wall-clock deadline expires."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(poll_interval)
        return bool(predicate())

    def wait_for_clock(
        self, min_sim_time: float = 0.1, timeout_sec: float = 30.0
    ) -> bool:
        return self.wait_until(
            lambda: self.get_sim_time() >= min_sim_time,
            timeout_sec=timeout_sec,
        )

    def wait_for_entities(
        self, expected_names: Sequence[str], timeout_sec: float = 40.0
    ) -> bool:
        expected = set(expected_names)

        def _ready() -> bool:
            with self._lock:
                return expected.issubset(self.latest_entity_poses.keys())

        return self.wait_until(_ready, timeout_sec=timeout_sec)

    def send_cmd_vel(
        self, worker_id: str, linear_x: float, angular_z: float = 0.0
    ) -> None:
        from geometry_msgs.msg import Twist
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        self._cmd_vel_pubs[worker_id].publish(msg)

    def publish_task_assignment(
        self,
        task_id: str,
        box_id: str,
        box_type: int,
        phase: str,
        assigned_workers: Sequence[str],
        target_x_list: Sequence[float],
        target_y_list: Sequence[float],
    ) -> None:
        """Publish a TaskAssignment message onto /task_assignment."""
        from colony_interfaces.msg import TaskAssignment
        if self._task_assign_pub is None:
            raise RuntimeError("RosTelemetryObserver is not started")
        msg = TaskAssignment()
        msg.task_id = str(task_id)
        msg.box_id = str(box_id)
        msg.box_type = int(box_type)
        msg.phase = str(phase)
        msg.assigned_workers = list(assigned_workers)
        msg.target_x_list = [float(x) for x in target_x_list]
        msg.target_y_list = [float(y) for y in target_y_list]
        self._task_assign_pub.publish(msg)

    def call_compute_path_to_pose(
        self,
        worker_id: str,
        x: float,
        y: float,
        timeout_sec: float = 15.0,
    ) -> Tuple[int, float]:
        """Call Nav2 ComputePathToPose and return (status, path_length_m)."""
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import ComputePathToPose

        client = self._path_clients[worker_id]
        if not client.wait_for_server(timeout_sec=timeout_sec):
            raise TimeoutError(
                f"/{worker_id}/compute_path_to_pose server not ready"
            )
        goal = ComputePathToPose.Goal()
        goal.goal = PoseStamped()
        goal.goal.header.frame_id = "map"
        goal.goal.pose.position.x = float(x)
        goal.goal.pose.position.y = float(y)
        goal.goal.pose.orientation.w = 1.0
        goal.use_start = False

        send_fut = client.send_goal_async(goal)
        if not self.wait_until(send_fut.done, timeout_sec=timeout_sec):
            raise TimeoutError("ComputePathToPose send_goal timed out")
        gh = send_fut.result()
        if not gh or not gh.accepted:
            return -1, -1.0

        res_fut = gh.get_result_async()
        if not self.wait_until(res_fut.done, timeout_sec=timeout_sec):
            raise TimeoutError("ComputePathToPose result timed out")
        wrapped = res_fut.result()
        poses = wrapped.result.path.poses
        if not poses:
            return int(wrapped.status), -1.0
        length = 0.0
        for p1, p2 in zip(poses, poses[1:]):
            length += math.hypot(
                p2.pose.position.x - p1.pose.position.x,
                p2.pose.position.y - p1.pose.position.y,
            )
        return int(wrapped.status), length

    def send_navigate_to_pose_async(
        self, worker_id: str, x: float, y: float, timeout_sec: float = 15.0
    ):
        """Send NavigateToPose goal and return (goal_handle, result_future)."""
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import NavigateToPose

        client = self._nav_clients[worker_id]
        if not client.wait_for_server(timeout_sec=timeout_sec):
            raise TimeoutError(
                f"/{worker_id}/navigate_to_pose server not ready"
            )
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.w = 1.0

        send_fut = client.send_goal_async(goal)
        if not self.wait_until(send_fut.done, timeout_sec=timeout_sec):
            raise TimeoutError("NavigateToPose send_goal timed out")
        gh = send_fut.result()
        if not gh or not gh.accepted:
            return None, None
        return gh, gh.get_result_async()

    def navigate_to_pose(
        self, worker_id: str, x: float, y: float, timeout_sec: float = 60.0
    ) -> int:
        """Send NavigateToPose goal and block until completion status."""
        gh, res_fut = self.send_navigate_to_pose_async(
            worker_id, x, y, timeout_sec=min(15.0, timeout_sec)
        )
        if gh is None or res_fut is None:
            return -1
        if not self.wait_until(res_fut.done, timeout_sec=timeout_sec):
            try:
                gh.cancel_goal_async()
            except Exception:
                pass
            raise TimeoutError(
                f"NavigateToPose for {worker_id} timed out ({timeout_sec}s)"
            )
        return int(res_fut.result().status)

    def snapshot_poses(self) -> Dict[str, List[PoseSample]]:
        with self._lock:
            return {k: list(v) for k, v in self.entity_poses.items()}

    def snapshot_odom(self) -> Dict[str, List[OdomSample]]:
        with self._lock:
            return {k: list(v) for k, v in self.odom_samples.items()}

    def snapshot_amcl(self) -> Dict[str, List[PoseSample]]:
        with self._lock:
            return {k: list(v) for k, v in self.amcl_samples.items()}

    def snapshot_cmd_vel(self) -> Dict[str, List[Tuple[float, float, float]]]:
        with self._lock:
            return {k: list(v) for k, v in self.cmd_vel_samples.items()}

    def snapshot_completed_box_ids(self) -> List[str]:
        with self._lock:
            return [e.payload["box_id"] for e in self.box_completed]

    def snapshot_box_completed(self) -> List[RecordedEvent]:
        with self._lock:
            return list(self.box_completed)

    def snapshot_box_discoveries(self) -> List[RecordedEvent]:
        with self._lock:
            return list(self.box_discoveries)

    def snapshot_worker_statuses(self) -> Dict[str, List[RecordedEvent]]:
        with self._lock:
            return {k: list(v) for k, v in self.worker_statuses.items()}

    def snapshot_bid_requests(self) -> List[RecordedEvent]:
        with self._lock:
            return list(self.bid_requests)

    def snapshot_bid_responses(self) -> List[RecordedEvent]:
        with self._lock:
            return list(self.bid_responses)

    def snapshot_task_assignments(self) -> List[RecordedEvent]:
        with self._lock:
            return list(self.task_assignments)

    def snapshot_marker_events(self) -> List[RecordedEvent]:
        with self._lock:
            return list(self.marker_events)

    def snapshot_scan_counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self.scan_counts)

    def snapshot_last_scan_len(self) -> Dict[str, int]:
        with self._lock:
            return dict(self.last_scan_len)

    def snapshot_tf_edges(
        self, include_static: bool = True
    ) -> Set[Tuple[str, str]]:
        with self._lock:
            if include_static:
                return set(self.tf_edges) | set(self.tf_static_edges)
            return set(self.tf_edges)

    def clear_events(self) -> None:
        with self._lock:
            self.sim_time_sec = 0.0
            self.clock_samples.clear()
            self.box_discoveries.clear()
            self.worker_statuses = {w: [] for w in self.worker_ids}
            self.bid_requests.clear()
            self.bid_responses.clear()
            self.task_assignments.clear()
            self.box_completed.clear()
            self.marker_events.clear()
            self.entity_poses.clear()
            self.latest_entity_poses.clear()
            self.odom_samples = {w: [] for w in self.worker_ids}
            self.amcl_samples = {w: [] for w in self.worker_ids}
            self.cmd_vel_samples = {w: [] for w in self.worker_ids}
            self.scan_counts = {w: 0 for w in self.worker_ids}
            self.last_scan_len = {w: 0 for w in self.worker_ids}
            self.tf_edges.clear()
            self.tf_static_edges.clear()
