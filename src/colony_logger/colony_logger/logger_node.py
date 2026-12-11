"""ROS 2 experiment metrics logging node for Colony-OSv2 (Phase 6)."""

import signal

from colony_config import config as c
from colony_interfaces.msg import BidRequest, BoxDiscovery, TaskAssignment, WorkerStatus
from colony_logger.metrics_tracker import ExperimentMetricsTracker
from nav_msgs.msg import OccupancyGrid, Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String


class ColonyLoggerNode(Node):
    """Subscribes to fleet/Queen/map topics and writes CSV + JSON run summaries."""

    def __init__(self):
        super().__init__('logger_node')

        self.declare_parameter('run_id', '')
        self.declare_parameter('algorithm_mode', str(c.ALGORITHM_MODE))
        self.declare_parameter('random_seed', int(c.RANDOM_SEED))
        self.declare_parameter('output_dir', 'results')
        self.declare_parameter('flush_period_sec', 5.0)

        run_id = self.get_parameter('run_id').get_parameter_value().string_value
        algorithm_mode = self.get_parameter('algorithm_mode').get_parameter_value().string_value
        random_seed = self.get_parameter('random_seed').get_parameter_value().integer_value
        output_dir = self.get_parameter('output_dir').get_parameter_value().string_value
        flush_period = float(
            self.get_parameter('flush_period_sec').get_parameter_value().double_value
        )

        self.tracker = ExperimentMetricsTracker(
            run_id=run_id,
            algorithm_mode=algorithm_mode,
            random_seed=random_seed,
            output_dir=output_dir,
        )

        transient_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.create_subscription(BoxDiscovery, c.TOPIC_BOX_DISCOVERED, self._box_discovered_cb, 50)
        self.create_subscription(BidRequest, c.TOPIC_BID_REQUEST, self._bid_request_cb, 50)
        self.create_subscription(TaskAssignment, c.TOPIC_TASK_ASSIGNMENT, self._task_assignment_cb, 50)
        self.create_subscription(String, '/box_completed', self._box_completed_cb, 50)
        self.create_subscription(WorkerStatus, c.TOPIC_WORKER_STATUS, self._worker_status_cb, 50)
        self.create_subscription(OccupancyGrid, c.TOPIC_MAP, self._map_cb, transient_qos)
        self.create_subscription(Bool, c.TOPIC_EXPLORATION_COMPLETE, self._exploration_complete_cb, transient_qos)

        for worker_id in c.WORKER_IDS:
            self.create_subscription(
                Odometry,
                f'/{worker_id}/odom',
                lambda msg, wid=worker_id: self._odom_cb(wid, msg),
                20,
            )

        self.flush_timer = self.create_timer(max(1.0, flush_period), self.flush_outputs)
        self.get_logger().info(
            f'[Logger] Recording run_id={self.tracker.run_id} '
            f'(mode={self.tracker.algorithm_mode}, seed={self.tracker.random_seed}) -> {self.tracker.output_dir}'
        )

    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _box_discovered_cb(self, msg: BoxDiscovery) -> None:
        self.tracker.on_box_discovered(
            box_id=msg.box_id,
            box_type=int(msg.box_type),
            x=float(msg.x),
            y=float(msg.y),
            discovered_by=msg.discovered_by,
            sim_time_sec=self._sim_now(),
        )

    def _bid_request_cb(self, msg: BidRequest) -> None:
        self.tracker.on_bid_request(
            task_id=msg.task_id,
            box_id=msg.box_id,
            target_x=float(msg.target_x),
            target_y=float(msg.target_y),
            sim_time_sec=self._sim_now(),
        )

    def _task_assignment_cb(self, msg: TaskAssignment) -> None:
        self.tracker.on_task_assignment(
            task_id=msg.task_id,
            box_id=msg.box_id,
            box_type=int(msg.box_type),
            phase=msg.phase,
            assigned_workers=list(msg.assigned_workers),
            sim_time_sec=self._sim_now(),
        )

    def _box_completed_cb(self, msg: String) -> None:
        all_done = self.tracker.on_box_completed(msg.data, sim_time_sec=self._sim_now())
        if all_done:
            self.flush_outputs()
            self.get_logger().info(
                f'[Logger] ALL_BOXES_DELIVERED ({len(self.tracker.completed_boxes)}/{self.tracker.total_box_count}) '
                f'at t={self.tracker.all_boxes_delivered_time_sec:.1f}s'
            )

    def _worker_status_cb(self, msg: WorkerStatus) -> None:
        parked_now = self.tracker.on_worker_status(
            worker_id=msg.worker_id,
            state=msg.state,
            current_x=float(msg.current_x),
            current_y=float(msg.current_y),
            sim_time_sec=self._sim_now(),
        )
        if parked_now:
            self.flush_outputs()
            self.get_logger().info(
                f'[Logger] ALL_PARKED_HOME at t={self.tracker.all_parked_home_time_sec:.1f}s '
                f'(coverage={self.tracker.final_coverage_pct:.1f}%)'
            )

    def _odom_cb(self, worker_id: str, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        self.tracker.on_odom(
            worker_id=worker_id,
            x=float(pos.x),
            y=float(pos.y),
            sim_time_sec=self._sim_now(),
        )

    def _map_cb(self, msg: OccupancyGrid) -> None:
        self.tracker.on_map_update(
            grid_data=msg.data,
            width=int(msg.info.width),
            height=int(msg.info.height),
            resolution=float(msg.info.resolution),
            origin_x=float(msg.info.origin.position.x),
            origin_y=float(msg.info.origin.position.y),
            sim_time_sec=self._sim_now(),
        )

    def _exploration_complete_cb(self, msg: Bool) -> None:
        latched = self.tracker.on_exploration_complete(bool(msg.data), sim_time_sec=self._sim_now())
        if latched:
            self.flush_outputs()
            self.get_logger().info(
                f'[Logger] EXPLORATION_COMPLETE at t={self.tracker.exploration_complete_time_sec:.1f}s '
                f'(coverage={self.tracker.final_coverage_pct:.1f}%)'
            )

    def flush_outputs(self) -> None:
        try:
            self.tracker.flush()
        except Exception as exc:
            self.get_logger().error(f'[Logger] Failed to flush metrics: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = ColonyLoggerNode()

    def _handle_sigterm(signum, _frame):
        raise SystemExit(0)

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        node.flush_outputs()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
