"""
queen_node.py - Centralized Colony-OS Queen Node managing task allocation, coalition dispatch, and smooth transport.
"""

import math
from typing import Dict, Tuple
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from ros_gz_interfaces.srv import DeleteEntity, SetEntityPose
from ros_gz_interfaces.msg import Entity
from geometry_msgs.msg import Pose as GeometryPose
from std_msgs.msg import String as StringMsg
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray
from colony_interfaces.msg import BoxDiscovery, WorkerStatus, TaskAssignment, BidRequest, BidResponse
from colony_config import config as c
from colony_queen.box_transport import SmoothBoxCarrier
from colony_queen.coalition_manager import CoalitionManager


class QueenNode(Node):
    """Centralized coordinator for Colony-OS fleet."""

    def __init__(self):
        super().__init__('queen_node')

        self.declare_parameter('algorithm_mode', c.ALGORITHM_MODE)
        self.algorithm_mode = self.get_parameter('algorithm_mode').get_parameter_value().string_value.upper()

        self.coalition_manager = CoalitionManager(algorithm_mode=self.algorithm_mode)
        self.box_carrier = SmoothBoxCarrier()
        self._live_worker_poses: Dict[str, Tuple[float, float]] = {}
        self._live_box_poses: Dict[str, Tuple[float, float, int]] = {}

        self.box_sub = self.create_subscription(
            BoxDiscovery,
            c.TOPIC_BOX_DISCOVERED,
            self._box_discovered_callback,
            20,
        )
        self.status_sub = self.create_subscription(
            WorkerStatus,
            c.TOPIC_WORKER_STATUS,
            self._worker_status_callback,
            20,
        )
        self.pose_info_sub = self.create_subscription(
            TFMessage,
            '/world/warehouse/pose/info',
            self._pose_info_callback,
            10,
        )

        self.task_pub = self.create_publisher(
            TaskAssignment,
            c.TOPIC_TASK_ASSIGNMENT,
            10,
        )
        self.bid_req_pub = self.create_publisher(
            BidRequest,
            c.TOPIC_BID_REQUEST,
            10,
        )
        self.bid_res_sub = self.create_subscription(
            BidResponse,
            c.TOPIC_BID_RESPONSE,
            self._bid_response_callback,
            20,
        )

        self.delete_client = self.create_client(
            DeleteEntity,
            c.SERVICE_DELETE_ENTITY,
        )
        self.set_pose_client = self.create_client(
            SetEntityPose,
            '/world/warehouse/set_pose',
        )

        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/discovered_boxes_markers',
            10,
        )
        self.box_completed_pub = self.create_publisher(
            StringMsg,
            '/box_completed',
            10,
        )

        self._pose_futures = {}
        self._delete_futures = {}
        self._transport_tick = 0

        # 5 Hz coordination supervision (auction expiry, milestone check)
        self.supervision_timer = self.create_timer(0.2, self._supervision_loop)
        # 20 Hz smooth virtual grasp & carry loop
        self.transport_timer = self.create_timer(0.05, self._transport_loop)

        self.get_logger().info(
            f'Queen Node active! Mode: {self.algorithm_mode}, Target Boxes: {c.TOTAL_BOX_COUNT}'
        )

    @staticmethod
    def _extract_box_entity(frame_id: str):
        for part in frame_id.strip('/').split('/'):
            if part.startswith('box_'):
                if 'light' in part:
                    return part, 1
                if 'medium' in part:
                    return part, 2
                if 'heavy' in part:
                    return part, 3
                return part, 1
        return None

    def _pose_info_callback(self, msg: TFMessage):
        for t in msg.transforms:
            name = t.child_frame_id.strip('/')
            if name in c.WORKER_IDS:
                self._live_worker_poses[name] = (
                    float(t.transform.translation.x),
                    float(t.transform.translation.y),
                )
            else:
                box_info = self._extract_box_entity(name)
                if box_info is not None:
                    box_id, box_type = box_info
                    self._live_box_poses[box_id] = (
                        float(t.transform.translation.x),
                        float(t.transform.translation.y),
                        box_type,
                    )

    def _resolve_physical_box(self, vis_id: str, box_type: int, est_x: float, est_y: float):
        """Bind a visual RGB-D box report to its closest uncompleted Gazebo entity for grasping."""
        if vis_id.startswith('box_') or not self._live_box_poses:
            return vis_id, box_type, est_x, est_y

        completed_ids = {tc['box_id'] for tc in self.coalition_manager.completed_tasks}
        best_same = None
        best_same_d = 1.4
        best_any = None
        best_any_d = 1.0

        for entity_id, (gx, gy, gtype) in self._live_box_poses.items():
            if entity_id in completed_ids:
                continue
            d = math.hypot(gx - est_x, gy - est_y)
            if gtype == box_type and d < best_same_d:
                best_same_d = d
                best_same = (entity_id, gtype, gx, gy)
            if d < best_any_d:
                best_any_d = d
                best_any = (entity_id, gtype, gx, gy)

        if best_same is not None:
            return best_same
        if best_any is not None:
            return best_any
        return vis_id, box_type, est_x, est_y

    def _box_discovered_callback(self, msg: BoxDiscovery):
        t_now = self.get_clock().now().nanoseconds / 1e9
        box_id, box_type, bx, by = self._resolve_physical_box(
            msg.box_id, int(msg.box_type), float(msg.x), float(msg.y)
        )
        self.get_logger().info(
            f'[Queen] Discovery received: {msg.box_id} -> bound {box_id} (Type {box_type}) '
            f'by {msg.discovered_by} at ({bx:.2f}, {by:.2f})'
        )

        spec = c.BOX_SPECS.get(box_type, c.BOX_SPECS[1])
        self.box_carrier.init_box(box_id, bx, by, float(spec['size']), t_now)
        self._publish_box_marker(box_id, box_type, bx, by)

        event = self.coalition_manager.on_box_discovered(
            box_id=box_id,
            box_type=box_type,
            x=bx,
            y=by,
            discovered_by=msg.discovered_by,
            timestamp=t_now,
        )
        if event:
            self._dispatch_events([event])

    def _worker_status_callback(self, msg: WorkerStatus):
        t_now = self.get_clock().now().nanoseconds / 1e9
        events = self.coalition_manager.on_worker_status_update(
            worker_id=msg.worker_id,
            state=msg.state,
            current_x=msg.current_x,
            current_y=msg.current_y,
            timestamp=t_now,
        )
        self._dispatch_events(events)

    def _bid_response_callback(self, msg: BidResponse):
        t_now = self.get_clock().now().nanoseconds / 1e9
        self.get_logger().info(
            f'[Queen Auction] Bid received for {msg.task_id}: '
            f'{msg.worker_id} -> cost_distance={msg.cost_distance:.2f}m'
        )
        events = self.coalition_manager.on_bid_received(
            task_id=msg.task_id,
            worker_id=msg.worker_id,
            cost_distance=msg.cost_distance,
            timestamp=t_now,
        )
        self._dispatch_events(events)

    def _dispatch_events(self, events):
        for ev in events:
            action = ev.get('action')
            if action == 'ASSIGN_TASK':
                if 'auction_summary' in ev:
                    self._log_auction_result(ev['auction_summary'])
                self._publish_task_assignment(ev)
            elif action == 'COMPLETE_TASK':
                self._handle_task_completion(ev)
            elif action == 'BID_REQUEST':
                self._publish_bid_request(ev)
            elif action == 'AUCTION_FAILED':
                self._log_auction_result(ev['auction_summary'])

    def _publish_bid_request(self, bid_dict: dict):
        msg = BidRequest()
        msg.task_id = bid_dict['task_id']
        msg.box_id = bid_dict['box_id']
        msg.target_x = float(bid_dict['target_x'])
        msg.target_y = float(bid_dict['target_y'])

        self.get_logger().info(
            f'[Queen Auction] Opening {msg.task_id} for {msg.box_id} '
            f'(Type {bid_dict["box_type"]}, finder={bid_dict["finder_id"]}) '
            f'-> Eligible: {bid_dict["eligible_workers"]} at ({msg.target_x:.2f}, {msg.target_y:.2f})'
        )
        self.bid_req_pub.publish(msg)

    def _log_auction_result(self, summary: dict):
        bids_str = ', '.join(f'{w}:{cost:.2f}m' for w, cost in summary['bids'].items()) or 'none'
        if summary.get('winners'):
            self.get_logger().info(
                f'[Queen Auction] Closed {summary["task_id"]} for {summary["box_id"]} '
                f'({summary["reason"]}, {summary["decision_time_ms"]:.1f}ms) | '
                f'Bids: [{bids_str}] -> Winners: {summary["winners"]}'
            )
        else:
            self.get_logger().warn(
                f'[Queen Auction] {summary["task_id"]} for {summary["box_id"]} closed '
                f'with insufficient bids ({len(summary["bids"])}/{summary["needed_helpers"]}, '
                f'Bids: [{bids_str}]). Re-queuing in priority_queue.'
            )

    def _publish_task_assignment(self, task_dict: dict):
        msg = TaskAssignment()
        msg.task_id = task_dict['task_id']
        msg.box_id = task_dict['box_id']
        msg.box_type = int(task_dict['box_type'])
        msg.phase = task_dict['phase']
        msg.assigned_workers = list(task_dict['assigned_workers'])
        msg.target_x_list = [float(pt[0]) for pt in task_dict['targets']]
        msg.target_y_list = [float(pt[1]) for pt in task_dict['targets']]

        self.get_logger().info(
            f'[Queen] Dispatching {msg.phase} for {msg.box_id} -> Workers: {msg.assigned_workers}'
        )
        self.task_pub.publish(msg)

    def _handle_task_completion(self, comp_dict: dict):
        box_id = comp_dict['box_id']
        self.get_logger().info(
            f'[Queen] Task {comp_dict["task_id"]} COMPLETED! Box: {box_id}. Deleting from Gazebo and RViz...'
        )
        self.box_carrier.remove_box(box_id)
        self._pose_futures.pop(box_id, None)
        self._request_delete_entity(box_id)
        self._delete_box_marker(box_id)

        comp_msg = StringMsg()
        comp_msg.data = box_id
        self.box_completed_pub.publish(comp_msg)

    def _publish_box_marker(self, box_id: str, box_type: int, x: float, y: float, z: float = None):
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()
        spec = c.BOX_SPECS.get(box_type, c.BOX_SPECS[1])
        size = float(spec['size'])
        box_z = z if z is not None else (size / 2.0)
        colors = {
            1: (0.0, 1.0, 0.0),
            2: (1.0, 0.9, 0.0),
            3: (1.0, 0.1, 0.1),
        }
        r, g, b = colors.get(box_type, (0.0, 1.0, 0.0))

        cube = Marker()
        cube.header.frame_id = 'map'
        cube.header.stamp = now
        cube.ns = 'boxes'
        cube.id = hash(box_id) % 100000
        cube.type = Marker.CUBE
        cube.action = Marker.ADD
        cube.pose.position.x = float(x)
        cube.pose.position.y = float(y)
        cube.pose.position.z = float(box_z)
        cube.scale.x = size
        cube.scale.y = size
        cube.scale.z = size
        cube.color.r = r
        cube.color.g = g
        cube.color.b = b
        cube.color.a = 0.85
        marker_array.markers.append(cube)

        text = Marker()
        text.header.frame_id = 'map'
        text.header.stamp = now
        text.ns = 'box_labels'
        text.id = (hash(box_id) % 100000) + 100000
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = float(x)
        text.pose.position.y = float(y)
        text.pose.position.z = float(box_z + size / 2.0 + 0.35)
        text.scale.z = 0.28
        text.color.r = 1.0
        text.color.g = 1.0
        text.color.b = 1.0
        text.color.a = 1.0
        text.text = f'{box_id} ({spec["mass"]:.0f}kg)'
        marker_array.markers.append(text)

        self.marker_pub.publish(marker_array)

    def _delete_box_marker(self, box_id: str):
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()

        cube = Marker()
        cube.header.frame_id = 'map'
        cube.header.stamp = now
        cube.ns = 'boxes'
        cube.id = hash(box_id) % 100000
        cube.action = Marker.DELETE
        marker_array.markers.append(cube)

        text = Marker()
        text.header.frame_id = 'map'
        text.header.stamp = now
        text.ns = 'box_labels'
        text.id = (hash(box_id) % 100000) + 100000
        text.action = Marker.DELETE
        marker_array.markers.append(text)

        self.marker_pub.publish(marker_array)

    def _request_set_entity_pose(self, entity_name: str, x: float, y: float, z: float = 0.35):
        """Asynchronously update entity pose in Gazebo (virtual grasping & transport)."""
        if not self.set_pose_client.service_is_ready():
            self.get_logger().warn(
                f'SetEntityPose service not ready for {entity_name}',
                throttle_duration_sec=3.0,
            )
            return

        t_now = self.get_clock().now().nanoseconds / 1e9
        if entity_name in self._pose_futures:
            fut, call_time = self._pose_futures[entity_name]
            if not fut.done() and (t_now - call_time) < 0.08:
                return

        req = SetEntityPose.Request()
        req.entity = Entity()
        req.entity.name = entity_name
        req.entity.type = Entity.MODEL
        req.pose = GeometryPose()
        req.pose.position.x = float(x)
        req.pose.position.y = float(y)
        req.pose.position.z = float(z)
        req.pose.orientation.w = 1.0

        try:
            future = self.set_pose_client.call_async(req)
            self._pose_futures[entity_name] = (future, t_now)
            self.coalition_manager.update_box_pose(entity_name, float(x), float(y))
        except Exception as e:
            self.get_logger().debug(f'SetEntityPose async call error: {e}')

    def _request_delete_entity(self, entity_name: str):
        if not self.delete_client.service_is_ready():
            return

        t_now = self.get_clock().now().nanoseconds / 1e9
        if entity_name in self._delete_futures:
            fut, call_time = self._delete_futures[entity_name]
            if not fut.done() and (t_now - call_time) < 1.0:
                return

        req = DeleteEntity.Request()
        req.entity = Entity()
        req.entity.name = entity_name
        req.entity.type = Entity.MODEL

        try:
            future = self.delete_client.call_async(req)
            self._delete_futures[entity_name] = (future, t_now)
            future.add_done_callback(
                lambda fut, name=entity_name: self._delete_response_callback(name, fut)
            )
        except Exception as e:
            self.get_logger().warn(f'DeleteEntity call exception for {entity_name}: {e}')

    def _delete_response_callback(self, name: str, future):
        try:
            res = future.result()
            if res.success:
                self.get_logger().info(f'[Queen] Box {name} successfully removed from Gazebo.')
            else:
                self.get_logger().warn(f'[Queen] Failed to remove box {name} from Gazebo.')
        except Exception as e:
            self.get_logger().error(f'Exception deleting entity {name}: {e}')

    def _transport_loop(self):
        """Run at 20 Hz to move carried boxes smoothly without shelf clipping or teleport jitter."""
        t_now = self.get_clock().now().nanoseconds / 1e9
        self._transport_tick += 1
        publish_marker = (self._transport_tick % 4) == 0

        for coalition in list(self.coalition_manager.active_coalitions.values()):
            if coalition.get('phase') != c.TaskPhase.DELIVER:
                continue

            box_id = coalition['box_id']
            box_type = coalition['box_type']
            assigned = coalition['assigned_workers']

            poses = [
                self._live_worker_poses.get(w) or self.coalition_manager.worker_poses.get(w)
                for w in assigned
            ]
            poses = [p for p in poses if p is not None]
            if not poses:
                continue

            center_x = sum(p[0] for p in poses) / len(poses)
            center_y = sum(p[1] for p in poses) / len(poses)

            spec = c.BOX_SPECS.get(box_type, c.BOX_SPECS[1])
            box_size = float(spec['size'])
            nx, ny, nz = self.box_carrier.step(box_id, center_x, center_y, box_size, t_now)

            self.coalition_manager.update_box_pose(box_id, nx, ny)
            self._request_set_entity_pose(box_id, nx, ny, z=nz)

            if publish_marker:
                self._publish_box_marker(box_id, box_type, nx, ny, z=nz)
                self.get_logger().info(
                    f'[Supervision] Transporting {box_id} with {assigned} to ({nx:.2f}, {ny:.2f}, z={nz:.2f})',
                    throttle_duration_sec=2.0,
                )

    def _supervision_loop(self):
        """Run at 5 Hz for auction timeouts/retries and completion milestone reporting."""
        t_now = self.get_clock().now().nanoseconds / 1e9
        auction_events = self.coalition_manager.check_auctions(t_now)
        if auction_events:
            self._dispatch_events(auction_events)

        completed = len(self.coalition_manager.completed_tasks)
        if completed >= c.TOTAL_BOX_COUNT and not hasattr(self, '_all_logged'):
            self._all_logged = True
            self.get_logger().info(f'[Queen] ALL {c.TOTAL_BOX_COUNT} BOXES SUCCESSFULLY COLLECTED & DELIVERED!')


def main(args=None):
    rclpy.init(args=args)
    node = QueenNode()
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
