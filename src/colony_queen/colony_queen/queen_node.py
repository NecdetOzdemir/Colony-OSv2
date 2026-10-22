"""
queen_node.py - Centralized Colony-OS Queen Node managing task allocation, coalition dispatch, and box cleanup.
"""

import sys
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from ros_gz_interfaces.srv import DeleteEntity, SetEntityPose
from ros_gz_interfaces.msg import Entity
from geometry_msgs.msg import Pose as GeometryPose
from std_msgs.msg import String as StringMsg
from visualization_msgs.msg import Marker, MarkerArray
from colony_interfaces.msg import BoxDiscovery, WorkerStatus, TaskAssignment
from colony_config import config as c
from colony_queen.coalition_manager import CoalitionManager


class QueenNode(Node):
    """Centralized coordinator for Colony-OS fleet."""

    def __init__(self):
        super().__init__('queen_node')

        self.declare_parameter('algorithm_mode', c.AlgorithmMode.FCFS)
        self.algorithm_mode = self.get_parameter('algorithm_mode').get_parameter_value().string_value

        self.coalition_manager = CoalitionManager()

        # 1. Subscriber to box discoveries from workers
        self.box_sub = self.create_subscription(
            BoxDiscovery,
            c.TOPIC_BOX_DISCOVERED,
            self._box_discovered_callback,
            20
        )

        # 2. Subscriber to worker status updates (2 Hz)
        self.status_sub = self.create_subscription(
            WorkerStatus,
            c.TOPIC_WORKER_STATUS,
            self._worker_status_callback,
            20
        )

        # 3. Publisher for task assignments to workers
        self.task_pub = self.create_publisher(
            TaskAssignment,
            c.TOPIC_TASK_ASSIGNMENT,
            10
        )

        # 4. Service client for deleting completed boxes from Gazebo
        self.delete_client = self.create_client(
            DeleteEntity,
            '/world/warehouse/remove'
        )

        # 5. Service client for setting entity pose (virtual attachment / cooperative transport)
        self.set_pose_client = self.create_client(
            SetEntityPose,
            '/world/warehouse/set_pose'
        )

        # 6. Centralized publisher for RViz 3D box markers
        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/discovered_boxes_markers',
            10
        )

        # 7. Global broadcast publisher when a box is completed & removed
        self.box_completed_pub = self.create_publisher(
            StringMsg,
            '/box_completed',
            10
        )

        self._pose_futures = {}
        self._delete_futures = {}

        # High-frequency supervision & cooperative transport loop (5 Hz)
        self.supervision_timer = self.create_timer(0.2, self._supervision_loop)

        self.get_logger().info(
            f'Queen Node active! Mode: {self.algorithm_mode}, Target Boxes: {c.TOTAL_BOX_COUNT}'
        )

    def _box_discovered_callback(self, msg: BoxDiscovery):
        t_now = self.get_clock().now().nanoseconds / 1e9
        self.get_logger().info(
            f'👑 [Queen] Discovery received: {msg.box_id} (Type {msg.box_type}) by {msg.discovered_by} at ({msg.x:.2f}, {msg.y:.2f})'
        )

        # 1. Publish 3D box marker to RViz from Queen
        self._publish_box_marker(msg.box_id, msg.box_type, msg.x, msg.y)

        task = self.coalition_manager.on_box_discovered(
            box_id=msg.box_id,
            box_type=msg.box_type,
            x=msg.x,
            y=msg.y,
            discovered_by=msg.discovered_by,
            timestamp=t_now
        )
        if task:
            self._publish_task_assignment(task)

    def _worker_status_callback(self, msg: WorkerStatus):
        t_now = self.get_clock().now().nanoseconds / 1e9
        events = self.coalition_manager.on_worker_status_update(
            worker_id=msg.worker_id,
            state=msg.state,
            current_x=msg.current_x,
            current_y=msg.current_y,
            timestamp=t_now
        )
        for ev in events:
            if ev['action'] == 'ASSIGN_TASK':
                self._publish_task_assignment(ev)
            elif ev['action'] == 'COMPLETE_TASK':
                self._handle_task_completion(ev)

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
            f'📣 [Queen] Dispatching {msg.phase} for {msg.box_id} -> Workers: {msg.assigned_workers}'
        )
        self.task_pub.publish(msg)

    def _handle_task_completion(self, comp_dict: dict):
        box_id = comp_dict['box_id']
        self.get_logger().info(
            f'🎉 [Queen] Task {comp_dict["task_id"]} COMPLETED! Box: {box_id}. Deleting from Gazebo and RViz...'
        )
        # 1. Delete entity from Gazebo
        self._request_delete_entity(box_id)

        # 2. Immediately remove 3D marker and label from RViz
        self._delete_box_marker(box_id)

        # 3. Broadcast completion to all workers so they clear it from memory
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

        # 3D Cube Marker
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

        # Text Label Marker
        text = Marker()
        text.header.frame_id = 'map'
        text.header.stamp = now
        text.ns = 'box_labels'
        text.id = (hash(box_id) % 100000) + 100000
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = float(x)
        text.pose.position.y = float(y)
        text.pose.position.z = float(box_z + size/2.0 + 0.35)
        text.scale.z = 0.28
        text.color.r = 1.0
        text.color.g = 1.0
        text.color.b = 1.0
        text.color.a = 1.0
        text.text = f'📦 {box_id} ({spec["mass"]:.0f}kg)'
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
            if not self.set_pose_client.wait_for_service(timeout_sec=0.02):
                self.get_logger().warn(
                    f'SetEntityPose service not ready for {entity_name}',
                    throttle_duration_sec=3.0
                )
                return

        t_now = self.get_clock().now().nanoseconds / 1e9
        if entity_name in self._pose_futures:
            fut, call_time = self._pose_futures[entity_name]
            # Non-blocking timeout: allow 0.25s for service to reply; if expired, send new pose
            if not fut.done() and (t_now - call_time) < 0.25:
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
            # Update local tracked pose for box-aware delivery verification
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
        except Exception as e:
            self.get_logger().warn(f'DeleteEntity call exception for {entity_name}: {e}')

    def _delete_response_callback(self, name: str, future):
        try:
            res = future.result()
            if res.success:
                self.get_logger().info(f'✅ [Queen] Box {name} successfully removed from Gazebo.')
            else:
                self.get_logger().warn(f'⚠️ [Queen] Failed to remove box {name} from Gazebo.')
        except Exception as e:
            self.get_logger().error(f'Exception deleting entity {name}: {e}')

    def _supervision_loop(self):
        # 1. Cooperative Virtual Grasp & Transport:
        # If coalition is in DELIVER phase, lock box to the geometric center of assigned robots!
        for task_id, coalition in list(self.coalition_manager.active_coalitions.items()):
            if coalition.get('phase') == c.TaskPhase.DELIVER:
                box_id = coalition['box_id']
                box_type = coalition['box_type']
                assigned = coalition['assigned_workers']

                poses = [
                    self.coalition_manager.worker_poses[w]
                    for w in assigned
                    if w in self.coalition_manager.worker_poses
                ]
                if poses:
                    center_x = sum(p[0] for p in poses) / len(poses)
                    center_y = sum(p[1] for p in poses) / len(poses)

                    # Update tracked coordinates directly in manager
                    self.coalition_manager.update_box_pose(box_id, float(center_x), float(center_y))

                    # Lift box strictly above Burger LiDAR ray plane (z=0.172m)
                    # Ensuring box bottom is at z=0.28m (+11cm clear safety margin)
                    spec = c.BOX_SPECS.get(box_type, c.BOX_SPECS[1])
                    box_size = float(spec['size'])
                    lift_z = 0.28 + (box_size / 2.0)

                    self.get_logger().info(
                        f'📦 [Supervision] Transporting {box_id} with {assigned} to ({center_x:.2f}, {center_y:.2f})',
                        throttle_duration_sec=2.0
                    )

                    self._request_set_entity_pose(box_id, center_x, center_y, z=lift_z)
                    self._publish_box_marker(box_id, box_type, center_x, center_y, z=lift_z)

        # 2. Check milestone completion
        completed = len(self.coalition_manager.completed_tasks)
        if completed >= c.TOTAL_BOX_COUNT and not hasattr(self, '_all_logged'):
            self._all_logged = True
            self.get_logger().info(f'🏆 [Queen] ALL {c.TOTAL_BOX_COUNT} BOXES SUCCESSFULLY COLLECTED & DELIVERED!')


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
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
