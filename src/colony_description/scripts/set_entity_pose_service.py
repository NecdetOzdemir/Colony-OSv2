#!/usr/bin/env python3
"""Colony-OS SetEntityPose ROS 2 Service Server Wrapper.

Wraps Gazebo Fortress /world/<world>/set_pose service call via ign service CLI,
providing standard ros_gz_interfaces/srv/SetEntityPose service server.
"""

import subprocess
import rclpy
from rclpy.node import Node
from ros_gz_interfaces.srv import SetEntityPose


class SetEntityPoseService(Node):
    """ROS 2 Service Server for setting entity poses in Gazebo Fortress world."""

    def __init__(self):
        super().__init__('set_entity_pose_service')
        self.declare_parameter('world_name', 'warehouse')
        self.world_name = self.get_parameter('world_name').get_parameter_value().string_value

        self.srv = self.create_service(
            SetEntityPose,
            f'/world/{self.world_name}/set_pose',
            self.set_pose_callback,
        )
        self.get_logger().info(f'SetEntityPose service ready at /world/{self.world_name}/set_pose')

    def set_pose_callback(self, request, response):
        entity_name = request.entity.name
        pos = request.pose.position
        cmd = [
            'ign', 'service', '-s', f'/world/{self.world_name}/set_pose',
            '--reqtype', 'ignition.msgs.Pose',
            '--reptype', 'ignition.msgs.Boolean',
            '--timeout', '1000',
            '--req', f'name: "{entity_name}", position: {{x: {pos.x:.3f}, y: {pos.y:.3f}, z: {pos.z:.3f}}}',
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=2.0)
            if 'data: true' in res.stdout:
                response.success = True
            else:
                response.success = False
        except Exception as e:
            response.success = False
            self.get_logger().error(f'Error invoking ign set_pose for {entity_name}: {e}')

        return response


def main(args=None):
    rclpy.init(args=args)
    node = SetEntityPoseService()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
