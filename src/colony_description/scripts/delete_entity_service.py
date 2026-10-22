#!/usr/bin/env python3
"""Colony-OS DeleteEntity ROS 2 Service Server Wrapper.

Wraps Gazebo Fortress /world/<world>/remove service call via ign service CLI,
providing standard ros_gz_interfaces/srv/DeleteEntity service server.
"""

import subprocess
import rclpy
from rclpy.node import Node
from ros_gz_interfaces.srv import DeleteEntity


class DeleteEntityService(Node):
    """ROS 2 Service Server for deleting entities in Gazebo Fortress world."""

    def __init__(self):
        super().__init__('delete_entity_service')
        self.declare_parameter('world_name', 'warehouse')
        self.world_name = self.get_parameter('world_name').get_parameter_value().string_value

        self.srv = self.create_service(
            DeleteEntity,
            f'/world/{self.world_name}/remove',
            self.delete_callback,
        )
        self.get_logger().info(f'DeleteEntity service ready at /world/{self.world_name}/remove')

    def delete_callback(self, request, response):
        entity_name = request.entity.name
        entity_type = request.entity.type if request.entity.type != 0 else 2
        cmd = [
            'ign', 'service', '-s', f'/world/{self.world_name}/remove',
            '--reqtype', 'ignition.msgs.Entity',
            '--reptype', 'ignition.msgs.Boolean',
            '--timeout', '2000',
            '--req', f'name: "{entity_name}", type: {entity_type}',
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3.0)
            if 'data: true' in res.stdout:
                response.success = True
                self.get_logger().info(f'Successfully deleted entity: {entity_name}')
            else:
                response.success = False
                self.get_logger().warn(f'Failed to delete entity: {entity_name}, output: {res.stdout.strip()} {res.stderr.strip()}')
        except Exception as e:
            response.success = False
            self.get_logger().error(f'Error invoking ign service for {entity_name}: {e}')

        return response


def main(args=None):
    rclpy.init(args=args)
    node = DeleteEntityService()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
