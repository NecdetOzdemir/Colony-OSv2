"""
workers.launch.py - Launches autonomous worker exploration nodes for Colony-OS fleet.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    workers = ['worker_1', 'worker_2', 'worker_3']
    nodes = []

    for w_id in workers:
        worker_node = Node(
            package='colony_worker',
            executable='worker_node',
            name=f'{w_id}_node',
            namespace='',
            parameters=[{
                'worker_id': w_id,
                'use_sim_time': True,
            }],
            output='screen',
        )
        nodes.append(worker_node)

    return LaunchDescription(nodes)
