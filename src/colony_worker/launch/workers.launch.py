"""
workers.launch.py - Launches autonomous worker exploration nodes for Colony-OS fleet.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    workers = ['worker_1', 'worker_2', 'worker_3']
    random_seed = LaunchConfiguration('random_seed')
    use_sim_time = LaunchConfiguration('use_sim_time')

    nodes = [
        DeclareLaunchArgument(
            'random_seed',
            default_value='1',
            description='Deterministic random seed passed to worker BoxDetectors',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation clock',
        ),
    ]

    for w_id in workers:
        worker_node = Node(
            package='colony_worker',
            executable='worker_node',
            name=f'{w_id}_node',
            namespace='',
            parameters=[{
                'worker_id': w_id,
                'random_seed': ParameterValue(random_seed, value_type=int),
                'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
            }],
            output='screen',
        )
        nodes.append(worker_node)

    return LaunchDescription(nodes)
