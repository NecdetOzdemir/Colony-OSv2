"""
multi_nav2.launch.py - Master multi-robot Nav2 launch file for Colony-OS MARVEL camera fleet.

Launches the dynamic Fog-of-War mapper (dark /map + drift-free map->{w}/odom TF),
multi-robot TF relay, and staggered namespaced Nav2 stacks (no AMCL / no static map_server)
for worker_1, worker_2, and worker_3.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    colony_nav_share = get_package_share_directory('colony_navigation')
    colony_bringup_share = get_package_share_directory('colony_bringup')

    fastdds_profile = os.path.join(colony_bringup_share, 'config', 'fastdds_shm.xml')
    set_fastdds = SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', fastdds_profile)

    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    autostart = LaunchConfiguration('autostart', default='true')

    # 1. Shared Dynamic Fog-of-War Mapper (publishes live /map, /fov_cones, and map->{w}/odom TF)
    fog_mapper_node = Node(
        package='colony_navigation',
        executable='fog_of_war_mapper.py',
        name='fog_of_war_mapper',
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen',
    )

    # 2. Multi-Robot TF Relay (forwards /worker_k/tf and /worker_k/tf_static to global /tf for RViz)
    tf_relay_node = Node(
        package='colony_navigation',
        executable='tf_relay.py',
        name='tf_relay',
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen',
    )

    # 3. Staggered namespaced Nav2 instances for worker_1, worker_2, worker_3 (AMCL-free)
    worker_ids = ['worker_1', 'worker_2', 'worker_3']
    all_nav_actions = []

    remappings = [
        ('/tf', 'tf'),
        ('/tf_static', 'tf_static'),
        ('map', '/map'),
    ]

    for idx, w in enumerate(worker_ids):
        params_file = os.path.join(colony_nav_share, 'config', f'nav2_params_{w}.yaml')
        server_start_time = float(idx * 1.5)
        lifecycle_start_time = 6.0 + float(idx * 2.0)

        param_substitutions = {
            'use_sim_time': use_sim_time,
        }

        configured_params = ParameterFile(
            RewrittenYaml(
                source_file=params_file,
                root_key=w,
                param_rewrites=param_substitutions,
                convert_types=True,
            ),
            allow_substs=True,
        )

        lifecycle_nodes = [
            'controller_server',
            'smoother_server',
            'planner_server',
            'behavior_server',
            'bt_navigator',
            'waypoint_follower',
            'velocity_smoother',
        ]

        server_nodes = [
            Node(
                package='nav2_controller',
                executable='controller_server',
                name='controller_server',
                namespace=w,
                output='screen',
                parameters=[configured_params],
                remappings=remappings + [('cmd_vel', 'cmd_vel_nav')],
            ),
            Node(
                package='nav2_smoother',
                executable='smoother_server',
                name='smoother_server',
                namespace=w,
                output='screen',
                parameters=[configured_params],
                remappings=remappings,
            ),
            Node(
                package='nav2_planner',
                executable='planner_server',
                name='planner_server',
                namespace=w,
                output='screen',
                parameters=[configured_params],
                remappings=remappings,
            ),
            Node(
                package='nav2_behaviors',
                executable='behavior_server',
                name='behavior_server',
                namespace=w,
                output='screen',
                parameters=[configured_params],
                remappings=remappings,
            ),
            Node(
                package='nav2_bt_navigator',
                executable='bt_navigator',
                name='bt_navigator',
                namespace=w,
                output='screen',
                parameters=[configured_params],
                remappings=remappings,
            ),
            Node(
                package='nav2_waypoint_follower',
                executable='waypoint_follower',
                name='waypoint_follower',
                namespace=w,
                output='screen',
                parameters=[configured_params],
                remappings=remappings,
            ),
            Node(
                package='nav2_velocity_smoother',
                executable='velocity_smoother',
                name='velocity_smoother',
                namespace=w,
                output='screen',
                parameters=[configured_params],
                remappings=remappings + [
                    ('cmd_vel', 'cmd_vel_nav'),
                    ('cmd_vel_smoothed', 'cmd_vel'),
                ],
            ),
        ]

        lifecycle_node = Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_navigation',
            namespace=w,
            output='screen',
            parameters=[
                configured_params,
                {
                    'use_sim_time': use_sim_time,
                    'autostart': autostart,
                    'bond_timeout': 0.0,
                    'bond_disable_heartbeat_timeout': True,
                    'attempt_respawn_reconnection': True,
                    'node_names': lifecycle_nodes,
                },
            ],
        )

        all_nav_actions.append(TimerAction(period=server_start_time, actions=server_nodes))
        all_nav_actions.append(TimerAction(period=lifecycle_start_time, actions=[lifecycle_node]))

    return LaunchDescription([
        set_fastdds,
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation clock',
        ),
        DeclareLaunchArgument(
            'autostart',
            default_value='true',
            description='Automatically startup the nav2 stack',
        ),
        fog_mapper_node,
        tf_relay_node,
    ] + all_nav_actions)
