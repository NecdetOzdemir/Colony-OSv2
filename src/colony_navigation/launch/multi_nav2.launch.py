"""
multi_nav2.launch.py - Master multi-robot Nav2 launch file for Colony-OS fleet.

Launches the global map server, TF relay, and robust namespaced Nav2 stacks
for worker_1, worker_2, and worker_3 with explicit lifecycle delays and shared memory profiles.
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
    colony_desc_share = get_package_share_directory('colony_description')
    colony_nav_share = get_package_share_directory('colony_navigation')
    colony_bringup_share = get_package_share_directory('colony_bringup')

    fastdds_profile = os.path.join(colony_bringup_share, 'config', 'fastdds_shm.xml')
    set_fastdds = SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', fastdds_profile)

    map_yaml_file = os.path.join(colony_desc_share, 'maps', 'map.yaml')

    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    autostart = LaunchConfiguration('autostart', default='true')

    # 1. Global Map Server for /map
    map_server_node = Node(
        package='nav2_map_server',
        executable='map_server',
        name='map_server',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'yaml_filename': map_yaml_file,
        }],
    )

    lifecycle_manager_map = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_map',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'autostart': autostart,
            'bond_timeout': 4.0,
            'node_names': ['map_server'],
        }],
    )

    # 2. Multi-Robot TF Relay (forwards /worker_k/tf to global /tf for RViz)
    tf_relay_node = Node(
        package='colony_navigation',
        executable='tf_relay.py',
        name='tf_relay',
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen',
    )

    # 3. Direct, robust namespaced Nav2 instances for worker_1, worker_2, worker_3
    # Launch all server groups first (0.0s, 1.5s, 3.0s), then start lifecycle
    # managers after a settle window (5.0s, 6.5s, 8.0s) so service calls never
    # collide with sibling Nav2 node spawn / FastDDS discovery bursts.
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
        lifecycle_start_time = 5.0 + float(idx * 1.5)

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
            'amcl',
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
                package='nav2_amcl',
                executable='amcl',
                name='amcl',
                namespace=w,
                output='screen',
                parameters=[configured_params],
                remappings=remappings,
            ),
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
        map_server_node,
        lifecycle_manager_map,
        tf_relay_node,
    ] + all_nav_actions)
