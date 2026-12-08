import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    colony_bringup_share = get_package_share_directory('colony_bringup')
    colony_nav_share = get_package_share_directory('colony_navigation')

    fastdds_profile = os.path.join(colony_bringup_share, 'config', 'fastdds_shm.xml')
    set_fastdds = SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', fastdds_profile)
    set_localhost_only = SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1')
    set_ign_ip = SetEnvironmentVariable('IGN_IP', '127.0.0.1')
    set_gz_ip = SetEnvironmentVariable('GZ_IP', '127.0.0.1')

    headless = LaunchConfiguration('headless')
    random_seed = LaunchConfiguration('random_seed')
    use_rviz = LaunchConfiguration('use_rviz')

    rviz_config_file = os.path.join(colony_nav_share, 'rviz', 'multi_robot_nav2.rviz')

    # 1. Gazebo Simulation with Warehouse, 10 Boxes, 3 Robots, and ROS Bridge
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(colony_bringup_share, 'launch', 'gazebo.launch.py')
        ),
        launch_arguments={
            'headless': headless,
            'random_seed': random_seed,
        }.items(),
    )

    # 2. Multi-Robot Nav2 Navigation Stack (Map Server + AMCL + Planners for 3 Robots)
    multi_nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(colony_nav_share, 'launch', 'multi_nav2.launch.py')
        ),
        launch_arguments={
            'use_sim_time': 'true',
            'autostart': 'true',
        }.items(),
    )

    # Delay Nav2 bringup by 5 seconds to guarantee Gazebo models, clock,
    # odometry, and TF bridges are streaming before costmaps/AMCL activate.
    delayed_multi_nav2 = TimerAction(
        period=5.0,
        actions=[multi_nav2_launch],
    )

    # 3. RViz2 Visualization Node (delayed by 8s so /map and TF are active before RViz opens)
    rviz_env = {'QT_QPA_PLATFORM': 'xcb'}
    nvidia_icd_path = '/usr/share/vulkan/icd.d/nvidia_icd.json'
    if os.path.exists(nvidia_icd_path):
        rviz_env.update({
            '__NV_PRIME_RENDER_OFFLOAD': '1',
            '__GLX_VENDOR_LIBRARY_NAME': 'nvidia',
            'VK_ICD_FILENAMES': nvidia_icd_path,
        })

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_file],
        parameters=[{'use_sim_time': True}],
        additional_env=rviz_env,
        condition=IfCondition(use_rviz),
        respawn=False,
        output='screen',
    )
    delayed_rviz = TimerAction(
        period=8.0,
        actions=[rviz_node],
    )

    return LaunchDescription([
        set_fastdds,
        set_localhost_only,
        set_ign_ip,
        set_gz_ip,
        DeclareLaunchArgument(
            'headless',
            default_value='true',
            description='Run Gazebo in headless mode',
        ),
        DeclareLaunchArgument(
            'random_seed',
            default_value='1',
            description='Random seed for box spawner',
        ),
        DeclareLaunchArgument(
            'use_rviz',
            default_value='true',
            description='Launch RViz2 for visualization',
        ),
        gazebo_launch,
        delayed_multi_nav2,
        delayed_rviz,
    ])
