"""
system.launch.py - Master launch file for Colony-OS complete fleet simulation.

Brings up Gazebo simulation, multi-robot Nav2, autonomous workers, and Colony Queen.
"""

import glob
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Automatically sweep away orphaned FastDDS shared memory and semaphores from previous dead runs
    for shm_file in glob.glob('/dev/shm/fastrtps*') + glob.glob('/dev/shm/sem.fastrtps*'):
        try:
            os.remove(shm_file)
        except Exception:
            pass

    colony_bringup_share = get_package_share_directory('colony_bringup')
    colony_worker_share = get_package_share_directory('colony_worker')

    fastdds_profile = os.path.join(colony_bringup_share, 'config', 'fastdds_shm.xml')
    set_fastdds = SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', fastdds_profile)

    # Force stable XCB platform and NVIDIA RTX 3060 hardware offload across GUI processes
    set_qt_platform = SetEnvironmentVariable('QT_QPA_PLATFORM', 'xcb')
    set_nv_offload = SetEnvironmentVariable('__NV_PRIME_RENDER_OFFLOAD', '1')
    set_nv_glx = SetEnvironmentVariable('__GLX_VENDOR_LIBRARY_NAME', 'nvidia')
    set_nv_vulkan = SetEnvironmentVariable('VK_ICD_FILENAMES', '/usr/share/vulkan/icd.d/nvidia_icd.json')

    headless = LaunchConfiguration('headless', default='true')
    random_seed = LaunchConfiguration('random_seed', default='1')
    use_rviz = LaunchConfiguration('use_rviz', default='true')
    algorithm_mode = LaunchConfiguration('algorithm_mode', default='FCFS')
    enable_queen = LaunchConfiguration('queen', default='true')

    # 1. Navigation + Gazebo simulation + RViz
    navigation_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(colony_bringup_share, 'launch', 'navigation.launch.py')
        ),
        launch_arguments={
            'headless': headless,
            'random_seed': random_seed,
            'use_rviz': use_rviz,
        }.items(),
    )

    # 2. Autonomous Workers (delayed by 11s so Gazebo & all 3 Nav2 stacks are active)
    workers_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(colony_worker_share, 'launch', 'workers.launch.py')
        )
    )
    delayed_workers = TimerAction(
        period=11.0,
        actions=[workers_launch],
    )

    # 3. Colony Queen Node (delayed by 12s)
    queen_node = Node(
        package='colony_queen',
        executable='queen_node',
        name='queen_node',
        output='screen',
        parameters=[{
            'algorithm_mode': algorithm_mode,
            'use_sim_time': True,
        }],
        condition=IfCondition(enable_queen),
    )
    delayed_queen = TimerAction(
        period=12.0,
        actions=[queen_node],
    )

    return LaunchDescription([
        set_fastdds,
        set_qt_platform,
        set_nv_offload,
        set_nv_glx,
        set_nv_vulkan,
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
        DeclareLaunchArgument(
            'algorithm_mode',
            default_value='FCFS',
            description='Algorithm mode: FCFS or AUCTION',
        ),
        DeclareLaunchArgument(
            'queen',
            default_value='true',
            description='Enable Colony Queen coordinator node',
        ),
        navigation_launch,
        delayed_workers,
        delayed_queen,
    ])
