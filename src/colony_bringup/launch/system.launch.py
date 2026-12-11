"""
system.launch.py - Master launch file for Colony-OS complete fleet simulation.

Brings up Gazebo simulation, multi-robot Nav2, autonomous workers, and Colony Queen.
"""

import glob
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _active_fastdds_shm_bases():
    """Return basenames of /dev/shm/fastrtps* files currently mapped by live processes."""
    active_bases = set()
    for maps_path in glob.glob('/proc/[0-9]*/maps'):
        try:
            with open(maps_path, 'r', errors='ignore') as f:
                for line in f:
                    if '/dev/shm/fastrtps' not in line:
                        continue
                    for token in line.split():
                        if token.startswith('/dev/shm/fastrtps'):
                            active_bases.add(os.path.basename(token.replace('(deleted)', '')))
        except OSError:
            pass
    return active_bases


def _configure_runtime(context, *args, **kwargs):
    # Sweep only orphaned FastDDS shared memory regular files owned by the current user
    clean_shm = LaunchConfiguration('clean_shm').perform(context).lower() in ('true', '1', 'yes')
    if clean_shm:
        uid = os.getuid()
        active_bases = _active_fastdds_shm_bases()
        for shm_file in glob.glob('/dev/shm/fastrtps*') + glob.glob('/dev/shm/sem.fastrtps*'):
            try:
                fname = os.path.basename(shm_file)
                if any(base in fname for base in active_bases):
                    continue
                if (
                    os.path.isfile(shm_file)
                    and not os.path.islink(shm_file)
                    and os.stat(shm_file).st_uid == uid
                ):
                    os.remove(shm_file)
            except OSError:
                pass

    actions = []
    is_headless = LaunchConfiguration('headless').perform(context).lower() in ('true', '1', 'yes')
    is_rviz = LaunchConfiguration('use_rviz').perform(context).lower() in ('true', '1', 'yes')
    if not is_headless or is_rviz:
        actions.append(SetEnvironmentVariable('QT_QPA_PLATFORM', 'xcb'))
        nvidia_icd_path = '/usr/share/vulkan/icd.d/nvidia_icd.json'
        if os.path.exists(nvidia_icd_path):
            actions.extend([
                SetEnvironmentVariable('__NV_PRIME_RENDER_OFFLOAD', '1'),
                SetEnvironmentVariable('__GLX_VENDOR_LIBRARY_NAME', 'nvidia'),
                SetEnvironmentVariable('VK_ICD_FILENAMES', nvidia_icd_path),
            ])
    return actions


def generate_launch_description():
    colony_bringup_share = get_package_share_directory('colony_bringup')
    colony_worker_share = get_package_share_directory('colony_worker')

    fastdds_profile = os.path.join(colony_bringup_share, 'config', 'fastdds_shm.xml')
    set_fastdds = SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', fastdds_profile)
    set_localhost_only = SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1')
    set_ign_ip = SetEnvironmentVariable('IGN_IP', '127.0.0.1')
    set_gz_ip = SetEnvironmentVariable('GZ_IP', '127.0.0.1')

    headless = LaunchConfiguration('headless')
    random_seed = LaunchConfiguration('random_seed')
    use_rviz = LaunchConfiguration('use_rviz')
    algorithm_mode = LaunchConfiguration('algorithm_mode')
    enable_queen = LaunchConfiguration('queen')
    enable_logger = LaunchConfiguration('enable_logger')
    run_id = LaunchConfiguration('run_id')
    results_dir = LaunchConfiguration('results_dir')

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

    # 2. MARVEL Centralized Cooperative Exploration Planner (delayed by 14s)
    marvel_planner_node = Node(
        package='colony_worker',
        executable='marvel_planner_node',
        name='marvel_planner_node',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'greedy': True,
            'plan_period_sec': 1.0,
        }],
    )
    delayed_marvel = TimerAction(
        period=14.0,
        actions=[marvel_planner_node],
    )

    # 3. Autonomous Workers (delayed by 15s so Gazebo, Fog-of-War & Nav2 stacks are active)
    workers_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(colony_worker_share, 'launch', 'workers.launch.py')
        ),
        launch_arguments={
            'random_seed': random_seed,
        }.items(),
    )
    delayed_workers = TimerAction(
        period=15.0,
        actions=[workers_launch],
    )

    # 4. Colony Queen Node (delayed by 16s)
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
        period=16.0,
        actions=[queen_node],
    )

    # 5. Experiment Metrics Logger Node (delayed by 13s, active when enable_logger:=true)
    logger_node = Node(
        package='colony_logger',
        executable='logger_node',
        name='logger_node',
        output='screen',
        parameters=[{
            'run_id': ParameterValue(run_id, value_type=str),
            'algorithm_mode': ParameterValue(algorithm_mode, value_type=str),
            'random_seed': ParameterValue(random_seed, value_type=int),
            'output_dir': ParameterValue(results_dir, value_type=str),
            'use_sim_time': True,
        }],
        condition=IfCondition(enable_logger),
    )
    delayed_logger = TimerAction(
        period=13.0,
        actions=[logger_node],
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
        DeclareLaunchArgument(
            'algorithm_mode',
            default_value='AUCTION',
            description='Algorithm mode: AUCTION or FCFS',
        ),
        DeclareLaunchArgument(
            'queen',
            default_value='true',
            description='Enable Colony Queen coordinator node',
        ),
        DeclareLaunchArgument(
            'clean_shm',
            default_value='true',
            description='Remove stale FastDDS shared memory files owned by current user',
        ),
        DeclareLaunchArgument(
            'enable_logger',
            default_value='false',
            description='Enable colony_logger metrics recording node',
        ),
        DeclareLaunchArgument(
            'run_id',
            default_value='',
            description='Optional explicit run identifier for logger CSV/JSON output',
        ),
        DeclareLaunchArgument(
            'results_dir',
            default_value='results',
            description='Output directory for colony_logger experiment files',
        ),
        OpaqueFunction(function=_configure_runtime),
        navigation_launch,
        delayed_logger,
        delayed_marvel,
        delayed_workers,
        delayed_queen,
    ])
