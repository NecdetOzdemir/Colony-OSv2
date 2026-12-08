import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    headless_str = LaunchConfiguration('headless').perform(context).lower()
    is_headless = headless_str in ['true', '1', 'yes']
    random_seed = LaunchConfiguration('random_seed').perform(context)
    try:
        seed_val = int(random_seed)
    except ValueError as exc:
        raise RuntimeError(f"Invalid random_seed '{random_seed}': must be an integer") from exc

    colony_desc_share = get_package_share_directory('colony_description')
    ros_gz_sim_share = get_package_share_directory('ros_gz_sim')

    scripts_dir = os.path.join(colony_desc_share, 'scripts')
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from burger_model import get_burger_urdf

    world_sdf_path = os.path.join(colony_desc_share, 'worlds', 'warehouse.sdf')

    if is_headless:
        gz_args = f'-r -s {world_sdf_path}'
    else:
        gz_args = f'-r {world_sdf_path}'

    # 1. Gazebo Sim Launch
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_share, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': gz_args,
            'on_exit_shutdown': 'true',
        }.items(),
    )

    # 2. Box Spawner Node
    box_spawner_node = Node(
        package='colony_description',
        executable='box_spawner.py',
        name='box_spawner',
        parameters=[{
            'random_seed': seed_val,
            'world_name': 'warehouse',
        }],
        output='screen',
    )

    # 3. Robot Spawner Node (worker_1, worker_2, worker_3 with 120-deg RGB-D cameras)
    robot_spawner_node = Node(
        package='colony_description',
        executable='spawn_robots.py',
        name='robot_spawner',
        parameters=[{
            'world_name': 'warehouse',
        }],
        output='screen',
    )

    # 4. ros_gz_bridge (Clock, world poses, services, diff-drive, and 120-deg RGB-D camera topics)
    bridge_args = [
        '/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
        '/world/warehouse/pose/info@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V',
        '/world/warehouse/remove@ros_gz_interfaces/srv/DeleteEntity',
        '/world/warehouse/set_pose@ros_gz_interfaces/srv/SetEntityPose',
    ]

    worker_ids = ['worker_1', 'worker_2', 'worker_3']
    for w in worker_ids:
        bridge_args.extend([
            f'/{w}/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist',
            f'/{w}/odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
            f'/{w}/camera/image@sensor_msgs/msg/Image[ignition.msgs.Image',
            f'/{w}/camera/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image',
            f'/{w}/camera/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo',
            f'/{w}/tf@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V',
            f'/{w}/joint_states@sensor_msgs/msg/JointState[ignition.msgs.Model',
        ])

    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ros_gz_bridge',
        arguments=bridge_args,
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    # 5. Namespaced robot_state_publisher & depthimage_to_laserscan (120-deg depth -> depth_scan)
    rsp_nodes = []
    depth_scan_nodes = []
    for w in worker_ids:
        rsp_nodes.append(
            Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                name='robot_state_publisher',
                namespace=w,
                parameters=[{
                    'robot_description': get_burger_urdf(w),
                    'use_sim_time': True,
                }],
                remappings=[
                    ('/tf', 'tf'),
                    ('/tf_static', 'tf_static'),
                ],
                output='screen',
            )
        )
        depth_scan_nodes.append(
            Node(
                package='depthimage_to_laserscan',
                executable='depthimage_to_laserscan_node',
                name='depthimage_to_laserscan',
                namespace=w,
                parameters=[{
                    'use_sim_time': True,
                    'output_frame': f'{w}/camera_link',
                    'range_min': 0.15,
                    'range_max': 4.5,
                    'scan_height': 4,
                    'scan_time': 0.125,
                }],
                remappings=[
                    ('depth', 'camera/depth_image'),
                    ('depth_camera_info', 'camera/camera_info'),
                    ('scan', 'depth_scan'),
                ],
                output='screen',
            )
        )

    return [
        gz_sim,
        bridge_node,
        box_spawner_node,
        robot_spawner_node,
    ] + rsp_nodes + depth_scan_nodes


def generate_launch_description():
    return LaunchDescription([
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1'),
        SetEnvironmentVariable('IGN_IP', '127.0.0.1'),
        SetEnvironmentVariable('GZ_IP', '127.0.0.1'),
        DeclareLaunchArgument(
            'random_seed',
            default_value='1',
            description='Random seed for deterministic box placement',
        ),
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Whether to run Gazebo in headless mode (no GUI)',
        ),
        OpaqueFunction(function=launch_setup),
    ])
